"""Solver-neutral longest-simple-cycle MILP facade.

The portable backend uses a single-commodity flow formulation anchored at a
deterministically selected root.  Solving once per possible root avoids a
root-selection binary variable and makes the returned cycle easy to validate.
"""

from __future__ import annotations

import importlib.util
import math
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Mapping

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .config import ObjectiveSpec, SolverSettings
from .cycles import CycleValidation, validate_cycle
from .graph import State, StateGraph
from .serial_execution import SerialResourceBusyError, gurobi_serial_lock
from .solver_evidence import bounds_close, finite_number, root_is_proved


class ModelError(ValueError):
    """Raised when a formulation request violates the evidence boundary."""


class BackendUnavailableError(RuntimeError):
    """Raised when an explicitly requested optional solver cannot be started."""


class SolveStatus(StrEnum):
    OPTIMAL = "optimal"
    FEASIBLE = "feasible"
    TIMEOUT = "timeout"
    INFEASIBLE = "infeasible"
    ERROR = "error"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class ModelStats:
    variable_count: int
    binary_variable_count: int
    constraint_count: int
    edge_variable_count: int
    state_variable_count: int
    flow_variable_count: int
    layer_balance_constraint_count: int


@dataclass(frozen=True, slots=True)
class SolveResult:
    status: SolveStatus
    selected_cycle: tuple[State, ...] | None
    objective_value: float | None
    best_bound: float | None
    optimality_gap: float | None
    certified: bool
    runtime_s: float
    node_count: int | str
    time_to_first_feasible_s: float | str
    time_to_best_s: float | str
    backend: str
    backend_version: str
    model_stats: ModelStats
    validation: CycleValidation
    message: str
    root_results: tuple[dict[str, Any], ...] = ()
    root_strategy: str = "all"
    root_lp_bound: float | None = None


@dataclass(frozen=True, slots=True)
class _Model:
    c: np.ndarray
    integrality: np.ndarray
    bounds: Bounds
    constraints: LinearConstraint
    state_index: Mapping[State, int]
    edge_index: Mapping[tuple[State, State], int]
    flow_index: Mapping[tuple[State, State], int]
    stats: ModelStats


@dataclass(frozen=True, slots=True)
class _BackendSolve:
    status: SolveStatus
    values: np.ndarray | None
    best_bound: float | None
    node_count: int
    mip_gap: float | None
    message: str
    time_to_first_feasible_s: float | str
    time_to_best_s: float | str
    root_lp_bound: float | None
    backend: str
    backend_version: str


def build_model(
    graph: StateGraph,
    *,
    objective: ObjectiveSpec | None = None,
    formulation: Literal["generic", "layer-aware"] = "generic",
    root: State | None = None,
) -> _Model:
    """Build a binary edge/state/flow model for one fixed cycle root."""
    if formulation not in {"generic", "layer-aware"}:
        raise ModelError(f"unknown formulation: {formulation}")
    objective = objective or ObjectiveSpec()
    states = graph.vertices()
    edges = tuple((edge.source, edge.target, edge.weight) for edge in graph.edges())
    if not states:
        raise ModelError("cannot build a model for an empty graph")
    chosen_root = root or states[0]
    if chosen_root not in states:
        raise ModelError("root is not present in graph")
    state_index = {state: i for i, state in enumerate(states)}
    edge_offset = len(states)
    edge_index = {(source, target): edge_offset + i for i, (source, target, _) in enumerate(edges)}
    flow_offset = edge_offset + len(edges)
    flow_index = {(source, target): flow_offset + i for i, (source, target, _) in enumerate(edges)}
    n_variables = flow_offset + len(edges)
    c = np.zeros(n_variables, dtype=float)
    for state, index in state_index.items():
        c[index] = -graph.state_weight(state) if objective.kind == "weighted" else -1.0
    integrality = np.ones(n_variables, dtype=np.int8)
    lower = np.zeros(n_variables, dtype=float)
    upper = np.ones(n_variables, dtype=float)
    # Flow is continuous in the standard formulation; upper bound is |V|-1.
    integrality[flow_offset:] = 0
    upper[flow_offset:] = max(0, len(states) - 1)
    rows: list[dict[int, float]] = []
    lower_rows: list[float] = []
    upper_rows: list[float] = []

    def add_row(coefficients: dict[int, float], low: float, high: float) -> None:
        rows.append(coefficients)
        lower_rows.append(low)
        upper_rows.append(high)

    outgoing: dict[State, list[int]] = {state: [] for state in states}
    incoming: dict[State, list[int]] = {state: [] for state in states}
    for source, target, _ in edges:
        outgoing[source].append(edge_index[(source, target)])
        incoming[target].append(edge_index[(source, target)])
    # A selected state has exactly one selected incoming and outgoing edge.
    for state, y in state_index.items():
        add_row({y: -1.0, **{index: 1.0 for index in outgoing[state]}}, 0.0, 0.0)
        add_row({y: -1.0, **{index: 1.0 for index in incoming[state]}}, 0.0, 0.0)
    # Fix one root to remove the all-zero solution and anchor connectivity.
    add_row({state_index[chosen_root]: 1.0}, 1.0, 1.0)
    # A selected non-root vertex must carry one unit of root flow; root emits
    # the number of selected non-root vertices.  This excludes disconnected
    # subtours while retaining optional vertices.
    for state in states:
        if state == chosen_root:
            continue
        coeff: dict[int, float] = {state_index[state]: 1.0}
        for source, target, _ in edges:
            edge_flow = flow_index[(source, target)]
            if source == state:
                coeff[edge_flow] = coeff.get(edge_flow, 0.0) + 1.0
            if target == state:
                coeff[edge_flow] = coeff.get(edge_flow, 0.0) - 1.0
        add_row(coeff, 0.0, 0.0)
    root_flow: dict[int, float] = {state_index[state]: -1.0 for state in states if state != chosen_root}
    for source, target, _ in edges:
        if source == chosen_root:
            root_flow[flow_index[(source, target)]] = root_flow.get(flow_index[(source, target)], 0.0) + 1.0
        if target == chosen_root:
            root_flow[flow_index[(source, target)]] = root_flow.get(flow_index[(source, target)], 0.0) - 1.0
    # Root sends one unit to every selected non-root vertex.
    add_row(root_flow, 0.0, 0.0)
    # Flow may use only selected transitions.
    for source, target, _ in edges:
        add_row(
            {flow_index[(source, target)]: 1.0, edge_index[(source, target)]: -(len(states) - 1)},
            -np.inf,
            0.0,
        )
    layer_constraints = 0
    if formulation == "layer-aware":
        # Equal occupancy is represented without assuming any target r: all
        # phase sums equal the phase-0 sum.
        base = [state for state in states if state.tau == 0]
        for tau in range(1, graph.m):
            coefficients = {state_index[state]: 1.0 for state in states if state.tau == tau}
            for state in base:
                coefficients[state_index[state]] = coefficients.get(state_index[state], 0.0) - 1.0
            add_row(coefficients, 0.0, 0.0)
            layer_constraints += 1
    matrix = lil_matrix((len(rows), n_variables), dtype=float)
    for row_number, coefficients in enumerate(rows):
        for column, value in coefficients.items():
            matrix[row_number, column] = value
    stats = ModelStats(
        variable_count=n_variables,
        binary_variable_count=int(np.count_nonzero(integrality)),
        constraint_count=len(rows),
        edge_variable_count=len(edges),
        state_variable_count=len(states),
        flow_variable_count=len(edges),
        layer_balance_constraint_count=layer_constraints,
    )
    return _Model(
        c=c,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix.tocsr(), np.asarray(lower_rows), np.asarray(upper_rows)),
        state_index=state_index,
        edge_index=edge_index,
        flow_index=flow_index,
        stats=stats,
    )


def _decode_cycle(graph: StateGraph, model: _Model, values: np.ndarray) -> tuple[State, ...] | None:
    selected = {state for state, index in model.state_index.items() if values[index] >= 0.5}
    if not selected:
        return None
    successors = {
        source: target
        for (source, target), index in model.edge_index.items()
        if values[index] >= 0.5
    }
    start = min(selected)
    cycle: list[State] = []
    current = start
    while current not in cycle and current in successors and len(cycle) <= len(selected):
        cycle.append(current)
        current = successors[current]
    if current != start or len(cycle) != len(selected):
        return None
    return tuple(cycle)


def _status_from_scipy(result: Any) -> SolveStatus:
    if result.status == 0:
        return SolveStatus.OPTIMAL
    if result.status == 1:
        return SolveStatus.TIMEOUT if result.x is not None else SolveStatus.TIMEOUT
    if result.status == 2:
        return SolveStatus.INFEASIBLE
    return SolveStatus.ERROR


def _solve_with_scipy(model: _Model, settings: SolverSettings, remaining: float) -> _BackendSolve:
    """Solve one fixed-root model with the portable SciPy/HiGHS backend."""
    options = {
        "time_limit": max(0.001, remaining),
        "mip_rel_gap": settings.mip_gap,
        "presolve": settings.presolve,
        "disp": False,
    }
    result = milp(
        model.c,
        integrality=model.integrality,
        bounds=model.bounds,
        constraints=model.constraints,
        options=options,
    )
    bound = float(-result.mip_dual_bound) if getattr(result, "mip_dual_bound", None) is not None else None
    return _BackendSolve(
        status=_status_from_scipy(result),
        values=result.x if result.x is not None else None,
        best_bound=bound,
        node_count=int(result.mip_node_count) if getattr(result, "mip_node_count", None) is not None else 0,
        mip_gap=getattr(result, "mip_gap", None),
        message=str(getattr(result, "message", "")),
        time_to_first_feasible_s="not_available",
        time_to_best_s="not_available",
        root_lp_bound=None,
        backend="scipy-highs",
        backend_version="scipy-" + scipy.__version__,
    )


def _solve_with_gurobi(model: _Model, settings: SolverSettings, remaining: float) -> _BackendSolve:
    """Solve one fixed-root model while holding the project Gurobi lock."""
    if importlib.util.find_spec("gurobipy") is None:
        raise BackendUnavailableError("gurobipy is not installed in the active uv environment")
    if settings.threads != 1:
        raise ModelError("gurobi execution is serial-only; threads must be 1")
    import gurobipy as gp

    try:
        with gurobi_serial_lock():
            return _solve_with_gurobi_locked(model, settings, remaining, gp)
    except SerialResourceBusyError as exc:
        raise BackendUnavailableError(str(exc)) from exc


def _solve_with_gurobi_locked(
    model: _Model,
    settings: SolverSettings,
    remaining: float,
    gp: Any,
) -> _BackendSolve:
    """Build and solve a model; the caller must already hold the serial lock."""
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    grb_model = None
    try:
        try:
            env.start()
        except Exception as exc:
            raise BackendUnavailableError(f"Gurobi license probe failed: {type(exc).__name__}") from exc
        grb_model = gp.Model("hcph_longest_cycle", env=env)
        grb_model.Params.TimeLimit = max(0.001, float(remaining))
        grb_model.Params.MIPGap = float(settings.mip_gap)
        grb_model.Params.Threads = 1
        grb_model.Params.ConcurrentMIP = 1
        grb_model.Params.Presolve = 2 if settings.presolve else 0
        grb_model.Params.Seed = int(settings.random_seed)
        variables = []
        for index, objective_coefficient in enumerate(model.c):
            lower = float(model.bounds.lb[index])
            upper = float(model.bounds.ub[index])
            vtype = gp.GRB.BINARY if model.integrality[index] else gp.GRB.CONTINUOUS
            variables.append(
                grb_model.addVar(
                    lb=lower,
                    ub=upper,
                    obj=float(objective_coefficient),
                    vtype=vtype,
                    name=f"x_{index}",
                )
            )
        grb_model.update()
        matrix = model.constraints.A.tocsr()
        for row in range(matrix.shape[0]):
            start, end = matrix.indptr[row], matrix.indptr[row + 1]
            expression = gp.LinExpr(
                [float(value) for value in matrix.data[start:end]],
                [variables[int(column)] for column in matrix.indices[start:end]],
            )
            lower = float(model.constraints.lb[row])
            upper = float(model.constraints.ub[row])
            if np.isneginf(lower) and np.isposinf(upper):
                continue
            if math.isclose(lower, upper):
                grb_model.addConstr(expression == lower, name=f"c_{row}")
            else:
                if not np.isneginf(lower):
                    grb_model.addConstr(expression >= lower, name=f"c_lb_{row}")
                if not np.isposinf(upper):
                    grb_model.addConstr(expression <= upper, name=f"c_ub_{row}")

        started = time.perf_counter()
        telemetry: dict[str, float | None] = {
            "first": None,
            "best": None,
            "best_value": None,
            "root_lp_bound": None,
        }

        def callback(current: Any, where: int) -> None:
            if where == gp.GRB.Callback.MIPNODE:
                try:
                    node_count = float(current.cbGet(gp.GRB.Callback.MIPNODE_NODCNT))
                    if node_count == 0 and telemetry["root_lp_bound"] is None:
                        telemetry["root_lp_bound"] = float(
                            -current.cbGet(gp.GRB.Callback.MIPNODE_OBJBND)
                        )
                except gp.GurobiError:
                    # Some model statuses do not expose a node relaxation.
                    pass
                return
            if where != gp.GRB.Callback.MIPSOL:
                return
            now = time.perf_counter() - started
            incumbent = float(current.cbGet(gp.GRB.Callback.MIPSOL_OBJ))
            if telemetry["first"] is None:
                telemetry["first"] = now
            if telemetry["best_value"] is None or incumbent < float(telemetry["best_value"]):
                telemetry["best_value"] = incumbent
                telemetry["best"] = now

        grb_model.optimize(callback)
        status_code = int(grb_model.Status)
        if status_code == gp.GRB.OPTIMAL:
            status = SolveStatus.OPTIMAL
        elif status_code == gp.GRB.TIME_LIMIT:
            status = SolveStatus.TIMEOUT
        elif status_code == gp.GRB.INFEASIBLE:
            status = SolveStatus.INFEASIBLE
        elif grb_model.SolCount:
            status = SolveStatus.FEASIBLE
        else:
            status = SolveStatus.ERROR
        values = np.asarray([variable.X for variable in variables], dtype=float) if grb_model.SolCount else None
        # The model minimizes the negated objective, hence negate Gurobi's bounds.
        bound = float(-grb_model.ObjBound) if grb_model.SolCount or status is SolveStatus.OPTIMAL else None
        gap = float(grb_model.MIPGap) if grb_model.SolCount else None
        return _BackendSolve(
            status=status,
            values=values,
            best_bound=bound,
            node_count=int(grb_model.NodeCount),
            mip_gap=gap,
            message=str(grb_model.Status),
            time_to_first_feasible_s=telemetry["first"] if telemetry["first"] is not None else "not_available",
            time_to_best_s=telemetry["best"] if telemetry["best"] is not None else "not_available",
            root_lp_bound=telemetry["root_lp_bound"],
            backend="gurobi",
            backend_version="gurobi-" + ".".join(str(item) for item in gp.gurobi.version()),
        )
    finally:
        if grb_model is not None:
            grb_model.dispose()
        env.dispose()


def solve_longest_cycle(
    graph: StateGraph,
    *,
    objective: ObjectiveSpec | None = None,
    formulation: Literal["generic", "layer-aware"] = "generic",
    solver_profile: SolverSettings | None = None,
    root_strategy: Literal["all", "canonical_vertex_transitive"] = "all",
) -> SolveResult:
    settings = solver_profile or SolverSettings()
    backend = settings.backend
    if backend not in {"highs", "scipy", "scipy-highs", "gurobi"}:
        return SolveResult(
            status=SolveStatus.BLOCKED,
            selected_cycle=None,
            objective_value=None,
            best_bound=None,
            optimality_gap=None,
            certified=False,
            runtime_s=0.0,
            node_count="not_available",
            time_to_first_feasible_s="not_available",
            time_to_best_s="not_available",
            backend=settings.backend,
            backend_version="not_available",
            model_stats=ModelStats(0, 0, 0, 0, 0, 0, 0),
            validation=CycleValidation(False, ("backend unavailable",)),
            message=f"backend {settings.backend!r} is not supported by this facade",
            root_strategy=root_strategy,
        )
    objective = objective or ObjectiveSpec()
    if root_strategy == "canonical_vertex_transitive":
        if objective.kind != "cardinality":
            raise ModelError("canonical symmetry reduction is valid only for cardinality objectives")
        if not graph.is_unrestricted_canonical():
            raise ModelError("canonical symmetry reduction requires the exact unrestricted graph")
        roots = graph.vertices()[:1]
    elif root_strategy == "all":
        roots = graph.vertices()
    else:
        raise ModelError(f"unknown root strategy: {root_strategy}")
    started = time.perf_counter()
    best_cycle: tuple[State, ...] | None = None
    best_value: float | None = None
    best_bound: float | None = None
    total_nodes = 0
    root_summaries: list[dict[str, Any]] = []
    first_feasible: float | str = "not_available"
    best_time: float | str = "not_available"
    representative_stats: ModelStats | None = None
    timed_out = False
    solver_error = False
    for root in roots:
        elapsed = time.perf_counter() - started
        remaining = settings.time_limit_s - elapsed
        if remaining <= 0:
            timed_out = True
            break
        model = build_model(
            graph,
            objective=objective,
            formulation=formulation,
            root=root,
        )
        representative_stats = representative_stats or model.stats
        backend_started = time.perf_counter()
        try:
            backend_result = (
                _solve_with_gurobi(model, settings, remaining)
                if backend == "gurobi"
                else _solve_with_scipy(model, settings, remaining)
            )
        except BackendUnavailableError as exc:
            return SolveResult(
                status=SolveStatus.BLOCKED,
                selected_cycle=best_cycle,
                objective_value=best_value,
                best_bound=best_bound,
                optimality_gap=None,
                certified=False,
                runtime_s=time.perf_counter() - started,
                node_count=total_nodes or "not_available",
                time_to_first_feasible_s=first_feasible,
                time_to_best_s=best_time,
                backend=backend,
                backend_version="not_available",
                model_stats=representative_stats or model.stats,
                validation=CycleValidation(False, (str(exc),)),
                message=str(exc),
                root_results=tuple(root_summaries),
                root_strategy=root_strategy,
            )
        except Exception as exc:  # backend errors are preserved in the result boundary
            return SolveResult(
                status=SolveStatus.ERROR,
                selected_cycle=None,
                objective_value=best_value,
                best_bound=best_bound,
                optimality_gap=None,
                certified=False,
                runtime_s=time.perf_counter() - started,
                node_count=total_nodes or "not_available",
                time_to_first_feasible_s=first_feasible,
                time_to_best_s=best_time,
                backend=backend,
                backend_version="not_available",
                model_stats=representative_stats or model.stats,
                validation=CycleValidation(False, (str(exc),)),
                message=f"solver error: {exc}",
                root_results=tuple(root_summaries),
                root_strategy=root_strategy,
            )
        status = backend_result.status
        total_nodes += backend_result.node_count
        candidate = _decode_cycle(graph, model, backend_result.values) if backend_result.values is not None else None
        candidate_report = validate_cycle(graph, candidate) if candidate is not None else CycleValidation(False, ("no decoded cycle",))
        candidate_value = None
        if candidate is not None:
            candidate_value = candidate_report.weight if objective.kind == "weighted" else float(len(candidate))
        # SciPy/HiGHS returns only the final incumbent, not an incumbent event
        # stream.  Completion time is therefore not a valid time-to-first or
        # time-to-best measurement.
        if candidate is not None and candidate_report.valid:
            if best_value is None or candidate_value > best_value:
                best_cycle, best_value = candidate, candidate_value
        candidate_bound = finite_number(backend_result.best_bound)
        if candidate_bound is not None and status is not SolveStatus.INFEASIBLE:
            best_bound = candidate_bound if best_bound is None else max(best_bound, candidate_bound)
        root_summaries.append(
            {
                "root": root.as_tuple(),
                "status": status.value,
                "message": backend_result.message,
                "objective": candidate_value,
                "bound": candidate_bound,
                "mip_gap": backend_result.mip_gap,
                "root_lp_bound": backend_result.root_lp_bound,
                "time_to_first_feasible_s": backend_result.time_to_first_feasible_s,
                "time_to_best_s": backend_result.time_to_best_s,
            }
        )
        backend_offset = backend_started - started
        if backend_result.time_to_first_feasible_s != "not_available":
            candidate_first_time = backend_offset + float(backend_result.time_to_first_feasible_s)
            if first_feasible == "not_available" or candidate_first_time < float(first_feasible):
                first_feasible = candidate_first_time
        if backend_result.time_to_best_s != "not_available":
            candidate_best_time = backend_offset + float(backend_result.time_to_best_s)
            if best_time == "not_available" or candidate_best_time < float(best_time):
                best_time = candidate_best_time
        if status is SolveStatus.ERROR or (
            status in {SolveStatus.OPTIMAL, SolveStatus.FEASIBLE} and not candidate_report.valid
        ):
            solver_error = True
            break
        if status is SolveStatus.TIMEOUT:
            timed_out = True
            break
    runtime = time.perf_counter() - started
    if representative_stats is None:
        representative_stats = ModelStats(0, 0, 0, 0, 0, 0, 0)
    validation = validate_cycle(graph, best_cycle) if best_cycle is not None else CycleValidation(False, ("no feasible cycle",))
    all_roots_attempted = len(root_summaries) == len(roots)
    all_roots_proved = bool(root_summaries) and all_roots_attempted and all(
        root_is_proved(item) for item in root_summaries
    )
    all_roots_infeasible = bool(root_summaries) and all_roots_attempted and all(
        item["status"] == SolveStatus.INFEASIBLE.value for item in root_summaries
    )
    # Every root must contribute an upper bound before their maximum is a
    # global bound. A visited but interrupted root can also lack a bound.
    missing_bound = any(
        item["status"] != SolveStatus.INFEASIBLE.value
        and finite_number(item["bound"]) is None
        for item in root_summaries
    )
    if not all_roots_attempted or missing_bound:
        best_bound = (
            float(len(graph.vertices()))
            if objective.kind == "cardinality"
            else float(sum(graph.state_weight(state) for state in graph.vertices()))
        )
    elif all_roots_infeasible:
        best_bound = None
    gap = None
    if bounds_close(best_value, best_bound):
        gap = 0.0
    elif best_value not in (None, 0) and best_bound is not None:
        gap = max(0.0, (best_bound - best_value) / abs(best_value))
    certified = bool(
        best_cycle is not None
        and validation.valid
        and all_roots_proved
        and bounds_close(best_value, best_bound)
        and not timed_out
        and not solver_error
    )
    if certified:
        final_status = SolveStatus.OPTIMAL
    elif solver_error:
        final_status = SolveStatus.ERROR
    elif timed_out:
        final_status = SolveStatus.TIMEOUT
    elif best_cycle is not None:
        final_status = SolveStatus.FEASIBLE
    elif all_roots_infeasible:
        final_status = SolveStatus.INFEASIBLE
    else:
        final_status = SolveStatus.TIMEOUT
    return SolveResult(
        status=final_status,
        selected_cycle=best_cycle,
        objective_value=best_value,
        best_bound=best_bound,
        optimality_gap=gap,
        certified=certified,
        runtime_s=runtime,
        node_count=total_nodes,
        time_to_first_feasible_s=first_feasible,
        time_to_best_s=best_time,
        backend=backend_result.backend if root_summaries else backend,
        backend_version=backend_result.backend_version if root_summaries else "not_available",
        model_stats=representative_stats,
        validation=validation,
        message=(
            "canonical transitivity verified; fixed-root optimum proved"
            if certified and root_strategy == "canonical_vertex_transitive"
            else "all fixed-root subproblems proved with closed global bounds"
            if certified
            else "solver error or invalid/undecodable incumbent"
            if solver_error
            else "all fixed-root subproblems proved infeasible"
            if all_roots_infeasible
            else "search ended before a certified optimum"
        ),
        root_results=tuple(root_summaries),
        root_strategy=root_strategy,
        root_lp_bound=(
            max(
                (item["root_lp_bound"] for item in root_summaries if item.get("root_lp_bound") is not None),
                default=None,
            )
        ),
    )
