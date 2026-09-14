#!/usr/bin/env python3
"""MILP validation of the longest directed cycle in a Cayley digraph.

The original experiment note gives a Gurobi formulation.  This module keeps
that formulation available, but also provides a SciPy/HiGHS backend because
Gurobi is an optional dependency and is not present in every reproducibility
environment.

The model uses binary variables ``y_v`` for selected vertices and ``x_e`` for
selected arcs.  A single-commodity flow ``f_e`` is anchored at one fixed root
and carries one unit to every other selected vertex.  The root sends the
*number of selected non-root vertices*, rather than ``|V|``.  That detail is
necessary for non-Hamiltonian cycles: sending a fixed ``|V|`` units would
silently make every feasible solution Hamiltonian.

Because this is a Cayley graph, left translations act transitively on the
vertices.  Fixing the deterministic identity vertex as the root therefore
does not change the optimum for the cardinality objective.  The result marks
an optimum as certified only when the selected cycle decodes and the backend
reports optimality.
"""

from __future__ import annotations

import importlib.util
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from cayley_graph import (
    CayleyDigraph,
    CayleyEdge,
    CayleyVertex,
    EisensteinElement,
    serialize_vertex,
)


BackendName = Literal["auto", "gurobi", "scipy-highs", "scipy", "highs"]


@dataclass(frozen=True, slots=True)
class ModelStats:
    """Size information recorded with every experiment result."""

    variable_count: int
    binary_variable_count: int
    constraint_count: int
    vertex_variable_count: int
    edge_variable_count: int
    flow_variable_count: int

    def as_dict(self) -> dict[str, int]:
        return {
            "variable_count": self.variable_count,
            "binary_variable_count": self.binary_variable_count,
            "constraint_count": self.constraint_count,
            "vertex_variable_count": self.vertex_variable_count,
            "edge_variable_count": self.edge_variable_count,
            "flow_variable_count": self.flow_variable_count,
        }


@dataclass(frozen=True, slots=True)
class _MilpModel:
    objective: np.ndarray
    integrality: np.ndarray
    bounds: Bounds
    constraints: LinearConstraint
    vertices: tuple[CayleyVertex, ...]
    edges: tuple[CayleyEdge, ...]
    vertex_index: dict[CayleyVertex, int]
    edge_index: dict[CayleyEdge, int]
    flow_index: dict[CayleyEdge, int]
    root: CayleyVertex
    stats: ModelStats


@dataclass(frozen=True, slots=True)
class _BackendResult:
    status: str
    values: np.ndarray | None
    best_bound: float | None
    gap: float | None
    node_count: int
    message: str
    backend: str
    backend_version: str


HexVertex = tuple[int, int, int]
HexEdge = tuple[HexVertex, HexVertex]


@lru_cache(maxsize=None)
def _hex_hamiltonian_cycle(m: int) -> tuple[HexVertex, ...] | None:
    """Find a Hamiltonian cycle in the contracted hexagonal torus.

    Contracting each directed ``a``-triangle gives a cubic bipartite graph
    with vertices ``E_x`` and ``O_x`` and edges
    ``E_x--O_{x+1}, E_x--O_{x+omega}, E_x--O_{x+omega^2}``.  A small auxiliary
    flow MILP finds one Hamiltonian cycle in this graph.  The result is cached
    by ``m`` because the same cycle is used only as a valid incumbent lower
    bound for the main directed model.

    This auxiliary solve is not a theorem cut: it supplies an explicit cycle
    that is independently checked after lifting back to the Cayley graph.
    """

    if m < 2:
        return None
    vertices: tuple[HexVertex, ...] = tuple(
        (parity, u, v)
        for parity in (0, 1)
        for u in range(m)
        for v in range(m)
    )
    directions = ((1, 0), (0, 1), (-1, -1))
    edges: tuple[HexEdge, ...] = tuple(
        ((0, u, v), (1, (u + du) % m, (v + dv) % m))
        for u in range(m)
        for v in range(m)
        for du, dv in directions
    )
    n_vertices = len(vertices)
    n_edges = len(edges)
    # x_e plus two directed flow variables for each undirected edge.
    flow_offset = n_edges
    n_variables = n_edges + 2 * n_edges
    integrality = np.zeros(n_variables, dtype=np.int8)
    integrality[:n_edges] = 1
    lower = np.zeros(n_variables, dtype=float)
    upper = np.ones(n_variables, dtype=float)
    upper[flow_offset:] = n_vertices - 1
    objective = np.zeros(n_variables, dtype=float)
    index = {vertex: number for number, vertex in enumerate(vertices)}
    incident: dict[HexVertex, list[int]] = {vertex: [] for vertex in vertices}
    for edge_number, (left, right) in enumerate(edges):
        incident[left].append(edge_number)
        incident[right].append(edge_number)

    rows: list[dict[int, float]] = []
    lowers: list[float] = []
    uppers: list[float] = []
    for vertex in vertices:
        _add_row(
            rows,
            lowers,
            uppers,
            {edge_number: 1.0 for edge_number in incident[vertex]},
            2.0,
            2.0,
        )

    root = vertices[0]
    for vertex in vertices:
        coefficients: dict[int, float] = {}
        for edge_number, (left, right) in enumerate(edges):
            forward = flow_offset + 2 * edge_number
            reverse = forward + 1
            if left == vertex:
                coefficients[forward] = coefficients.get(forward, 0.0) + 1.0
                coefficients[reverse] = coefficients.get(reverse, 0.0) - 1.0
            elif right == vertex:
                coefficients[reverse] = coefficients.get(reverse, 0.0) + 1.0
                coefficients[forward] = coefficients.get(forward, 0.0) - 1.0
        # Root emits n-1 units; every other vertex consumes one unit.
        rhs = n_vertices - 1 if vertex == root else -1
        _add_row(rows, lowers, uppers, coefficients, rhs, rhs)

    for edge_number in range(n_edges):
        x = edge_number
        forward = flow_offset + 2 * edge_number
        reverse = forward + 1
        _add_row(rows, lowers, uppers, {forward: 1.0, x: -(n_vertices - 1)}, -np.inf, 0.0)
        _add_row(rows, lowers, uppers, {reverse: 1.0, x: -(n_vertices - 1)}, -np.inf, 0.0)

    matrix = lil_matrix((len(rows), n_variables), dtype=float)
    for row_number, coefficients in enumerate(rows):
        for column, value in coefficients.items():
            matrix[row_number, column] = value
    try:
        result = milp(
            objective,
            integrality=integrality,
            bounds=Bounds(lower, upper),
            constraints=LinearConstraint(matrix.tocsr(), np.asarray(lowers), np.asarray(uppers)),
            options={"time_limit": 60.0, "mip_rel_gap": 0.0, "presolve": True, "disp": False},
        )
    except Exception:
        return None
    if result.x is None:
        return None

    selected = [edges[edge_number] for edge_number in range(n_edges) if result.x[edge_number] >= 0.5]
    if len(selected) != n_vertices:
        return None
    adjacency: dict[HexVertex, list[HexVertex]] = {vertex: [] for vertex in vertices}
    for left, right in selected:
        adjacency[left].append(right)
        adjacency[right].append(left)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return None
    cycle: list[HexVertex] = [root]
    previous: HexVertex | None = None
    current = root
    while True:
        candidates = [candidate for candidate in adjacency[current] if candidate != previous]
        if not candidates:
            return None
        next_vertex = candidates[0]
        if next_vertex == root:
            break
        cycle.append(next_vertex)
        previous, current = current, next_vertex
        if len(cycle) > n_vertices:
            return None
    if len(cycle) != n_vertices or len(set(cycle)) != n_vertices:
        return None
    return tuple(cycle)


def _lift_hex_cycle(graph: CayleyDigraph, hex_cycle: tuple[HexVertex, ...] | None) -> tuple[CayleyVertex, ...] | None:
    """Lift a contracted-graph Hamiltonian cycle to a directed Cayley cycle."""

    if not hex_cycle:
        return None
    m = graph.m

    def element(node: HexVertex) -> tuple[int, int]:
        return node[1] % m, node[2] % m

    phase_by_direction = {
        (1 % m, 0): 0,
        (0, 1 % m): 2,
        ((-1) % m, (-1) % m): 4,
    }

    def direction(left: HexVertex, right: HexVertex) -> int | None:
        lu, lv = element(left)
        ru, rv = element(right)
        return phase_by_direction.get(((ru - lu) % m, (rv - lv) % m))

    count = len(hex_cycle)
    incoming: list[int] = []
    outgoing: list[int] = []
    for position, node in enumerate(hex_cycle):
        previous = hex_cycle[position - 1]
        following = hex_cycle[(position + 1) % count]
        if node[0] == 0:  # E node
            in_phase = direction(node, previous)
            out_phase = direction(node, following)
            if in_phase is None or out_phase is None:
                return None
            incoming.append(in_phase)
            outgoing.append(out_phase)
        else:  # O node; b arcs are traversed in the reverse direction.
            in_phase = direction(previous, node)
            out_phase = direction(following, node)
            if in_phase is None or out_phase is None:
                return None
            incoming.append((in_phase + 3) % 6)
            outgoing.append((out_phase + 3) % 6)

    def vertex(node: HexVertex, phase: int) -> CayleyVertex:
        u, v = element(node)
        return CayleyVertex(EisensteinElement(u, v, m), phase)

    first = vertex(hex_cycle[0], incoming[0])
    cycle: list[CayleyVertex] = [first]
    current = first
    for position, node in enumerate(hex_cycle):
        expected_current = vertex(node, incoming[position])
        if current != expected_current:
            return None
        delta = (outgoing[position] - incoming[position]) % 6
        if delta not in (2, 4):
            return None
        for _ in range(delta // 2):
            a_edges = [edge for edge in graph.out_edges(current) if edge.label == "a"]
            if len(a_edges) != 1:
                return None
            current = a_edges[0].target
            cycle.append(current)
        b_edges = [edge for edge in graph.out_edges(current) if edge.label == "b"]
        if len(b_edges) != 1:
            return None
        next_node = hex_cycle[(position + 1) % count]
        expected_next = vertex(next_node, incoming[(position + 1) % count])
        if b_edges[0].target != expected_next:
            return None
        current = b_edges[0].target
        if position < count - 1:
            cycle.append(current)

    if current != first or len(cycle) != len(set(cycle)):
        return None
    if not all(graph.edge(cycle[i], cycle[(i + 1) % len(cycle)]) is not None for i in range(len(cycle))):
        return None
    return tuple(cycle)


def construct_cayley_cycle(graph: CayleyDigraph) -> tuple[CayleyVertex, ...] | None:
    """Return a deterministic length-``5*m*m`` cycle when construction works."""

    cycle = _lift_hex_cycle(graph, _hex_hamiltonian_cycle(graph.m))
    if cycle is None:
        return None
    # Rotate to the graph's deterministic first vertex when it is present.
    # This keeps the constructive incumbent compatible with the fixed-root
    # MILP without changing the directed cycle itself.
    default_root = graph.vertices()[0]
    if default_root in cycle:
        start = cycle.index(default_root)
        cycle = cycle[start:] + cycle[:start]
    return cycle


def _add_row(
    rows: list[dict[int, float]],
    lowers: list[float],
    uppers: list[float],
    coefficients: dict[int, float],
    lower: float,
    upper: float,
) -> None:
    # Remove exact zero coefficients.  This keeps the sparse matrix smaller
    # and avoids confusing solver diagnostics for the root row.
    rows.append({index: value for index, value in coefficients.items() if value})
    lowers.append(float(lower))
    uppers.append(float(upper))


def build_milp_model(
    graph: CayleyDigraph,
    root: CayleyVertex | None = None,
    minimum_cycle_length: int | None = None,
) -> _MilpModel:
    """Build the fixed-root single-commodity-flow formulation.

    The function is public so callers can inspect model dimensions without
    starting a solver.  ``root`` defaults to the first deterministic vertex.
    """

    vertices = tuple(graph.vertices())
    edges = tuple(graph.edges())
    if not vertices:
        raise ValueError("cannot build a model for an empty graph")
    chosen_root = root or vertices[0]
    if chosen_root not in vertices:
        raise ValueError("root is not a vertex of the graph")
    if minimum_cycle_length is not None and not 1 <= minimum_cycle_length <= len(vertices):
        raise ValueError("minimum_cycle_length must be between 1 and |V|")

    n_vertices = len(vertices)
    n_edges = len(edges)
    vertex_index = {vertex: index for index, vertex in enumerate(vertices)}
    edge_index = {edge: n_vertices + index for index, edge in enumerate(edges)}
    flow_offset = n_vertices + n_edges
    flow_index = {edge: flow_offset + index for index, edge in enumerate(edges)}
    n_variables = flow_offset + n_edges

    objective = np.zeros(n_variables, dtype=float)
    # scipy.optimize.milp minimizes, so negate the cardinality objective.
    objective[:n_vertices] = -1.0
    integrality = np.ones(n_variables, dtype=np.int8)
    integrality[flow_offset:] = 0
    lower = np.zeros(n_variables, dtype=float)
    upper = np.ones(n_variables, dtype=float)
    upper[flow_offset:] = max(0, n_vertices - 1)

    outgoing: dict[CayleyVertex, list[CayleyEdge]] = {vertex: [] for vertex in vertices}
    incoming: dict[CayleyVertex, list[CayleyEdge]] = {vertex: [] for vertex in vertices}
    for edge in edges:
        outgoing[edge.source].append(edge)
        incoming[edge.target].append(edge)

    rows: list[dict[int, float]] = []
    lowers: list[float] = []
    uppers: list[float] = []

    # Selected vertices have exactly one selected incoming and outgoing arc.
    for vertex in vertices:
        y = vertex_index[vertex]
        out_coeff = {y: -1.0}
        in_coeff = {y: -1.0}
        for edge in outgoing[vertex]:
            index = edge_index[edge]
            out_coeff[index] = out_coeff.get(index, 0.0) + 1.0
        for edge in incoming[vertex]:
            index = edge_index[edge]
            in_coeff[index] = in_coeff.get(index, 0.0) + 1.0
        _add_row(rows, lowers, uppers, out_coeff, 0.0, 0.0)
        _add_row(rows, lowers, uppers, in_coeff, 0.0, 0.0)

    # Anchor one selected root.  Vertex transitivity makes this lossless for
    # the unweighted longest-cycle objective.
    _add_row(rows, lowers, uppers, {vertex_index[chosen_root]: 1.0}, 1.0, 1.0)

    # Flow conservation at non-roots: a selected vertex consumes one unit.
    for vertex in vertices:
        if vertex == chosen_root:
            continue
        coefficients = {vertex_index[vertex]: 1.0}
        for edge in outgoing[vertex]:
            index = flow_index[edge]
            coefficients[index] = coefficients.get(index, 0.0) + 1.0
        for edge in incoming[vertex]:
            index = flow_index[edge]
            coefficients[index] = coefficients.get(index, 0.0) - 1.0
        _add_row(rows, lowers, uppers, coefficients, 0.0, 0.0)

    # The root emits one unit for each selected non-root vertex.
    root_coefficients = {vertex_index[vertex]: -1.0 for vertex in vertices if vertex != chosen_root}
    for edge in outgoing[chosen_root]:
        index = flow_index[edge]
        root_coefficients[index] = root_coefficients.get(index, 0.0) + 1.0
    for edge in incoming[chosen_root]:
        index = flow_index[edge]
        root_coefficients[index] = root_coefficients.get(index, 0.0) - 1.0
    _add_row(rows, lowers, uppers, root_coefficients, 0.0, 0.0)

    # A separately constructed feasible cycle can be used as a valid lower
    # bound on the objective.  It is optional and never uses the theorem's
    # upper bound, so it cannot manufacture a theorem confirmation.
    if minimum_cycle_length is not None:
        _add_row(
            rows,
            lowers,
            uppers,
            {vertex_index[vertex]: 1.0 for vertex in vertices},
            float(minimum_cycle_length),
            np.inf,
        )

    # Capacity and endpoint linking constraints.  The latter are redundant
    # with degree balance but substantially tighten the LP relaxation.
    for edge in edges:
        x = edge_index[edge]
        f = flow_index[edge]
        _add_row(rows, lowers, uppers, {f: 1.0, x: -(n_vertices - 1)}, -np.inf, 0.0)
        _add_row(rows, lowers, uppers, {x: 1.0, vertex_index[edge.source]: -1.0}, -np.inf, 0.0)
        _add_row(rows, lowers, uppers, {x: 1.0, vertex_index[edge.target]: -1.0}, -np.inf, 0.0)

    matrix = lil_matrix((len(rows), n_variables), dtype=float)
    for row_number, coefficients in enumerate(rows):
        for column, value in coefficients.items():
            matrix[row_number, column] = value

    stats = ModelStats(
        variable_count=n_variables,
        binary_variable_count=int(np.count_nonzero(integrality)),
        constraint_count=len(rows),
        vertex_variable_count=n_vertices,
        edge_variable_count=n_edges,
        flow_variable_count=n_edges,
    )
    return _MilpModel(
        objective=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix.tocsr(), np.asarray(lowers), np.asarray(uppers)),
        vertices=vertices,
        edges=edges,
        vertex_index=vertex_index,
        edge_index=edge_index,
        flow_index=flow_index,
        root=chosen_root,
        stats=stats,
    )


def _status_from_highs(status_code: int, values: np.ndarray | None) -> str:
    if status_code == 0:
        return "optimal"
    if status_code == 1:
        return "timeout" if values is not None else "timeout_no_incumbent"
    if status_code == 2:
        return "infeasible"
    if status_code == 3:
        return "unbounded"
    return "error"


def _solve_scipy(model: _MilpModel, time_limit: float, verbose: bool) -> _BackendResult:
    options: dict[str, Any] = {
        "time_limit": max(0.001, float(time_limit)),
        "mip_rel_gap": 0.0,
        "presolve": True,
        "disp": bool(verbose),
    }
    result = milp(
        model.objective,
        integrality=model.integrality,
        bounds=model.bounds,
        constraints=model.constraints,
        options=options,
    )
    values = np.asarray(result.x, dtype=float) if result.x is not None else None
    dual = getattr(result, "mip_dual_bound", None)
    best_bound = float(-dual) if dual is not None and np.isfinite(dual) else None
    gap = getattr(result, "mip_gap", None)
    gap_value = float(gap) if gap is not None and np.isfinite(gap) else None
    return _BackendResult(
        status=_status_from_highs(int(result.status), values),
        values=values,
        best_bound=best_bound,
        gap=gap_value,
        node_count=int(getattr(result, "mip_node_count", 0) or 0),
        message=str(getattr(result, "message", "")),
        backend="scipy-highs",
        backend_version="scipy-" + scipy.__version__,
    )


def _solve_gurobi(model: _MilpModel, time_limit: float, threads: int, verbose: bool) -> _BackendResult:
    if importlib.util.find_spec("gurobipy") is None:
        raise RuntimeError("gurobipy is not installed")
    if threads < 1:
        raise ValueError("threads must be at least 1")
    import gurobipy as gp  # type: ignore[import-not-found]

    grb_model = gp.Model("cayley_longest_cycle")
    grb_model.Params.TimeLimit = max(0.001, float(time_limit))
    grb_model.Params.Threads = int(threads)
    grb_model.Params.MIPGap = 0.0
    grb_model.Params.OutputFlag = 1 if verbose else 0
    variables = []
    for index, coefficient in enumerate(model.objective):
        vtype = gp.GRB.BINARY if model.integrality[index] else gp.GRB.CONTINUOUS
        variables.append(
            grb_model.addVar(
                lb=float(model.bounds.lb[index]),
                ub=float(model.bounds.ub[index]),
                obj=float(coefficient),
                vtype=vtype,
                name=f"v_{index}",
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
        if math.isclose(lower, upper):
            grb_model.addConstr(expression == lower)
        else:
            if not np.isneginf(lower):
                grb_model.addConstr(expression >= lower)
            if not np.isposinf(upper):
                grb_model.addConstr(expression <= upper)
    grb_model.optimize()
    status_code = int(grb_model.Status)
    if status_code == gp.GRB.OPTIMAL:
        status = "optimal"
    elif status_code == gp.GRB.TIME_LIMIT:
        status = "timeout" if grb_model.SolCount else "timeout_no_incumbent"
    elif status_code == gp.GRB.INFEASIBLE:
        status = "infeasible"
    else:
        status = "feasible" if grb_model.SolCount else "error"
    values = np.asarray([variable.X for variable in variables], dtype=float) if grb_model.SolCount else None
    best_bound = float(-grb_model.ObjBound) if np.isfinite(grb_model.ObjBound) else None
    gap = float(grb_model.MIPGap) if grb_model.SolCount else None
    version = "gurobi-" + ".".join(str(item) for item in gp.gurobi.version())
    node_count = int(grb_model.NodeCount)
    message = str(status_code)
    grb_model.dispose()
    return _BackendResult(status, values, best_bound, gap, node_count, message, "gurobi", version)


def _decode_cycle(model: _MilpModel, values: np.ndarray) -> tuple[CayleyVertex, ...] | None:
    """Decode and independently check the selected one-in/one-out cycle."""

    selected_vertices = {
        vertex for vertex, index in model.vertex_index.items() if values[index] >= 0.5
    }
    if not selected_vertices:
        return None
    successors: dict[CayleyVertex, CayleyVertex] = {}
    for edge, index in model.edge_index.items():
        if values[index] >= 0.5:
            if edge.source in successors:
                return None
            successors[edge.source] = edge.target
    if set(successors) != selected_vertices:
        return None
    start = model.root
    if start not in selected_vertices:
        return None
    cycle: list[CayleyVertex] = []
    current = start
    while current not in cycle:
        cycle.append(current)
        current = successors.get(current)  # type: ignore[assignment]
        if current is None:
            return None
        if len(cycle) > len(selected_vertices):
            return None
    if current != start or len(cycle) != len(selected_vertices):
        return None
    return tuple(cycle)


def _fallback_cycle_from_edges(model: _MilpModel, values: np.ndarray) -> tuple[CayleyVertex, ...] | None:
    """Best-effort decoder for a numerically borderline incumbent.

    HiGHS normally returns integral values for binary variables.  If a value
    lies just below the threshold, this helper tries a relaxed threshold and
    returns only a cycle that passes the strict one-in/one-out check.
    """

    for threshold in (0.499, 0.49, 0.4):
        selected_vertices = {
            vertex for vertex, index in model.vertex_index.items() if values[index] >= threshold
        }
        successors: dict[CayleyVertex, CayleyVertex] = {}
        valid = True
        for edge, index in model.edge_index.items():
            if values[index] >= threshold:
                if edge.source in successors:
                    valid = False
                    break
                successors[edge.source] = edge.target
        if not valid or model.root not in selected_vertices:
            continue
        cycle: list[CayleyVertex] = []
        current = model.root
        while current not in cycle and current in successors and len(cycle) <= len(selected_vertices):
            cycle.append(current)
            current = successors[current]
        if current == model.root and len(cycle) == len(selected_vertices):
            return tuple(cycle)
    return None


def solve_longest_cycle(
    graph: CayleyDigraph,
    time_limit: int | float = 3600,
    threads: int = 1,
    verbose: bool = True,
    backend: BackendName = "auto",
    root: CayleyVertex | None = None,
) -> dict[str, Any]:
    """Solve the longest directed cycle problem for ``graph``.

    Parameters mirror the experiment specification.  ``backend='auto'``
    selects Gurobi when importable and otherwise uses SciPy/HiGHS.  The
    returned dictionary contains only JSON-friendly values, including the
    selected cycle as a list of ``{"u", "v", "i"}`` records.
    """

    if time_limit <= 0:
        raise ValueError("time_limit must be positive")
    if threads < 1:
        raise ValueError("threads must be at least 1")

    validation = graph.validate()
    if validation.get("strongly_connected") is not True:
        raise ValueError(f"graph validation failed: {validation}")

    if backend == "auto":
        selected_backend: BackendName = "gurobi" if importlib.util.find_spec("gurobipy") else "scipy-highs"
    elif backend in {"scipy", "highs"}:  # type: ignore[comparison-overlap]
        selected_backend = "scipy-highs"
    elif backend in {"gurobi", "scipy-highs"}:
        selected_backend = backend
    else:
        raise ValueError(f"unknown backend: {backend}")

    if verbose:
        print(f"\n=== Solving longest cycle for {graph} ===")
        print(f"Theoretical bound: circ(D) <= {5 * graph.m * graph.m}")
        print(f"Backend: {selected_backend}")

    # Build and independently validate a constructive incumbent.  The
    # auxiliary hexagonal-torus solve is tiny compared with the main model
    # and is cached by modulus.  If it is unavailable, the generic MILP still
    # runs without a lower-bound row.
    constructive_cycle = construct_cayley_cycle(graph)
    constructive_length = len(constructive_cycle) if constructive_cycle is not None else 0
    requested_root = root or graph.vertices()[0]
    # A fixed-root formulation can use the constructive lower bound only when
    # that cycle contains the chosen root.  For the default root the cycle is
    # rotated above; an explicitly supplied different root disables the lower
    # bound unless it is also on the cycle.
    constructive_for_model = (
        constructive_cycle
        if constructive_cycle is not None and requested_root in constructive_cycle
        else None
    )
    model = build_milp_model(
        graph,
        root=requested_root,
        minimum_cycle_length=len(constructive_for_model) if constructive_for_model else None,
    )
    started = time.perf_counter()
    backend_error: str | None = None
    try:
        if selected_backend == "gurobi":
            backend_result = _solve_gurobi(model, float(time_limit), threads, verbose)
        else:
            backend_result = _solve_scipy(model, float(time_limit), verbose)
    except Exception as exc:  # preserve a machine-readable result on backend failure
        backend_error = f"{type(exc).__name__}: {exc}"
        backend_result = _BackendResult(
            status="error",
            values=None,
            best_bound=None,
            gap=None,
            node_count=0,
            message=backend_error,
            backend=str(selected_backend),
            backend_version="not_available",
        )
    runtime = time.perf_counter() - started

    cycle: tuple[CayleyVertex, ...] | None = None
    incumbent_source = "none"
    if backend_result.values is not None:
        cycle = _decode_cycle(model, backend_result.values)
        if cycle is None:
            cycle = _fallback_cycle_from_edges(model, backend_result.values)
        if cycle is not None:
            incumbent_source = "solver"
    if (
        constructive_for_model is not None
        and (cycle is None or len(constructive_for_model) > len(cycle))
    ):
        # A timeout before HiGHS exposes an incumbent should still report the
        # explicitly verified constructive cycle as the best known solution.
        cycle = constructive_for_model
        incumbent_source = "constructive_hex_lift"
    best_l = len(cycle) if cycle is not None else 0
    bound = backend_result.best_bound
    if bound is not None:
        # Numerical tolerances can produce a bound just above |V| or below the
        # incumbent.  Keep the raw value in the result but avoid a negative
        # reported gap.
        bound = max(float(best_l), min(float(len(model.vertices)), float(bound)))
        if abs(bound - round(bound)) <= 1e-8:
            bound = float(round(bound))
    gap = backend_result.gap
    if gap is None and bound is not None and best_l:
        gap = max(0.0, (bound - best_l) / best_l)

    theoretical_bound = 5 * graph.m * graph.m
    certified = backend_result.status == "optimal" and cycle is not None
    # A theorem check is meaningful only when an actual cycle incumbent was
    # obtained.  An empty incumbent is reported as a failed/unknown check,
    # rather than silently treating zero as evidence for the upper bound.
    satisfies = bool(best_l > 0 and best_l <= theoretical_bound)
    status_string = backend_result.status
    message = backend_result.message
    if backend_error:
        message = backend_error

    result: dict[str, Any] = {
        "k": graph.k,
        "m": graph.m,
        "num_vertices": len(model.vertices),
        "num_edges": len(model.edges),
        "best_L": int(best_l),
        "certified": bool(certified),
        "best_bound": float(bound) if bound is not None else None,
        "gap": float(gap) if gap is not None else None,
        "runtime_s": float(runtime),
        "bb_nodes": int(backend_result.node_count),
        "theoretical_bound": int(theoretical_bound),
        "satisfies_theorem": satisfies,
        "cycle": [serialize_vertex(vertex) for vertex in cycle] if cycle is not None else [],
        "cycle_length": int(best_l),
        "incumbent_source": incumbent_source,
        "constructive_cycle_length": int(constructive_length),
        "minimum_cycle_length_constraint": (
            int(len(constructive_for_model)) if constructive_for_model is not None else None
        ),
        "status": status_string,
        "status_string": status_string,
        "backend": backend_result.backend,
        "backend_version": backend_result.backend_version,
        "root": serialize_vertex(model.root),
        "model_stats": model.stats.as_dict(),
        "graph_validation": validation,
        "message": message,
    }

    if verbose:
        print("\nResults:")
        print(f"  Best L: {best_l}")
        print(f"  Theoretical bound: {theoretical_bound}")
        print(f"  Satisfies theorem: {satisfies}")
        print(f"  Certified: {certified}")
        print(f"  Runtime: {runtime:.2f}s")
        print(f"  B&B nodes: {backend_result.node_count}")
        if best_l > theoretical_bound:
            print("WARNING: incumbent exceeds the theorem bound. Investigate graph/model code.")

    return result


if __name__ == "__main__":
    result = solve_longest_cycle(CayleyDigraph(1), time_limit=300)
    print(f"k=1 result: L={result['best_L']}, bound={result['theoretical_bound']}")
