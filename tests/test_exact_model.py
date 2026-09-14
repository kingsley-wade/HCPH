import numpy as np
import pytest

import hcph_acda.exact_milp as exact_milp

from hcph_acda.config import ExecutionMode, ObjectiveSpec, SolverSettings
from hcph_acda.cycles import maximum_cardinality_cycle, validate_cycle
from hcph_acda.exact_milp import SolveStatus, build_model, solve_longest_cycle
from hcph_acda.graph import build_graph


def test_model_has_expected_variables_and_layer_constraints() -> None:
    graph = build_graph(q=3, m=1)
    generic = build_model(graph, formulation="generic")
    layered = build_model(graph, formulation="layer-aware")
    assert generic.stats.state_variable_count == len(graph.vertices())
    assert generic.stats.edge_variable_count == len(graph.edges())
    assert layered.stats.layer_balance_constraint_count == 0


def test_tiny_exact_solver_matches_independent_oracle() -> None:
    graph = build_graph(q=3, m=1)
    oracle = maximum_cardinality_cycle(graph)
    result = solve_longest_cycle(graph, solver_profile=SolverSettings(time_limit_s=30))
    assert result.status is SolveStatus.OPTIMAL
    assert result.certified is True
    assert result.objective_value == oracle.objective_value
    assert result.selected_cycle is not None
    assert validate_cycle(graph, result.selected_cycle).valid


def test_verified_canonical_symmetry_reduction_matches_all_roots() -> None:
    graph = build_graph(q=3, m=1)
    all_roots = solve_longest_cycle(graph, solver_profile=SolverSettings(time_limit_s=30))
    symmetry = solve_longest_cycle(
        graph,
        solver_profile=SolverSettings(time_limit_s=30),
        root_strategy="canonical_vertex_transitive",
    )
    assert symmetry.certified
    assert symmetry.objective_value == all_roots.objective_value
    assert len(symmetry.root_results) == 1
    assert symmetry.time_to_first_feasible_s == "not_available"
    assert symmetry.time_to_best_s == "not_available"
    assert symmetry.backend_version.startswith("scipy-")


def test_unknown_backend_is_blocked() -> None:
    graph = build_graph(q=3, m=1)
    result = solve_longest_cycle(graph, solver_profile=SolverSettings(backend="unknown-backend"))
    assert result.status is SolveStatus.BLOCKED
    assert result.certified is False


def _backend_result(graph, model, status, *, bound, incumbent=True):
    """Supply a legal rooted cycle without running an unpredictable timeout."""
    values = None
    objective = None
    if incumbent:
        root_row = model.constraints.A.tocsr().getrow(2 * len(model.state_index))
        root_index = int(root_row.indices[0])
        root = next(state for state, index in model.state_index.items() if index == root_index)
        cycle = [root]
        current = graph.successors(root)[0]
        while current != root:
            cycle.append(current)
            current = graph.successors(current)[0]
        values = np.zeros(len(model.c))
        for index, source in enumerate(cycle):
            target = cycle[(index + 1) % len(cycle)]
            values[model.state_index[source]] = 1
            values[model.edge_index[source, target]] = 1
            values[model.flow_index[source, target]] = len(cycle) - index - 1
        lhs = model.constraints.A @ values
        assert np.all(lhs >= model.constraints.lb - 1e-9)
        assert np.all(lhs <= model.constraints.ub + 1e-9)
        objective = float(-model.c @ values)
    gap = (bound - objective) / objective if bound is not None and objective else None
    return exact_milp._BackendSolve(
        status=status,
        values=values,
        best_bound=bound,
        node_count=1,
        mip_gap=gap,
        message="controlled backend result",
        time_to_first_feasible_s="not_available",
        time_to_best_s="not_available",
        root_lp_bound=None,
        backend="fixture",
        backend_version="fixture",
    )


@pytest.mark.parametrize(
    "backend_status,incumbent,bound,expected_status,certified",
    [
        (SolveStatus.FEASIBLE, True, 6.0, SolveStatus.FEASIBLE, False),
        (SolveStatus.TIMEOUT, True, 6.0, SolveStatus.TIMEOUT, False),
        (SolveStatus.TIMEOUT, False, 6.0, SolveStatus.TIMEOUT, False),
        (SolveStatus.INFEASIBLE, False, None, SolveStatus.INFEASIBLE, False),
        (SolveStatus.OPTIMAL, True, 3.0, SolveStatus.OPTIMAL, True),
        (SolveStatus.OPTIMAL, True, 6.0, SolveStatus.FEASIBLE, False),
    ],
)
def test_root_status_is_not_promoted_without_proof(
    monkeypatch, backend_status, incumbent, bound, expected_status, certified
) -> None:
    graph = build_graph(q=3, m=1)
    monkeypatch.setattr(
        exact_milp,
        "_solve_with_scipy",
        lambda model, *_: _backend_result(
            graph, model, backend_status, bound=bound, incumbent=incumbent
        ),
    )
    result = solve_longest_cycle(graph, root_strategy="canonical_vertex_transitive")

    assert result.status is expected_status
    assert result.certified is certified
    assert (result.selected_cycle is not None) is incumbent
    assert result.root_results[0]["status"] == backend_status.value
    if incumbent:
        assert result.validation.valid
        assert result.objective_value == 3
        assert result.best_bound == bound
        assert result.optimality_gap == pytest.approx((bound - 3) / 3)


@pytest.mark.parametrize("interrupted_bound", [6.0, None])
def test_all_roots_attempted_does_not_certify_an_interrupted_root(
    monkeypatch, interrupted_bound
) -> None:
    graph = build_graph(q=3, m=1)
    calls = []

    def backend(model, *_):
        status = SolveStatus.FEASIBLE if not calls else SolveStatus.OPTIMAL
        bound = interrupted_bound if not calls else 3.0
        calls.append(status)
        return _backend_result(graph, model, status, bound=bound)

    monkeypatch.setattr(exact_milp, "_solve_with_scipy", backend)
    result = solve_longest_cycle(graph)

    assert len(calls) == len(graph.vertices())
    assert result.status is SolveStatus.FEASIBLE
    assert not result.certified
    assert result.objective_value == 3
    assert result.best_bound == 6
    assert result.optimality_gap == 1


def test_unvisited_roots_keep_a_safe_global_bound(monkeypatch) -> None:
    graph = build_graph(q=3, m=1)
    calls = []

    def backend(model, *_):
        status = SolveStatus.OPTIMAL if not calls else SolveStatus.TIMEOUT
        incumbent = not calls
        calls.append(status)
        return _backend_result(graph, model, status, bound=3.0, incumbent=incumbent)

    monkeypatch.setattr(exact_milp, "_solve_with_scipy", backend)
    result = solve_longest_cycle(graph)

    assert len(calls) == 2
    assert result.status is SolveStatus.TIMEOUT
    assert not result.certified
    assert result.objective_value == 3
    assert result.best_bound == 6
    assert result.optimality_gap == 1


def test_proved_infeasible_roots_do_not_block_a_valid_global_optimum() -> None:
    graph = build_graph(q=3, m=1, state_blacklist=((0, 1, 0),))
    result = solve_longest_cycle(graph, solver_profile=SolverSettings(backend="highs", time_limit_s=30))

    assert result.status is SolveStatus.OPTIMAL
    assert result.certified
    assert result.objective_value == result.best_bound == 3
    assert {root["status"] for root in result.root_results} == {"optimal", "infeasible"}


def test_zero_weight_optimum_has_zero_gap(monkeypatch) -> None:
    states = build_graph(q=3, m=1).vertices()
    graph = build_graph(q=3, m=1, state_weights={state.as_tuple(): 0.0 for state in states})
    monkeypatch.setattr(
        exact_milp,
        "_solve_with_scipy",
        lambda model, *_: _backend_result(graph, model, SolveStatus.OPTIMAL, bound=0.0),
    )
    result = solve_longest_cycle(graph, objective=ObjectiveSpec(kind="weighted"))

    assert result.status is SolveStatus.OPTIMAL
    assert result.certified
    assert result.objective_value == result.best_bound == result.optimality_gap == 0


def test_gurobi_matches_independent_oracle_when_license_is_available() -> None:
    pytest.importorskip("gurobipy")
    graph = build_graph(q=3, m=1)
    oracle = maximum_cardinality_cycle(graph)
    result = solve_longest_cycle(
        graph,
        solver_profile=SolverSettings(backend="gurobi", time_limit_s=30, threads=1, random_seed=0),
    )
    if result.status is SolveStatus.BLOCKED:
        pytest.skip(result.message)
    assert result.status is SolveStatus.OPTIMAL
    assert result.certified
    assert result.objective_value == oracle.objective_value
    assert result.validation.valid
    assert result.backend == "gurobi"
    assert result.backend_version.startswith("gurobi-")
    assert result.time_to_first_feasible_s != "not_available"
    assert result.time_to_best_s != "not_available"
