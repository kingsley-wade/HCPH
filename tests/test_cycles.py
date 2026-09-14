from hcph_acda.cycles import maximum_cardinality_cycle, validate_cycle
from hcph_acda.graph import State, build_graph


def test_legal_cycle_and_illegal_variants() -> None:
    graph = build_graph(q=3, m=1)
    legal = (State(0, 1, 0), State(1, 2, 0), State(2, 0, 0))
    assert validate_cycle(graph, legal).valid
    assert not validate_cycle(graph, (State(0, 1, 0), State(1, 2, 0))).valid
    assert not validate_cycle(graph, (State(0, 1, 0), State(0, 1, 0))).valid
    assert not validate_cycle(graph, (State(0, 1, 0), State(9, 9, 0))).valid


def test_oracle_is_deterministic_and_returns_legal_cycle() -> None:
    graph = build_graph(q=3, m=2)
    first = maximum_cardinality_cycle(graph)
    second = maximum_cardinality_cycle(graph)
    assert first.objective_value == second.objective_value
    assert first.best_cycle == second.best_cycle
    assert first.best_cycle is not None
    assert validate_cycle(graph, first.best_cycle).valid


def test_oracle_handles_no_cycle_and_bound() -> None:
    graph = build_graph(
        q=3,
        m=1,
        state_blacklist=((a, b, 0) for a in range(3) for b in range(3) if a != b),
    )
    result = maximum_cardinality_cycle(graph, max_prefixes=100)
    assert result.best_cycle is None
    assert result.objective_value is None
    assert result.explored_prefixes <= 100


def test_weighted_validation_uses_state_weights() -> None:
    graph = build_graph(q=3, m=1, state_weights={(0, 1, 0): 4.5})
    cycle = (State(0, 1, 0), State(1, 2, 0), State(2, 0, 0))
    report = validate_cycle(graph, cycle)
    assert report.valid
    assert report.weight == 6.5
