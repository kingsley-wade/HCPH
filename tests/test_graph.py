import pytest

from hcph_acda.graph import (
    GraphError,
    State,
    build_graph,
    build_phase_blacklist_graph,
    phase_channel_blacklist,
    randomly_delete_transitions,
)


@pytest.mark.parametrize("m", [1, 2, 3, 6])
def test_unrestricted_canonical_counts_and_degrees(m: int) -> None:
    graph = build_graph(q=4, m=m)
    assert len(graph.vertices()) == 12 * m
    assert len(graph.edges()) == 24 * m
    assert graph.validate().passed, graph.validate().errors
    assert all(len(graph.successors(state)) == 2 for state in graph.vertices())
    assert all(len(graph.predecessors(state)) == 2 for state in graph.vertices())


def test_general_unrestricted_count() -> None:
    graph = build_graph(q=5, m=4)
    assert len(graph.vertices()) == 5 * 4 * 4
    assert len(graph.edges()) == 5 * 4 * 3 * 4


def test_edges_shift_history_and_phase() -> None:
    graph = build_graph(q=4, m=5)
    for edge in graph.edges():
        assert edge.target.a == edge.source.b
        assert edge.target.b not in edge.source.as_tuple()[:2]
        assert edge.target.tau == (edge.source.tau + 1) % graph.m


def test_blacklists_and_availability_are_applied() -> None:
    graph = build_graph(
        q=4,
        m=3,
        availability={"by_phase": {1: (0, 1, 2)}},
        state_blacklist=((0, 1, 0),),
        transition_blacklist=(((1, 2, 0), (2, 3, 1)),),
    )
    assert State(0, 1, 0) not in graph.vertices()
    assert all(state.a in (0, 1, 2) and state.b in (0, 1, 2) for state in graph.layer(1))
    assert not graph.contains_edge(State(1, 2, 0), State(2, 3, 1))
    assert graph.validate().passed


def test_fingerprint_is_deterministic_and_changes_with_constraints() -> None:
    first = build_graph(q=4, m=3)
    second = build_graph(q=4, m=3)
    changed = build_graph(q=4, m=3, state_blacklist=((0, 1, 0),))
    assert first.fingerprint() == second.fingerprint()
    assert first.fingerprint() != changed.fingerprint()
    assert first.is_unrestricted_canonical()
    assert not changed.is_unrestricted_canonical()


def test_invalid_graph_inputs_fail_fast() -> None:
    with pytest.raises(GraphError, match="only k=2"):
        build_graph(q=4, m=2, k=3)
    with pytest.raises(GraphError, match="at least 3"):
        build_graph(q=2, m=2)
    with pytest.raises(GraphError, match="positive"):
        build_graph(q=4, m=0)
    with pytest.raises(GraphError, match="invalid state blacklist"):
        build_graph(q=4, m=2, state_blacklist=((0, 0, 0),))
    with pytest.raises(GraphError, match="state weights"):
        build_graph(q=4, m=2, state_weights={(0, 1, 0): -1})


def test_transition_deletion_is_seeded_and_replayable() -> None:
    graph = build_graph(q=4, m=4)
    first, first_manifest = randomly_delete_transitions(graph, probability=0.2, seed=17)
    second, second_manifest = randomly_delete_transitions(graph, probability=0.2, seed=17)

    assert first.fingerprint() == second.fingerprint()
    assert first_manifest == second_manifest
    assert first_manifest["base_graph_fingerprint"] == graph.fingerprint()
    assert first_manifest["deleted_edge_count"] == len(first_manifest["deleted_edges"])
    assert first.validate().passed


def test_phase_blacklist_is_seeded_and_validates_bounds() -> None:
    available, blocked = phase_channel_blacklist(q=4, m=4, blacklist_size=1, seed=9)
    replay_available, replay_blocked = phase_channel_blacklist(
        q=4, m=4, blacklist_size=1, seed=9
    )
    graph, manifest = build_phase_blacklist_graph(q=4, m=4, blacklist_size=1, seed=9)

    assert (available, blocked) == (replay_available, replay_blocked)
    assert all(len(values) == 3 for values in available.values())
    assert all(len(values) == 1 for values in blocked.values())
    assert manifest["graph_fingerprint"] == graph.fingerprint()
    assert graph.validate().passed
    with pytest.raises(GraphError, match="\[0,1\]"):
        randomly_delete_transitions(graph, probability=1.01, seed=0)
    with pytest.raises(GraphError, match="blacklist_size"):
        phase_channel_blacklist(q=4, m=4, blacklist_size=4, seed=0)
