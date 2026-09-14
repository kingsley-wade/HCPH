from hcph_acda.cycle_cover import build_cycle_cover
from hcph_acda.graph import build_graph


def test_full_occupancy_cover_is_legal_and_balanced() -> None:
    graph = build_graph(q=4, m=8)
    cover = build_cycle_cover(graph, occupancy=12, seed=0)

    assert cover.validate().valid, cover.validate().errors
    assert len(cover.selected_states) == 12 * 8
    assert all(len(layer) == 12 for layer in cover.selected_layers)
    assert cover.orbit_count == len(cover.components)
    assert sum(len(component) for component in cover.components) == len(cover.selected_states)
    assert all(len(set(component)) == len(component) for component in cover.components)


def test_cover_replay_is_deterministic() -> None:
    graph = build_graph(q=4, m=4)
    first = build_cycle_cover(graph, occupancy=6, seed=17)
    second = build_cycle_cover(graph, occupancy=6, seed=17)

    assert first.selected_layers == second.selected_layers
    assert first.matchings == second.matchings
    assert first.orbits == second.orbits
    assert first.components == second.components
    assert all(len(layer) == 6 for layer in first.selected_layers)


def test_first_return_orbits_match_component_count() -> None:
    graph = build_graph(q=3, m=3)
    cover = build_cycle_cover(graph, occupancy=4, seed=3)

    assert set(cover.permutation) == set(cover.selected_layers[0])
    assert set(cover.permutation.values()) == set(cover.selected_layers[0])
    assert cover.orbit_count == len(cover.components)
    for component in cover.components:
        assert cover.validate().valid
