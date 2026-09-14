import pytest

from hcph_acda.baselines import run_greedy_extension, run_largest_component, run_random_admissible
from hcph_acda.graph import build_graph
from hcph_acda.lccm import _select_deletion_orbit, run_lccm_variant
from hcph_acda.cycle_cover import build_cycle_cover


def test_baselines_and_lccm_return_legal_reproducible_results() -> None:
    graph = build_graph(q=4, m=4)
    first = run_largest_component(graph, seed=5)
    second = run_largest_component(graph, seed=5)
    assert first.validation.valid
    assert first.selected_cycle == second.selected_cycle
    assert run_random_admissible(graph, seed=2).validation.valid
    assert run_greedy_extension(graph, seed=2).validation.valid
    lccm = run_lccm_variant(graph, seed=5, variant="full")
    assert lccm.validation.valid
    assert lccm.metrics["layer_balanced"] is True
    assert lccm.final_orbit_count is not None


def test_lccm_ablation_names_are_distinct() -> None:
    graph = build_graph(q=4, m=4)
    names = {run_lccm_variant(graph, seed=1, variant=variant).method for variant in ("full", "no-orbit", "random-delete", "no-reinsert")}
    assert names == {"LCCM-full", "LCCM-no-orbit", "LCCM-random-delete", "LCCM-no-reinsert"}


def test_baseline_records_explicit_search_budget() -> None:
    graph = build_graph(q=4, m=4)
    result = run_random_admissible(graph, seed=7, max_steps=4, max_starts=1)

    budget = result.metrics["search_budget"]
    assert budget["max_steps"] == 4
    assert budget["max_starts"] == 1
    assert budget["starts_used"] == 1
    assert len(result.selected_cycle or ()) <= 4
    assert result.status in {"feasible", "timeout"}


def test_baseline_rejects_non_cycle_budget() -> None:
    graph = build_graph(q=4, m=2)
    with pytest.raises(ValueError, match="max_steps"):
        run_random_admissible(graph, max_steps=1)
    with pytest.raises(ValueError, match="max_starts"):
        run_greedy_extension(graph, max_starts=0)


def test_deletion_strategy_is_semantically_distinct() -> None:
    graph = build_graph(q=4, m=8)
    cover = build_cycle_cover(graph, occupancy=8, seed=4)

    guided = _select_deletion_orbit(cover, seed=4, strategy="guided")
    random_choice = _select_deletion_orbit(cover, seed=4, strategy="random")
    assert guided is not None
    assert random_choice is not None
    assert len(guided) == min(len(orbit) for orbit in cover.orbits)
    assert random_choice in cover.orbits


def test_lccm_history_records_variant_decisions() -> None:
    graph = build_graph(q=4, m=8)
    full = run_lccm_variant(graph, seed=3, variant="full", occupancy=4)
    random_delete = run_lccm_variant(graph, seed=3, variant="random-delete", occupancy=4)
    no_orbit = run_lccm_variant(graph, seed=3, variant="no-orbit", occupancy=4)
    no_reinsert = run_lccm_variant(graph, seed=3, variant="no-reinsert", occupancy=4)

    assert any(item.get("objective") == "orbit_count" for item in full.history)
    assert any(item.get("selection_basis") == "uniform_random_orbit" for item in random_delete.history)
    assert any(item.get("objective") == "largest_component" for item in no_orbit.history)
    assert not any(item.get("kind") == "phase_balanced_reinsert_local_improvement" for item in no_reinsert.history)


def test_no_orbit_reinsertion_does_not_use_orbit_tie_break() -> None:
    graph = build_graph(q=4, m=8)
    result = run_lccm_variant(graph, seed=3, variant="no-orbit", occupancy=4)

    reinsertion_events = [
        item
        for item in result.history
        if item.get("kind") == "phase_balanced_reinsert_local_improvement"
    ]
    assert reinsertion_events
    assert all(item.get("objective") == "largest_component" for item in reinsertion_events)


def test_lccm_deadline_stops_before_later_phases() -> None:
    graph = build_graph(q=4, m=8)
    result = run_lccm_variant(
        graph,
        seed=3,
        variant="full",
        occupancy=4,
        time_limit_s=1e-9,
    )
    assert result.metrics["lccm_budget"]["timed_out"] is True
    assert not any(
        item.get("kind") in {
            "phase_balanced_delete_rematch",
            "phase_balanced_reinsert_local_improvement",
        }
        and item.get("accepted") is True
        for item in result.history
    )
