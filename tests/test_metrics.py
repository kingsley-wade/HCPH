from hcph_acda.graph import State, build_graph
from hcph_acda.metrics import (
    adjacent_layer_matching_diagnostics,
    cycle_metrics,
    graph_metrics,
    sequence_metrics,
)


def test_sequence_metrics_match_hand_computation() -> None:
    result = sequence_metrics((0, 1, 2, 3))
    assert result["sequence_length"] == 4
    assert result["channel_counts"] == {"0": 1, "1": 1, "2": 1, "3": 1}
    assert result["delta_occ"]["value"] == 0.0
    assert result["h_max"]["value"] == 0.0


def test_graph_hall_and_scc_metrics_on_unrestricted_graph() -> None:
    graph = build_graph(q=4, m=3)
    hall = adjacent_layer_matching_diagnostics(graph)
    assert hall["maximum_hall_deficiency"] == 0
    assert hall["all_boundaries_feasible"] is True
    assert graph_metrics(graph)["largest_scc_ratio"] == 1.0


def test_cycle_metrics_report_balance_and_coverage() -> None:
    graph = build_graph(q=3, m=2)
    cycle = (
        State(2, 0, 0),
        State(0, 1, 1),
        State(1, 2, 0),
        State(2, 0, 1),
        State(0, 1, 0),
        State(1, 2, 1),
    )
    metrics = cycle_metrics(graph, cycle)
    assert metrics["validation_passed"] is True
    assert metrics["cardinality"] == 6
    assert metrics["coverage"] == 6 / len(graph.vertices())
