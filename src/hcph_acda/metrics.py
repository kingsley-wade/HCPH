"""Shared structural and sequence metrics for graph experiments.

"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from copy import deepcopy
from functools import lru_cache
from typing import Iterable, Mapping

import networkx as nx
import numpy as np

from .cycle_cover import CycleCover
from .cycles import CycleValidation, validate_cycle
from .graph import State, StateGraph


@dataclass(frozen=True, slots=True)
class MetricValue:
    value: float | int | None
    status: str = "available"
    reason: str | None = None

    def as_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"value": self.value, "status": self.status}
        if self.reason is not None:
            result["reason"] = self.reason
        return result


def unavailable(reason: str) -> dict[str, object]:
    return MetricValue(None, status="not_available", reason=reason).as_dict()


def _maximum_bipartite_matching(
    graph: StateGraph,
    sources: Iterable[State],
    targets: Iterable[State],
) -> int:
    source_set = tuple(sorted(sources))
    target_set = frozenset(targets)
    matching: dict[State, State] = {}
    adjacency = {
        source: tuple(target for target in graph.successors(source) if target in target_set)
        for source in source_set
    }

    def augment(source: State, seen: set[State]) -> bool:
        for target in adjacency[source]:
            if target in seen:
                continue
            seen.add(target)
            previous = matching.get(target)
            if previous is None or augment(previous, seen):
                matching[target] = source
                return True
        return False

    count = 0
    for source in source_set:
        if augment(source, set()):
            count += 1
    return count


@lru_cache(maxsize=256)
def _cached_adjacent_layer_matching_diagnostics(graph: StateGraph) -> dict[str, object]:
    """Compute maximum matching and Hall deficiency for every phase boundary."""
    per_phase: list[dict[str, int]] = []
    deficiencies: list[int] = []
    for tau in range(graph.m):
        sources = graph.layer(tau)
        targets = graph.layer((tau + 1) % graph.m)
        cardinality = _maximum_bipartite_matching(graph, sources, targets)
        deficiency = max(len(sources) - cardinality, len(targets) - cardinality, 0)
        deficiencies.append(deficiency)
        per_phase.append(
            {
                "phase": tau,
                "source_size": len(sources),
                "target_size": len(targets),
                "matching_size": cardinality,
                "hall_deficiency": deficiency,
            }
        )
    return {
        "maximum_hall_deficiency": max(deficiencies, default=0),
        "all_boundaries_feasible": all(value == 0 for value in deficiencies),
        "per_phase": per_phase,
    }


def adjacent_layer_matching_diagnostics(graph: StateGraph) -> dict[str, object]:
    """Compute matching diagnostics once for an immutable graph instance.

    Heuristic result records repeatedly ask for the same graph-level values.
    """
    return deepcopy(_cached_adjacent_layer_matching_diagnostics(graph))


@lru_cache(maxsize=256)
def _cached_largest_scc_ratio(graph: StateGraph) -> float:
    """Return the cached largest strongly connected component ratio."""
    if not graph.vertices():
        return 0.0
    directed = nx.DiGraph()
    directed.add_nodes_from(graph.vertices())
    directed.add_edges_from((edge.source, edge.target) for edge in graph.edges())
    largest = max((len(component) for component in nx.strongly_connected_components(directed)), default=0)
    return largest / len(graph.vertices())


def largest_scc_ratio(graph: StateGraph) -> float:
    """Return |LSCC|/|V|, with zero for an empty graph."""
    return _cached_largest_scc_ratio(graph)


def channel_sequence(cycle: Iterable[State]) -> tuple[int, ...]:
    """Use the current channel ``b`` from each state as the hopping sequence."""
    return tuple(state.b for state in cycle)


def sequence_metrics(
    sequence_or_cycle: Iterable[int] | Iterable[State],
    *,
    q: int | None = None,
    full_profile_limit: int = 2048,
) -> dict[str, object]:
    """Compute channel occupancy imbalance and a periodic Hamming summary.

    ``q`` is explicit whenever the sequence is evaluated in a graph.  The exact Hamming maximum is computed with FFT convolution, so
    large schedules do not incur the quadratic cost of materializing every
    distance by a nested Python loop.  A full distance profile is retained for
    small schedules and represented as an explicit unavailable value for large
    schedules; ``h_max`` remains exact in both cases.
    """
    values = tuple(sequence_or_cycle)
    if values and isinstance(values[0], State):
        sequence = tuple(item.b for item in values)  # type: ignore[union-attr]
    else:
        sequence = tuple(int(item) for item in values)  # type: ignore[arg-type]
    if not sequence:
        return {
            "sequence_length": 0,
            "channel_counts": {},
            "channel_probabilities": {},
            "delta_occ": unavailable("empty sequence"),
            "h_max": unavailable("empty sequence"),
        }
    counts = Counter(sequence)
    if q is None:
        q = max(counts) + 1
    if q < 1:
        raise ValueError("q must be positive")
    invalid = sorted(channel for channel in counts if channel < 0 or channel >= q)
    if invalid:
        raise ValueError(f"sequence contains channels outside [0,{q}): {invalid}")
    length = len(sequence)
    probabilities = {str(channel): counts.get(channel, 0) / length for channel in range(q)}
    delta = max(abs(probability - 1.0 / q) for probability in probabilities.values())
    if length < 2:
        h_max = 0.0
        h_max_distance: int | None = None
        autocorrelations: dict[str, float] | dict[str, object] = {}
    else:
        # Circular autocorrelation of one-hot channel indicators.  Summing the
        # per-channel correlations gives the fraction of equal symbols at
        # each cyclic distance in O(q L log L) time.
        values = np.asarray(sequence, dtype=np.int64)
        correlation = np.zeros(length, dtype=np.float64)
        for channel in range(q):
            indicator = (values == channel).astype(np.float64)
            spectrum = np.fft.rfft(indicator)
            correlation += np.fft.irfft(spectrum * np.conjugate(spectrum), n=length)
        correlation = np.clip(correlation / length, 0.0, 1.0)
        positive = correlation[1:]
        max_value = float(np.max(positive)) if positive.size else 0.0
        max_indices = np.flatnonzero(np.isclose(positive, max_value, atol=1e-12))
        h_max_distance = int(max_indices[0] + 1) if max_indices.size else None
        h_max = max_value
        if length <= full_profile_limit:
            autocorrelations = {
                str(distance): float(correlation[distance]) for distance in range(1, length)
            }
        else:
            autocorrelations = unavailable(
                f"full autocorrelation profile omitted above {full_profile_limit} samples; h_max is exact"
            )
    return {
        "sequence_length": length,
        "channel_counts": {str(channel): count for channel, count in sorted(counts.items())},
        "channel_probabilities": probabilities,
        "delta_occ": MetricValue(delta).as_dict(),
        "h_max": MetricValue(h_max).as_dict(),
        "h_max_distance": h_max_distance,
        "hamming_autocorrelation": autocorrelations,
    }


def cycle_metrics(
    graph: StateGraph,
    cycle: Iterable[State] | None,
    *,
    cover: CycleCover | None = None,
    reference_best: float | None = None,
    reference_certified: bool = False,
) -> dict[str, object]:
    """Return common metrics for a candidate cycle and its graph."""
    sequence = tuple(cycle or ())
    validation: CycleValidation = validate_cycle(graph, sequence) if sequence else CycleValidation(False, ("no cycle",))
    cardinality = len(sequence) if validation.valid else None
    coverage = cardinality / len(graph.vertices()) if cardinality is not None and graph.vertices() else None
    layer_counts = Counter(state.tau for state in sequence) if validation.valid else Counter()
    layer_occupancy = {str(tau): layer_counts.get(tau, 0) for tau in range(graph.m)}
    weighted_utility = sum(graph.state_weight(state) for state in sequence) if validation.valid else None
    metrics: dict[str, object] = {
        "cardinality": cardinality,
        "coverage": coverage,
        "structural_gap": (1.0 - coverage) if coverage is not None else None,
        "weighted_utility": weighted_utility,
        "layer_occupancy": layer_occupancy,
        "layer_balanced": len(set(layer_occupancy.values())) <= 1 if validation.valid else False,
        "validation_passed": validation.valid,
        "validation_errors": list(validation.errors),
        "largest_scc_ratio": largest_scc_ratio(graph),
        "hall": adjacent_layer_matching_diagnostics(graph),
        "orbit_count": cover.orbit_count if cover is not None else unavailable("no cycle cover supplied"),
    }
    if reference_best is None:
        metrics["gap_to_reference"] = unavailable("no exact reference supplied")
        metrics["reference_certified"] = False
    else:
        metrics["gap_to_reference"] = (reference_best - cardinality) / reference_best if cardinality is not None and reference_best else None
        metrics["reference_certified"] = reference_certified
        metrics["reference_kind"] = "certified_optimum" if reference_certified else "uncertified_incumbent_or_bound"
    metrics.update(
        sequence_metrics(channel_sequence(sequence), q=graph.q)
        if validation.valid
        else sequence_metrics((), q=graph.q)
    )
    return metrics


def graph_metrics(graph: StateGraph, *, cover: CycleCover | None = None) -> dict[str, object]:
    """Return graph-only diagnostics used by perturbation experiments."""
    hall = adjacent_layer_matching_diagnostics(graph)
    return {
        "num_vertices": len(graph.vertices()),
        "num_edges": len(graph.edges()),
        "largest_scc_ratio": largest_scc_ratio(graph),
        "hall": hall,
        "orbit_count": cover.orbit_count if cover is not None else unavailable("no cycle cover supplied"),
    }


def has_directed_cycle(graph: StateGraph) -> bool:
    """Return whether the graph contains any directed cycle.

    Strongly connected components are sufficient here and avoid enumerating
    all simple cycles on the larger perturbation instances.
    """
    if not graph.vertices() or not graph.edges():
        return False
    directed = nx.DiGraph()
    directed.add_nodes_from(graph.vertices())
    directed.add_edges_from((edge.source, edge.target) for edge in graph.edges())
    return any(
        len(component) > 1
        or any(directed.has_edge(vertex, vertex) for vertex in component)
        for component in nx.strongly_connected_components(directed)
    )


def perturbation_diagnostics(
    graph: StateGraph,
    *,
    cover: CycleCover | None = None,
    cycle: Iterable[State] | None = None,
    orbit_count: int | None = None,
) -> dict[str, object]:
    """Classify structural failure modes without overclaiming infeasibility.

    The booleans expose all observed mechanisms. 
    """
    graph_report = graph.validate()
    hall = adjacent_layer_matching_diagnostics(graph)
    scc_ratio = largest_scc_ratio(graph)
    cycle_exists = has_directed_cycle(graph)
    selected_valid = False
    if cycle is not None:
        selected_valid = validate_cycle(graph, tuple(cycle)).valid
    effective_orbit_count = cover.orbit_count if cover is not None else orbit_count
    if not graph_report.passed:
        category = "invalid_graph"
    elif not cycle_exists:
        category = "no_directed_cycle"
    elif hall["maximum_hall_deficiency"] > 0:
        category = "local_hall_deficiency"
    elif scc_ratio < 1.0:
        category = "loss_of_strong_connectivity"
    elif effective_orbit_count is not None and effective_orbit_count > 1:
        category = "observed_cover_fragmentation"
    elif cycle is not None and not selected_valid:
        category = "invalid_selected_cycle"
    else:
        category = "no_observed_structural_failure"
    observed_fragmentation = effective_orbit_count is not None and effective_orbit_count > 1
    category_labels = {
        "invalid_graph": "invalid graph",
        "no_directed_cycle": "no directed cycle",
        "local_hall_deficiency": "local shortage",
        "loss_of_strong_connectivity": "connectivity loss",
        "single_orbit_obstruction": "observed cover fragmentation",
        "observed_cover_fragmentation": "observed cover fragmentation",
        "invalid_selected_cycle": "invalid selected cycle",
        "no_observed_structural_failure": "no observed failure",
    }
    return {
        "graph_valid": graph_report.passed,
        "graph_validation_errors": list(graph_report.errors),
        "has_directed_cycle": cycle_exists,
        "largest_scc_ratio": scc_ratio,
        "hall": hall,
        "orbit_count": effective_orbit_count if effective_orbit_count is not None else unavailable("no cycle cover supplied"),
        "selected_cycle_valid": selected_valid,
        "diagnostic_category": category,
        "diagnostic_category_label": category_labels.get(category, category.replace("_", " ")),
        "observed_cover_fragmentation": observed_fragmentation,
        "infeasibility_certificate": False,
        "fragmentation_evidence": (
            "one_observed_heuristic_cover_orbit_count"
            if observed_fragmentation
            else "not_observed"
        ),
        "local_hall_failure": hall["maximum_hall_deficiency"] > 0,
        "strong_connectivity_loss": scc_ratio < 1.0,
        # Legacy alias retained for readers of pre-revision raw records.
        "single_orbit_obstruction": observed_fragmentation,
    }


def optional_graph_metric(graph: StateGraph, name: str, *, max_vertices: int = 5000) -> dict[str, object]:
    """Compute a secondary NetworkX metric only within a declared size range."""
    if len(graph.vertices()) > max_vertices:
        return unavailable(f"{name} disabled above {max_vertices} vertices")
    directed = nx.DiGraph()
    directed.add_nodes_from(graph.vertices())
    directed.add_edges_from((edge.source, edge.target) for edge in graph.edges())
    if name == "directed_girth":
        lengths = [len(cycle) for cycle in nx.simple_cycles(directed)]
        return MetricValue(min(lengths) if lengths else None, reason=None if lengths else "no directed cycle").as_dict()
    if name == "cycle_length_spectrum":
        return {"status": "available", "value": sorted({len(cycle) for cycle in nx.simple_cycles(directed)})}
    if name == "directed_diameter":
        if not nx.is_strongly_connected(directed):
            return unavailable("graph is not strongly connected")
        return MetricValue(nx.diameter(directed)).as_dict()
    return unavailable(f"unknown optional metric: {name}")
