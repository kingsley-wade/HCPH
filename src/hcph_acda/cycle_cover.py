"""Layer-balanced cycle covers and first-return orbit decomposition.

The cover representation is independent of the exact MILP
backend.  A cover chooses the same number of states in every phase layer and
uses a perfect bipartite matching between every pair of consecutive layers.
The composition of those matchings is a permutation on the phase-zero
states.  Its orbits are exactly the directed cycles of the resulting cover.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping

from .anytime import CycleObserver
from .cycles import CycleValidation, validate_cycle
from .graph import State, StateGraph


class CoverError(ValueError):
    """Raised when a requested layer-balanced cover cannot be constructed."""


@dataclass(frozen=True, slots=True)
class LayerMatching:
    """A bijection from selected states in phase ``tau`` to phase ``tau+1``."""

    tau: int
    pairs: tuple[tuple[State, State], ...]

    @property
    def mapping(self) -> Mapping[State, State]:
        return {source: target for source, target in self.pairs}


@dataclass(frozen=True, slots=True)
class CycleCover:
    """Immutable balanced cover with derived permutation/orbit information."""

    graph: StateGraph
    occupancy: int
    selected_layers: tuple[tuple[State, ...], ...]
    matchings: tuple[LayerMatching, ...]
    permutation: Mapping[State, State]
    orbits: tuple[tuple[State, ...], ...]
    components: tuple[tuple[State, ...], ...]
    seed: int

    @property
    def orbit_count(self) -> int:
        return len(self.orbits)

    @property
    def selected_states(self) -> tuple[State, ...]:
        return tuple(state for layer in self.selected_layers for state in layer)

    def largest_component(self) -> tuple[State, ...] | None:
        if not self.components:
            return None
        return max(
            self.components,
            key=lambda component: (
                len(component),
                tuple(item.as_tuple() for item in component),
            ),
        )

    def validate(self) -> CycleValidation:
        """Validate every cover component ."""
        errors: list[str] = []
        if len(self.selected_layers) != self.graph.m:
            errors.append("selected layer count does not match graph period")
        if any(len(layer) != self.occupancy for layer in self.selected_layers):
            errors.append("selected layers do not have equal occupancy")
        if len(self.matchings) != self.graph.m:
            errors.append("matching count does not match graph period")
        for matching in self.matchings:
            sources = {source for source, _ in matching.pairs}
            targets = {target for _, target in matching.pairs}
            if len(sources) != self.occupancy or len(targets) != self.occupancy:
                errors.append(f"matching at phase {matching.tau} is not bijective")
            for source, target in matching.pairs:
                if not self.graph.contains_edge(source, target):
                    errors.append(f"matching uses absent edge {source}->{target}")
        for component in self.components:
            report = validate_cycle(self.graph, component)
            if not report.valid:
                errors.extend(report.errors)
        return CycleValidation(not errors, tuple(errors))


def _ordered_candidates(
    graph: StateGraph,
    sources: tuple[State, ...],
    targets: frozenset[State],
    rng: random.Random,
    *,
    greedy: bool = False,
) -> dict[State, tuple[State, ...]]:
    """Return deterministic, seeded adjacency lists for a matching search."""
    adjacency: dict[State, tuple[State, ...]] = {}
    target_degrees = Counter(
        target for source in sources for target in graph.successors(source) if target in targets
    ) if greedy else None
    for source in sources:
        candidates = [target for target in graph.successors(source) if target in targets]
        if greedy:
            candidates.sort(key=lambda target: (target_degrees[target], target))
        else:
            candidates.sort()
            rng.shuffle(candidates)
        adjacency[source] = tuple(candidates)
    return adjacency


def _perfect_matching(
    graph: StateGraph,
    sources: tuple[State, ...],
    targets: tuple[State, ...],
    rng: random.Random,
    *,
    greedy: bool = False,
) -> LayerMatching | None:
    """Find a seeded perfect matching using augmenting paths.
    """
    if len(sources) != len(targets):
        return None
    # The unrestricted graph has a direct matching.  For each middle channel
    # b, rotate the q-1 possible predecessor channels onto the q-1 possible
    # next channels.  This avoids an O(|X_tau|^3) augmenting-path search for
    # the large full-occupancy matrices while retaining the general search
    # below for blacklisted or sampled layers.
    if not greedy and graph.is_unrestricted_canonical() and len(sources) == graph.q * (graph.q - 1):
        source_set = frozenset(sources)
        target_set = frozenset(targets)
        if all(source.tau == sources[0].tau for source in sources) and all(
            target.tau == targets[0].tau for target in targets
        ):
            pairs: list[tuple[State, State]] = []
            for b in range(graph.q):
                # Use one shuffled ordering for both sides and a non-zero
                # cyclic shift.  The shift is a derangement of the possible
                # predecessor channels, so every mapped pair satisfies
                # c != a while still covering every target exactly once.
                channels = [channel for channel in range(graph.q) if channel != b]
                rng.shuffle(channels)
                shift = 1 + (rng.randrange(len(channels) - 1) if len(channels) > 2 else 0)
                successors = channels[shift:] + channels[:shift]
                for a, c in zip(channels, successors):
                    source = State(a, b, sources[0].tau)
                    target = State(b, c, targets[0].tau)
                    if source not in source_set or target not in target_set:
                        break
                    pairs.append((source, target))
                else:
                    continue
                break
            if len(pairs) == len(sources) and len({target for _, target in pairs}) == len(targets):
                return LayerMatching(tau=sources[0].tau, pairs=tuple(sorted(pairs)))
    source_order = list(sources)
    target_set = frozenset(targets)
    if greedy:
        # Fewest legal choices first, with stable state-order ties. Augmenting
        # paths retain matching feasibility when a greedy choice must move.
        source_order.sort(key=lambda source: (
            sum(target in target_set for target in graph.successors(source)), source
        ))
    else:
        source_order.sort()
        rng.shuffle(source_order)
    adjacency = _ordered_candidates(graph, tuple(source_order), target_set, rng, greedy=greedy)
    matched_source: dict[State, State] = {}

    def augment(source: State, seen: set[State]) -> bool:
        for target in adjacency[source]:
            if target in seen:
                continue
            seen.add(target)
            previous = matched_source.get(target)
            if previous is None or augment(previous, seen):
                matched_source[target] = source
                return True
        return False

    for source in source_order:
        if not augment(source, set()):
            return None
    pairs = tuple(sorted(((source, target) for target, source in matched_source.items()), key=lambda item: item[0]))
    if len(pairs) != len(sources):
        return None
    return LayerMatching(tau=sources[0].tau if sources else 0, pairs=pairs)


def _decompose_permutation(permutation: Mapping[State, State]) -> tuple[tuple[State, ...], ...]:
    """Return deterministic cyclic orbits of a finite permutation."""
    remaining = set(permutation)
    result: list[tuple[State, ...]] = []
    while remaining:
        start = min(remaining)
        orbit: list[State] = []
        current = start
        while current not in orbit:
            orbit.append(current)
            remaining.discard(current)
            current = permutation[current]
        if current != start:
            raise CoverError("first-return map is not a permutation")
        result.append(tuple(orbit))
    return tuple(result)


def _derive_permutation(
    selected_layers: tuple[tuple[State, ...], ...],
    matchings: tuple[LayerMatching, ...],
) -> dict[State, State]:
    base = selected_layers[0]
    maps = [matching.mapping for matching in matchings]
    permutation: dict[State, State] = {}
    for state in base:
        current = state
        for mapping in maps:
            try:
                current = mapping[current]
            except KeyError as exc:
                raise CoverError("matching chain is not closed across phase layers") from exc
        permutation[state] = current
    if set(permutation.values()) != set(base):
        raise CoverError("first-return map does not map phase zero to itself")
    return permutation


def _derive_components(
    selected_layers: tuple[tuple[State, ...], ...],
    matchings: tuple[LayerMatching, ...],
    orbits: tuple[tuple[State, ...], ...],
) -> tuple[tuple[State, ...], ...]:
    maps = [matching.mapping for matching in matchings]
    components: list[tuple[State, ...]] = []
    for orbit in orbits:
        path: list[State] = []
        for base in orbit:
            current = base
            for mapping in maps:
                path.append(current)
                current = mapping[current]
        if current != orbit[0]:
            raise CoverError("orbit/component traversal does not close")
        components.append(tuple(path))
    return tuple(components)


def _make_cover(
    graph: StateGraph,
    selected_layers: tuple[tuple[State, ...], ...],
    matchings: tuple[LayerMatching, ...],
    seed: int,
) -> CycleCover:
    permutation = _derive_permutation(selected_layers, matchings)
    orbits = _decompose_permutation(permutation)
    components = _derive_components(selected_layers, matchings, orbits)
    cover = CycleCover(
        graph=graph,
        occupancy=len(selected_layers[0]) if selected_layers else 0,
        selected_layers=selected_layers,
        matchings=matchings,
        permutation=permutation,
        orbits=orbits,
        components=components,
        seed=seed,
    )
    report = cover.validate()
    if not report.valid:
        raise CoverError("constructed cover failed validation: " + "; ".join(report.errors[:4]))
    return cover


def _orbit_subset(
    orbits: tuple[tuple[State, ...], ...],
    target: int,
    rng: random.Random,
) -> tuple[int, ...] | None:
    """Choose cover orbits whose phase-zero cardinalities sum to ``target``."""
    order = list(range(len(orbits)))
    rng.shuffle(order)
    choices: dict[int, tuple[int, ...]] = {0: ()}
    for index in order:
        size = len(orbits[index])
        for total, selected in tuple(sorted(choices.items(), reverse=True)):
            candidate = total + size
            if candidate <= target and candidate not in choices:
                choices[candidate] = selected + (index,)
        if target in choices:
            return tuple(sorted(choices[target]))
    return choices.get(target)


def _restrict_cover_to_orbits(
    cover: CycleCover,
    orbit_indices: tuple[int, ...],
) -> CycleCover:
    selected_states = {
        state
        for index in orbit_indices
        for state in cover.components[index]
    }
    selected_layers = tuple(
        tuple(sorted(state for state in cover.selected_layers[tau] if state in selected_states))
        for tau in range(cover.graph.m)
    )
    matchings = tuple(
        LayerMatching(
            tau=matching.tau,
            pairs=tuple(
                (source, target)
                for source, target in matching.pairs
                if source in selected_states and target in selected_states
            ),
        )
        for matching in cover.matchings
    )
    return _make_cover(cover.graph, selected_layers, matchings, seed=cover.seed)


def _cover_from_orbit_subset(
    graph: StateGraph,
    occupancy: int,
    rng: random.Random,
    *,
    seed: int,
    max_attempts: int,
    greedy: bool = False,
) -> CycleCover | None:
    """Construct a target cover as a union of full-cover components."""
    capacities = tuple(len(graph.layer(tau)) for tau in range(graph.m))
    if len(set(capacities)) != 1 or occupancy > capacities[0]:
        return None
    full_layers = tuple(tuple(graph.layer(tau)) for tau in range(graph.m))
    for attempt in range(max_attempts):
        matchings: list[LayerMatching] = []
        for tau in range(graph.m):
            matching = _perfect_matching(
                graph,
                full_layers[tau],
                full_layers[(tau + 1) % graph.m],
                rng,
                greedy=greedy,
            )
            if matching is None:
                break
            matchings.append(matching)
        if len(matchings) != graph.m:
            continue
        full_cover = _make_cover(graph, full_layers, tuple(matchings), seed=seed + attempt)
        selected = _orbit_subset(full_cover.orbits, occupancy, rng)
        if selected is not None:
            return _restrict_cover_to_orbits(full_cover, selected)
    return None


def _select_layers(
    graph: StateGraph,
    occupancy: int,
    rng: random.Random,
) -> tuple[tuple[State, ...], ...]:
    layers: list[tuple[State, ...]] = []
    for tau in range(graph.m):
        available = list(graph.layer(tau))
        if len(available) < occupancy:
            raise CoverError(f"phase {tau} has only {len(available)} states; occupancy={occupancy}")
        available.sort()
        if occupancy < len(available):
            selected = tuple(sorted(rng.sample(available, occupancy)))
        else:
            selected = tuple(available)
        layers.append(selected)
    return tuple(layers)


def build_cycle_cover(
    graph: StateGraph,
    *,
    occupancy: int | None = None,
    seed: int = 0,
    max_attempts: int = 100,
    selected_layers: Iterable[Iterable[State]] | None = None,
    initialization: str = "seeded",
) -> CycleCover:
    
    if initialization not in {"seeded", "greedy"}:
        raise CoverError(f"unknown cover initialization: {initialization}")
    greedy = initialization == "greedy"
    if graph.m < 1:
        raise CoverError("a graph must have at least one phase")
    capacities = [len(graph.layer(tau)) for tau in range(graph.m)]
    if not capacities or min(capacities) < 1:
        raise CoverError("every phase must contain at least one state")
    target = min(capacities) if occupancy is None else int(occupancy)
    if target < 1 or target > min(capacities):
        raise CoverError(f"occupancy must be in [1,{min(capacities)}], got {target}")
    rng = random.Random(seed)
    fixed_layers = None
    if selected_layers is not None:
        fixed_layers = tuple(tuple(sorted(layer)) for layer in selected_layers)
        if len(fixed_layers) != graph.m or any(len(layer) != target for layer in fixed_layers):
            raise CoverError("selected_layers must contain one equally sized layer per phase")
        if any(not all(graph.contains_vertex(state) for state in layer) for layer in fixed_layers):
            raise CoverError("selected_layers contains an absent state")
    if fixed_layers is None:
        orbit_cover = _cover_from_orbit_subset(
            graph,
            target,
            rng,
            seed=seed,
            max_attempts=max(1, max_attempts),
            greedy=greedy,
        )
        if orbit_cover is not None:
            return orbit_cover
    for attempt in range(max(1, max_attempts)):
        layers = fixed_layers or _select_layers(graph, target, rng)
        matchings: list[LayerMatching] = []
        failed = False
        for tau in range(graph.m):
            matching = _perfect_matching(
                graph,
                layers[tau],
                layers[(tau + 1) % graph.m],
                rng,
                greedy=greedy,
            )
            if matching is None:
                failed = True
                break
            matchings.append(matching)
        if not failed:
            return _make_cover(graph, layers, tuple(matchings), seed=seed + attempt)
        if fixed_layers is not None:
            break
    raise CoverError(
        f"no balanced cover found for occupancy={target} after {max(1, max_attempts)} attempts"
    )


def _swap_matching(
    graph: StateGraph,
    matching: LayerMatching,
    first: State,
    second: State,
) -> LayerMatching | None:
    mapping = matching.mapping
    target_first = mapping.get(first)
    target_second = mapping.get(second)
    if target_first is None or target_second is None or target_first == target_second:
        return None
    if not graph.contains_edge(first, target_second) or not graph.contains_edge(second, target_first):
        return None
    changed = dict(mapping)
    changed[first], changed[second] = target_second, target_first
    return LayerMatching(matching.tau, tuple(sorted(changed.items())))


def merge_cover_orbits(
    cover: CycleCover,
    *,
    seed: int = 0,
    max_moves: int = 1000,
    orbit_guided: bool = True,
    max_candidates_per_round: int = 4000,
    deadline: float | None = None,
    observer: CycleObserver | None = None,
) -> tuple[CycleCover, tuple[dict[str, object], ...]]:
    """Try legal two-edge switches that reduce the number of cover orbits."""
    rng = random.Random(seed)
    current = cover
    history: list[dict[str, object]] = []
    objective_name = "orbit_count" if orbit_guided else "largest_component"
    for _ in range(max(0, max_moves)):
        if deadline is not None and time.perf_counter() >= deadline:
            history.append(
                {
                    "kind": "matching_swap_search",
                    "objective": objective_name,
                    "accepted": False,
                    "stop_reason": "time_limit",
                }
            )
            break
        current_component_size = len(current.largest_component() or ())
        if (
            current.orbit_count <= 1
            if orbit_guided
            else current_component_size >= current.occupancy * current.graph.m
        ):
            break
        # Materializing every pair is quadratic in the layer size and becomes
        # needlessly large for q=16.  Sample a bounded, seeded candidate set;
        # the accepted move is still checked by rebuilding and validating the
        # complete cover.
        all_sources: list[tuple[int, tuple[State, ...]]] = [
            (tau, tuple(sorted(source for source, _ in matching.pairs)))
            for tau, matching in enumerate(current.matchings)
        ]
        total_pairs = sum(len(sources) * (len(sources) - 1) // 2 for _, sources in all_sources)
        candidates: list[tuple[int, State, State]] = []
        if total_pairs <= max_candidates_per_round:
            for tau, sources in all_sources:
                for index, first in enumerate(sources):
                    for second in sources[index + 1 :]:
                        candidates.append((tau, first, second))
            rng.shuffle(candidates)
        else:
            seen: set[tuple[int, State, State]] = set()
            while len(candidates) < max_candidates_per_round:
                tau, sources = rng.choice(all_sources)
                if len(sources) < 2:
                    break
                first, second = rng.sample(list(sources), 2)
                if second < first:
                    first, second = second, first
                candidate_key = (tau, first, second)
                if candidate_key not in seen:
                    seen.add(candidate_key)
                    candidates.append(candidate_key)
        accepted: CycleCover | None = None
        before = current.orbit_count
        for tau, first, second in candidates:
            if deadline is not None and time.perf_counter() >= deadline:
                history.append(
                    {
                        "kind": "matching_swap_search",
                        "objective": objective_name,
                        "accepted": False,
                        "stop_reason": "time_limit",
                    }
                )
                return current, tuple(history)
            swapped = _swap_matching(current.graph, current.matchings[tau], first, second)
            if swapped is None:
                continue
            matchings = list(current.matchings)
            matchings[tau] = swapped
            try:
                candidate = _make_cover(
                    current.graph,
                    current.selected_layers,
                    tuple(matchings),
                    seed=current.seed,
                )
            except CoverError:
                continue
            if orbit_guided:
                improves = candidate.orbit_count < before
            else:
                # The no-orbit ablation uses only the size of the largest
                # connected component as its acceptance objective.
                improves = len(candidate.largest_component() or ()) > current_component_size
            if improves:
                accepted = candidate
                history.append(
                    {
                        "kind": "matching_swap",
                        "objective": objective_name,
                        "phase": tau,
                        "before_orbits": before,
                        "after_orbits": candidate.orbit_count,
                        "before_component_size": current_component_size,
                        "after_component_size": len(candidate.largest_component() or ()),
                        "accepted": True,
                    }
                )
                break
        if accepted is None:
            history.append(
                {
                    "kind": "matching_swap_search",
                    "objective": objective_name,
                    "before_orbits": before,
                    "after_orbits": before,
                    "before_component_size": current_component_size,
                    "after_component_size": current_component_size,
                    "accepted": False,
                }
            )
            break
        current = accepted
        if observer is not None:
            observer(current.largest_component(), "matching_swap")
    return current, tuple(history)
