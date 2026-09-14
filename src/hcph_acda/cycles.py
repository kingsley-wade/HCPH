"""Solver-independent cycle validation and bounded enumeration oracle."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from collections import Counter
from typing import Iterable

from .graph import State, StateGraph


@dataclass(frozen=True, slots=True)
class CycleValidation:
    valid: bool
    errors: tuple[str, ...] = ()
    cardinality: int = 0
    weight: float = 0.0


@dataclass(frozen=True, slots=True)
class CycleReport:
    """Generalization-facing validation and measurement for one cycle."""

    valid: bool
    errors: tuple[str, ...]
    cardinality: int
    coverage: float | None
    weight: float
    layer_occupancy: tuple[int, ...]
    layer_balanced: bool
    observable_period: int | None


@dataclass(frozen=True, slots=True)
class OracleResult:
    best_cycle: tuple[State, ...] | None
    objective_value: float | None
    explored_prefixes: int
    complete_cycles: int


def cycle_to_payload(cycle: Iterable[State] | None) -> list[list[int]] | None:
    """Return a stable JSON representation of a cycle state sequence."""
    if cycle is None:
        return None
    return [list(state.as_tuple()) for state in cycle]


def cycle_from_payload(payload: object) -> tuple[State, ...] | None:
    """Decode and validate the shape of a serialized state sequence.

    Graph membership and edge legality are checked separately by
    :func:`validate_cycle`, because decoding does not know the target graph.
    """
    if payload is None:
        return None
    if not isinstance(payload, (list, tuple)):
        raise ValueError("serialized cycle must be a sequence or null")
    states: list[State] = []
    for index, item in enumerate(payload):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"serialized cycle entry {index} must contain three integers")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in item):
            raise ValueError(f"serialized cycle entry {index} must contain integers")
        states.append(State(int(item[0]), int(item[1]), int(item[2])))
    return tuple(states)


def cycle_digest_sha256(cycle: Iterable[State] | None) -> str | None:
    """Hash the compact JSON cycle payload for replay and provenance checks."""
    payload = cycle_to_payload(cycle)
    if payload is None:
        return None
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def validate_cycle(graph: StateGraph, cycle: Iterable[State]) -> CycleValidation:
    """Validate a directed simple cycle, including its closing edge."""
    sequence = tuple(cycle)
    errors: list[str] = []
    if len(sequence) < 2:
        errors.append("a cycle must contain at least two vertices")
    if len(set(sequence)) != len(sequence):
        errors.append("cycle repeats a vertex")
    for state in sequence:
        if not graph.contains_vertex(state):
            errors.append(f"cycle contains absent vertex: {state}")
    if not errors:
        for source, target in zip(sequence, sequence[1:] + sequence[:1]):
            if not graph.contains_edge(source, target):
                errors.append(f"missing cycle edge: {source} -> {target}")
    weight = sum(graph.state_weight(state) for state in sequence) if not errors else 0.0
    return CycleValidation(not errors, tuple(errors), len(sequence) if not errors else 0, weight)


def _fundamental_period(sequence: tuple[int, ...]) -> int | None:
    if not sequence:
        return None
    length = len(sequence)
    for period in range(1, length + 1):
        if length % period == 0 and all(
            sequence[index] == sequence[index % period] for index in range(length)
        ):
            return period
    return length


def validate_cycle_report(graph: StateGraph, cycle: Iterable[State]) -> CycleReport:
    """Validate a cycle and expose the common E0--E6 reporting fields.

    This wrapper leaves the long-standing :func:`validate_cycle` return type
    unchanged while giving generalized experiments one reproducible source for
    coverage, phase occupancy, and the fundamental period of the observed
    output sequence ``chi(a,b,tau)=b``.
    """
    sequence = tuple(cycle)
    validation = validate_cycle(graph, sequence)
    if not validation.valid:
        return CycleReport(
            valid=False,
            errors=validation.errors,
            cardinality=0,
            coverage=None,
            weight=0.0,
            layer_occupancy=tuple(0 for _ in range(graph.m)),
            layer_balanced=False,
            observable_period=None,
        )
    counts = Counter(state.tau for state in sequence)
    occupancy = tuple(counts.get(tau, 0) for tau in range(graph.m))
    return CycleReport(
        valid=True,
        errors=(),
        cardinality=validation.cardinality,
        coverage=(validation.cardinality / len(graph.vertices())) if graph.vertices() else None,
        weight=validation.weight,
        layer_occupancy=occupancy,
        layer_balanced=len(set(occupancy)) <= 1,
        observable_period=_fundamental_period(tuple(state.b for state in sequence)),
    )


def enumerate_simple_cycles(
    graph: StateGraph,
    *,
    max_vertices: int | None = None,
    max_prefixes: int = 2_000_000,
) -> OracleResult:
    """Enumerate simple cycles deterministically for small validation graphs.

    Each cycle is canonicalized by requiring its lexicographically smallest
    vertex to be the first vertex.  The search is intentionally bounded so an
    accidental large production graph cannot silently consume unbounded time.
    """
    limit = max_vertices or len(graph.vertices())
    if limit < 2:
        return OracleResult(None, None, 0, 0)
    best_cycle: tuple[State, ...] | None = None
    best_value: float | None = None
    explored = 0
    complete = 0
    for start in graph.vertices():
        path = [start]
        visited = {start}

        def dfs(current: State) -> None:
            nonlocal best_cycle, best_value, explored, complete
            if explored >= max_prefixes:
                return
            explored += 1
            for nxt in graph.successors(current):
                if nxt == start and len(path) >= 2:
                    candidate = tuple(path)
                    # Stable cycle orientation/canonical rotation.
                    if start != min(candidate):
                        continue
                    report = validate_cycle(graph, candidate)
                    if report.valid:
                        complete += 1
                        value = report.weight
                        if best_value is None or value > best_value or (
                            value == best_value and tuple(item.as_tuple() for item in candidate)
                            < tuple(item.as_tuple() for item in best_cycle or ())
                        ):
                            best_cycle, best_value = candidate, value
                elif nxt not in visited and len(path) < limit:
                    visited.add(nxt)
                    path.append(nxt)
                    dfs(nxt)
                    path.pop()
                    visited.remove(nxt)
                if explored >= max_prefixes:
                    return

        dfs(start)
        if explored >= max_prefixes:
            break
    return OracleResult(best_cycle, best_value, explored, complete)


def maximum_cardinality_cycle(graph: StateGraph, *, max_prefixes: int = 2_000_000) -> OracleResult:
    """Independent cardinality oracle; ties are resolved deterministically."""
    result = enumerate_simple_cycles(graph, max_prefixes=max_prefixes)
    if result.best_cycle is None:
        return result
    # The enumeration above optimizes weight.  Re-run with unit weights in the
    # comparison logic by selecting the longest discovered legal cycle.
    best: tuple[State, ...] | None = None
    explored = 0
    complete = 0
    for start in graph.vertices():
        path = [start]
        visited = {start}

        def dfs(current: State) -> None:
            nonlocal best, explored, complete
            if explored >= max_prefixes:
                return
            explored += 1
            for nxt in graph.successors(current):
                if nxt == start and len(path) >= 2 and start == min(path):
                    if validate_cycle(graph, path).valid:
                        complete += 1
                        candidate = tuple(path)
                        if best is None or len(candidate) > len(best) or (
                            len(candidate) == len(best)
                            and tuple(x.as_tuple() for x in candidate) < tuple(x.as_tuple() for x in best)
                        ):
                            best = candidate
                elif nxt not in visited and len(path) < len(graph.vertices()):
                    visited.add(nxt)
                    path.append(nxt)
                    dfs(nxt)
                    path.pop()
                    visited.remove(nxt)
                if explored >= max_prefixes:
                    return

        dfs(start)
        if explored >= max_prefixes:
            break
    return OracleResult(best, float(len(best)) if best is not None else None, explored, complete)
