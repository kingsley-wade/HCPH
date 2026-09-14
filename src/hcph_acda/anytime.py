"""Passive, validated observations of the best cycle seen during a search."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

from .cycles import validate_cycle
from .graph import State, StateGraph


TRACE_SCHEMA_VERSION = "incumbent-trace-v1"
CycleObserver = Callable[[Iterable[State] | None, str], None]


def cycle_digest(cycle: Iterable[State] | None) -> str | None:
    if cycle is None:
        return None
    payload = json.dumps([state.as_tuple() for state in cycle], separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"trace {name} must be a finite number")
    return float(value)


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"trace {name} must be an integer >= {minimum}")
    return value


def validate_incumbent_trace(trace: Mapping[str, Any], *, graph: StateGraph | None = None) -> None:
 
    if not isinstance(trace, Mapping) or trace.get("schema_version") != TRACE_SCHEMA_VERSION:
        raise ValueError("unsupported incumbent trace schema")
    if trace.get("objective") != "cardinality":
        raise ValueError("trace objective must be cardinality")
    q = _integer(trace.get("q"), "q", 3)
    m = _integer(trace.get("m"), "m", 1)
    n = _integer(trace.get("num_vertices"), "num_vertices")
    duration = _number(trace.get("elapsed_s"), "elapsed_s")
    if duration < 0:
        raise ValueError("trace elapsed time must be non-negative")
    for name in ("started_at_utc", "finished_at_utc"):
        try:
            stamp = datetime.fromisoformat(str(trace.get(name)).replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"trace {name} must be an ISO timestamp") from exc
        if stamp.tzinfo is None:
            raise ValueError(f"trace {name} must include a timezone")
    fingerprint = trace.get("graph_fingerprint")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise ValueError("trace requires a graph fingerprint")
    if graph is not None and (fingerprint != graph.fingerprint() or (q, m, n) != (graph.q, graph.m, len(graph.vertices()))):
        raise ValueError("trace graph provenance does not match the input graph")
    points = trace.get("points")
    if not isinstance(points, (list, tuple)):
        raise ValueError("trace points must be a sequence")
    previous_time, previous_length = -1.0, 0
    for point in points:
        if not isinstance(point, Mapping):
            raise ValueError("trace point must be an object")
        elapsed = _number(point.get("elapsed_s"), "point elapsed_s")
        length = _integer(point.get("cycle_length"), "cycle_length", 1)
        if elapsed < 0 or elapsed < previous_time or elapsed > duration:
            raise ValueError("trace timestamps must be ordered within the observation interval")
        if length <= previous_length or length > n:
            raise ValueError("trace incumbent lengths must be strictly increasing and at most |V|")
        coverage = _number(point.get("coverage"), "coverage")
        if n == 0 or not math.isclose(coverage, length / n, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("trace coverage does not match cycle length / |V|")
        witness = point.get("cycle")
        if not isinstance(witness, (list, tuple)) or len(witness) != length:
            raise ValueError("trace cycle witness has the wrong length")
        states = []
        for item in witness:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError("trace witness states must contain three coordinates")
            a, b, tau = (_integer(value, "state coordinate") for value in item)
            if a >= q or b >= q or a == b or tau >= m:
                raise ValueError("trace witness contains an invalid history-phase state")
            states.append(State(a, b, tau))
        if len(set(states)) != length:
            raise ValueError("trace cycle witness repeats a state")
        for source, target in zip(states, states[1:] + states[:1]):
            if target.a != source.b or target.b in {source.a, source.b} or target.tau != (source.tau + 1) % m:
                raise ValueError("trace cycle witness contains an illegal transition")
        if point.get("cycle_digest_sha256") != cycle_digest(states):
            raise ValueError("trace cycle digest does not match the witness")
        if point.get("validated") is not True or not isinstance(point.get("stage"), str) or not point["stage"]:
            raise ValueError("trace point requires validation and discovery-stage provenance")
        if graph is not None and not validate_cycle(graph, states).valid:
            raise ValueError("trace cycle witness is infeasible in the input graph")
        previous_time, previous_length = elapsed, length
    best = previous_length if points else None
    if trace.get("best_observed_cycle_length") != best:
        raise ValueError("trace best-observed value disagrees with its points")
    returned = trace.get("returned_cycle_length")
    if returned is not None:
        returned = _integer(returned, "returned_cycle_length", 1)
        if best is None or returned > best:
            raise ValueError("trace does not include the returned cycle's value")
    if trace.get("returned_cycle_is_best_observed") is not (returned is not None and returned == best):
        raise ValueError("trace terminal/best-observed comparison is inconsistent")


class IncumbentRecorder:

    def __init__(self, graph: StateGraph, *, clock: Callable[[], float] | None = None):
        self.graph = graph
        self._clock = clock or time.perf_counter
        self._started = self._clock()
        self._started_utc = _utc()
        self._points: list[dict[str, Any]] = []
        self._closed = False

    def observe(self, cycle: Iterable[State] | None, stage: str) -> None:
        if self._closed:
            raise ValueError("incumbent recorder is already closed")
        if cycle is None:
            return
        selected = tuple(cycle)
        previous = self._points[-1]["cycle_length"] if self._points else 0
        if len(selected) <= previous:
            return
        report = validate_cycle(self.graph, selected)
        if not report.valid:
            raise ValueError("invalid incumbent cycle witness: " + "; ".join(report.errors))
        elapsed = self._clock() - self._started
        if not math.isfinite(elapsed) or elapsed < 0 or (self._points and elapsed < self._points[-1]["elapsed_s"]):
            raise ValueError("incumbent observation clock moved backwards")
        self._points.append({
            "elapsed_s": elapsed,
            "cycle_length": len(selected),
            "coverage": len(selected) / len(self.graph.vertices()),
            "cycle_digest_sha256": cycle_digest(selected),
            "cycle": [state.as_tuple() for state in selected],
            "stage": stage,
            "validated": True,
        })

    def finish(self, returned_cycle: Iterable[State] | None) -> dict[str, Any]:
        returned = tuple(returned_cycle) if returned_cycle is not None else None
        self.observe(returned, "returned_cycle")
        if returned is not None and not validate_cycle(self.graph, returned).valid:
            raise ValueError("invalid returned cycle in incumbent trace")
        best = self._points[-1]["cycle_length"] if self._points else None
        length = len(returned) if returned else None
        result = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "objective": "cardinality",
            "interpretation": "best_validated_observed_cycle",
            "started_at_utc": self._started_utc,
            "finished_at_utc": _utc(),
            "elapsed_s": self._clock() - self._started,
            "graph_fingerprint": self.graph.fingerprint(),
            "q": self.graph.q,
            "m": self.graph.m,
            "num_vertices": len(self.graph.vertices()),
            "points": list(self._points),
            "best_observed_cycle_length": best,
            "returned_cycle_length": length,
            "returned_cycle_digest_sha256": cycle_digest(returned),
            "returned_cycle_is_best_observed": length is not None and length == best,
        }
        validate_incumbent_trace(result, graph=self.graph)
        self._closed = True
        return result
