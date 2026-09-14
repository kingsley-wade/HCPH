"""Seeded heuristic baselines with a shared result contract."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Iterable

from .anytime import CycleObserver
from .cycle_cover import CycleCover, build_cycle_cover
from .cycles import CycleValidation, validate_cycle
from .graph import State, StateGraph
from .metrics import cycle_metrics


@dataclass(frozen=True, slots=True)
class PolicyResult:
    method: str
    seed: int
    selected_cycle: tuple[State, ...] | None
    initial_orbit_count: int | None
    final_orbit_count: int | None
    runtime_s: float
    metrics: dict[str, object]
    validation: CycleValidation
    history: tuple[dict[str, object], ...] = ()
    # ``feasible`` means a legal cycle was found.  ``timeout`` means that the
    # bounded heuristic exhausted its declared search budget; it is never an
    # infeasibility claim.
    status: str = "timeout"
    error: str | None = None
    incumbent_trace: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class _SearchOutcome:
    cycle: tuple[State, ...] | None
    starts_used: int
    steps_taken: int
    stop_reason: str
    timed_out: bool = False


def _result(
    *,
    graph: StateGraph,
    method: str,
    seed: int,
    cycle: Iterable[State] | None,
    started: float,
    cover: CycleCover | None = None,
    history: Iterable[dict[str, object]] = (),
    extra_metrics: dict[str, object] | None = None,
    error: str | None = None,
) -> PolicyResult:
    selected = tuple(cycle) if cycle is not None else None
    validation = validate_cycle(graph, selected) if selected else CycleValidation(False, ("no cycle",))
    metrics = cycle_metrics(graph, selected, cover=cover)
    if extra_metrics:
        metrics.update(extra_metrics)
    status = "error" if error else ("feasible" if validation.valid else "timeout")
    return PolicyResult(
        method=method,
        seed=seed,
        selected_cycle=selected,
        initial_orbit_count=cover.orbit_count if cover is not None else None,
        final_orbit_count=cover.orbit_count if cover is not None else None,
        runtime_s=time.perf_counter() - started,
        metrics=metrics,
        validation=validation,
        history=tuple(history),
        status=status,
        error=error,
    )


def _random_greedy_cycle(
    graph: StateGraph,
    rng: random.Random,
    *,
    max_steps: int,
    max_starts: int,
    greedy: bool,
    observer: CycleObserver | None = None,
) -> _SearchOutcome:
    if not graph.vertices():
        return _SearchOutcome(None, 0, 0, "empty_graph")
    starts = list(graph.vertices())
    rng.shuffle(starts)
    best: tuple[State, ...] | None = None
    starts_used = 0
    steps_taken = 0
    for start in starts[: min(len(starts), max_starts)]:
        starts_used += 1
        path = [start]
        visited = {start}
        while len(path) < max_steps:
            steps_taken += 1
            current = path[-1]
            candidates = [nxt for nxt in graph.successors(current) if nxt not in visited]
            if not candidates:
                break
            if greedy:
                rng.shuffle(candidates)
                candidates.sort(key=lambda nxt: sum(child not in visited for child in graph.successors(nxt)), reverse=True)
            else:
                rng.shuffle(candidates)
            chosen = candidates[0]
            path.append(chosen)
            visited.add(chosen)
            if len(path) >= 2 and graph.contains_edge(path[-1], start):
                candidate = tuple(path)
                if best is None or len(candidate) > len(best):
                    best = candidate
                    if observer is not None:
                        observer(best, "path_closure")
            # Keep exploring after a possible closure; a longer return may exist.
        if best is not None and len(best) == max_steps:
            break
    reason = "found_max_steps" if best is not None and len(best) == max_steps else "exhausted_starts"
    return _SearchOutcome(best, starts_used, steps_taken, reason)


def _validate_search_budget(
    graph: StateGraph,
    *,
    max_steps: int | None,
    max_starts: int | None,
    time_limit_s: float | None,
) -> tuple[int, int, float | None]:
    effective_steps = len(graph.vertices()) if max_steps is None else int(max_steps)
    effective_starts = min(len(graph.vertices()), 32 if max_starts is None else int(max_starts))
    if effective_steps < 2:
        raise ValueError("max_steps must be at least 2")
    if effective_starts < 1:
        raise ValueError("max_starts must be at least 1")
    if time_limit_s is not None and float(time_limit_s) <= 0:
        raise ValueError("time_limit_s must be positive")
    return min(effective_steps, len(graph.vertices())), effective_starts, time_limit_s


def _run_search(
    graph: StateGraph,
    *,
    seed: int,
    max_steps: int | None,
    max_starts: int | None,
    time_limit_s: float | None,
    greedy: bool,
    observer: CycleObserver | None = None,
) -> tuple[_SearchOutcome, dict[str, object]]:
    effective_steps, effective_starts, time_limit_s = _validate_search_budget(
        graph,
        max_steps=max_steps,
        max_starts=max_starts,
        time_limit_s=time_limit_s,
    )

    started = time.perf_counter()
    deadline = started + float(time_limit_s) if time_limit_s is not None else None
    rng = random.Random(seed)
    if deadline is None:
        outcome = _random_greedy_cycle(
            graph,
            rng,
            max_steps=effective_steps,
            max_starts=effective_starts,
            greedy=greedy,
            observer=observer,
        )
    else:
        starts = list(graph.vertices())
        rng.shuffle(starts)
        best: tuple[State, ...] | None = None
        starts_used = 0
        steps_taken = 0
        stop_reason = "exhausted_starts"
        timed_out = False
        for start in starts[:effective_starts]:
            if time.perf_counter() >= deadline:
                stop_reason, timed_out = "time_limit", True
                break
            starts_used += 1
            path = [start]
            visited = {start}
            while len(path) < effective_steps:
                if time.perf_counter() >= deadline:
                    stop_reason, timed_out = "time_limit", True
                    break
                steps_taken += 1
                current = path[-1]
                candidates = [nxt for nxt in graph.successors(current) if nxt not in visited]
                if not candidates:
                    break
                if greedy:
                    rng.shuffle(candidates)
                    candidates.sort(
                        key=lambda nxt: sum(
                            child not in visited for child in graph.successors(nxt)
                        ),
                        reverse=True,
                    )
                else:
                    rng.shuffle(candidates)
                chosen = candidates[0]
                path.append(chosen)
                visited.add(chosen)
                if len(path) >= 2 and graph.contains_edge(path[-1], start):
                    candidate = tuple(path)
                    if best is None or len(candidate) > len(best):
                        best = candidate
                        if observer is not None:
                            observer(best, "path_closure")
            if timed_out:
                break
            if best is not None and len(best) == effective_steps:
                stop_reason = "found_max_steps"
                break
        outcome = _SearchOutcome(best, starts_used, steps_taken, stop_reason, timed_out)
    budget = {
        "max_steps": effective_steps,
        "max_starts": effective_starts,
        "time_limit_s": time_limit_s,
        "starts_used": outcome.starts_used,
        "steps_taken": outcome.steps_taken,
        "stop_reason": outcome.stop_reason,
        "timed_out": outcome.timed_out,
    }
    return outcome, budget


def run_random_admissible(
    graph: StateGraph,
    *,
    seed: int = 0,
    max_steps: int | None = None,
    max_starts: int | None = 32,
    time_limit_s: float | None = None,
    observer: CycleObserver | None = None,
) -> PolicyResult:
    started = time.perf_counter()
    outcome, budget = _run_search(
        graph,
        seed=seed,
        max_steps=max_steps,
        max_starts=max_starts,
        time_limit_s=time_limit_s,
        greedy=False,
        observer=observer,
    )
    return _result(
        graph=graph,
        method="random-admissible",
        seed=seed,
        cycle=outcome.cycle,
        started=started,
        extra_metrics={"search_budget": budget},
    )


def run_greedy_extension(
    graph: StateGraph,
    *,
    seed: int = 0,
    max_steps: int | None = None,
    max_starts: int | None = 32,
    time_limit_s: float | None = None,
    observer: CycleObserver | None = None,
) -> PolicyResult:
    started = time.perf_counter()
    outcome, budget = _run_search(
        graph,
        seed=seed,
        max_steps=max_steps,
        max_starts=max_starts,
        time_limit_s=time_limit_s,
        greedy=True,
        observer=observer,
    )
    return _result(
        graph=graph,
        method="greedy-extension",
        seed=seed,
        cycle=outcome.cycle,
        started=started,
        extra_metrics={"search_budget": budget},
    )


def run_largest_component(
    graph: StateGraph,
    *,
    seed: int = 0,
    occupancy: int | None = None,
    max_attempts: int = 100,
    observer: CycleObserver | None = None,
) -> PolicyResult:
    started = time.perf_counter()
    try:
        cover = build_cycle_cover(graph, occupancy=occupancy, seed=seed, max_attempts=max_attempts)
        cycle = cover.largest_component()
        if observer is not None:
            observer(cycle, "initial_cover")
        return _result(
            graph=graph,
            method="cycle-cover-largest-component",
            seed=seed,
            cycle=cycle,
            started=started,
            cover=cover,
        )
    except Exception as exc:
        return _result(
            graph=graph,
            method="cycle-cover-largest-component",
            seed=seed,
            cycle=None,
            started=started,
            error=f"{type(exc).__name__}: {exc}",
        )


def policy_to_dict(result: PolicyResult) -> dict[str, object]:
    """Serialize a policy result without embedding a backend-specific object."""
    return {
        "method": result.method,
        "seed": result.seed,
        "selected_cycle": [state.as_tuple() for state in result.selected_cycle] if result.selected_cycle else None,
        "initial_orbit_count": result.initial_orbit_count,
        "final_orbit_count": result.final_orbit_count,
        "runtime_s": result.runtime_s,
        "metrics": result.metrics,
        "validation": {"passed": result.validation.valid, "errors": list(result.validation.errors)},
        "history": list(result.history),
        "status": result.status,
        "error": result.error,
        "incumbent_trace": result.incumbent_trace,
    }
