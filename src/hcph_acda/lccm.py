"""Layer-aware cycle-cover merge heuristic (LCCM)."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Iterable

from .anytime import CycleObserver
from .baselines import PolicyResult
from .cycle_cover import CoverError, CycleCover, build_cycle_cover, merge_cover_orbits
from .cycles import CycleValidation, validate_cycle
from .graph import State, StateGraph
from .metrics import cycle_metrics


@dataclass(frozen=True, slots=True)
class LCCMOptions:
    occupancy: int | None = None
    max_moves: int = 250
    max_attempts: int = 20
    orbit_guided: bool = True
    allow_merge: bool = True
    allow_repair: bool = True
    deletion_strategy: str = "guided"
    allow_reinsert: bool = True
    max_candidates_per_round: int = 4000
    time_limit_s: float | None = None
    initialization: str = "seeded"

    def __post_init__(self) -> None:
        if self.initialization not in {"seeded", "greedy"}:
            raise ValueError("initialization must be seeded or greedy")
        if self.max_moves < 0:
            raise ValueError("max_moves must be non-negative")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.max_candidates_per_round < 1:
            raise ValueError("max_candidates_per_round must be at least 1")
        if self.time_limit_s is not None and self.time_limit_s <= 0:
            raise ValueError("time_limit_s must be positive")


def _select_deletion_orbit(
    cover: CycleCover,
    *,
    seed: int,
    strategy: str,
) -> tuple[State, ...] | None:
    """Choose one complete first-return orbit for balanced deletion.

    Removing a complete orbit removes the same number of states from every
    phase.  The guided policy removes the smallest orbit; the random policy
    samples uniformly from the available orbits.  Both choices are explicit
    so an ablation cannot be represented by a changed method label alone.
    """
    if strategy not in {"guided", "random"}:
        raise ValueError(f"unknown deletion strategy: {strategy}")
    if not cover.orbits:
        return None
    if strategy == "guided":
        return min(
            cover.orbits,
            key=lambda orbit: (len(orbit), tuple(state.as_tuple() for state in orbit)),
        )
    return random.Random(seed).choice(list(cover.orbits))


def _delete_and_rematch(
    cover: CycleCover,
    orbit: tuple[State, ...],
    *,
    seed: int,
    max_attempts: int,
) -> CycleCover:
    """Delete one orbit and rebuild all phase matchings on the remainder."""
    try:
        orbit_index = cover.orbits.index(orbit)
    except ValueError as exc:
        raise CoverError("deletion orbit is not part of the current cover") from exc
    removed_states = set(cover.components[orbit_index])
    target_occupancy = cover.occupancy - len(orbit)
    if target_occupancy < 1:
        raise CoverError("deletion would leave an empty phase layer")
    selected_layers = tuple(
        tuple(state for state in cover.selected_layers[tau] if state not in removed_states)
        for tau in range(cover.graph.m)
    )
    if any(len(layer) != target_occupancy for layer in selected_layers):
        raise CoverError("orbit deletion is not phase balanced")
    # Passing fixed layers forces a genuine rematching step while preserving
    # the exact state set left after deletion.
    return build_cycle_cover(
        cover.graph,
        occupancy=target_occupancy,
        seed=seed,
        max_attempts=max(1, max_attempts),
        selected_layers=selected_layers,
    )


def _policy_from_cover(
    graph: StateGraph,
    cover: CycleCover,
    *,
    method: str,
    seed: int,
    started: float,
    history: Iterable[dict[str, object]],
) -> PolicyResult:
    cycle = cover.largest_component()
    validation = validate_cycle(graph, cycle) if cycle else CycleValidation(False, ("no component",))
    return PolicyResult(
        method=method,
        seed=seed,
        selected_cycle=cycle,
        initial_orbit_count=None,
        final_orbit_count=cover.orbit_count,
        runtime_s=time.perf_counter() - started,
        metrics=cycle_metrics(graph, cycle, cover=cover),
        validation=validation,
        history=tuple(history),
        status="feasible" if validation.valid else "error",
    )


def run_lccm(
    graph: StateGraph,
    *,
    seed: int = 0,
    options: LCCMOptions | None = None,
    method: str = "LCCM-full",
    observer: CycleObserver | None = None,
) -> PolicyResult:
    """Run the seeded LCCM pipeline and preserve every accepted move."""
    started = time.perf_counter()
    opts = options or LCCMOptions()
    if opts.deletion_strategy not in {"guided", "random", "disabled"}:
        raise ValueError(f"unknown deletion strategy: {opts.deletion_strategy}")
    history: list[dict[str, object]] = []
    rng = random.Random(seed)
    deadline = (
        time.perf_counter() + float(opts.time_limit_s)
        if opts.time_limit_s is not None
        else None
    )
    try:
        cover = build_cycle_cover(
            graph,
            occupancy=opts.occupancy,
            seed=seed,
            max_attempts=opts.max_attempts,
            initialization=opts.initialization,
        )
    except Exception as exc:
        validation = CycleValidation(False, (f"cover construction failed: {exc}",))
        return PolicyResult(
            method=method,
            seed=seed,
            selected_cycle=None,
            initial_orbit_count=None,
            final_orbit_count=None,
            runtime_s=time.perf_counter() - started,
            metrics=cycle_metrics(graph, None),
            validation=validation,
            history=tuple(history),
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )

    initial_orbits = cover.orbit_count
    if observer is not None:
        observer(cover.largest_component(), "initial_cover")
    history.append(
        {
            "kind": "initial_cover",
            "occupancy": cover.occupancy,
            "orbit_count": initial_orbits,
            "objective": "orbit_count" if opts.orbit_guided else "largest_component",
        }
    )
    if opts.allow_merge:
        merged, merge_history = merge_cover_orbits(
            cover,
            seed=seed,
            max_moves=opts.max_moves,
            orbit_guided=opts.orbit_guided,
            max_candidates_per_round=opts.max_candidates_per_round,
            deadline=deadline,
            observer=observer,
        )
        history.extend(merge_history)
        cover = merged

    def time_limit_reached() -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    def record_time_limit_stop(phase: str) -> None:
        history.append(
            {
                "kind": "phase_budget_guard",
                "phase": phase,
                "accepted": False,
                "stop_reason": "time_limit",
            }
        )

    # A failed merge can be addressed by deleting one complete orbit and
    # rematching the remaining phase layers.  The no-orbit ablation disables
    # this orbit-dependent repair entirely.
    needs_repair = (
        cover.orbit_count > 1
        if opts.orbit_guided
        else len(cover.largest_component() or ()) < cover.occupancy * cover.graph.m
    )
    if time_limit_reached():
        record_time_limit_stop("phase_balanced_delete_rematch")
    elif (
        opts.allow_repair
        and opts.deletion_strategy != "disabled"
        and needs_repair
        and cover.occupancy > 1
    ):
        deletion_seed = rng.randrange(2**31)
        selected_orbit = _select_deletion_orbit(
            cover,
            seed=deletion_seed,
            strategy=opts.deletion_strategy,
        )
        try:
            if selected_orbit is None:
                raise CoverError("no orbit available for deletion")
            reduced = _delete_and_rematch(
                cover,
                selected_orbit,
                seed=rng.randrange(2**31),
                max_attempts=opts.max_attempts,
            )
            if observer is not None:
                observer(reduced.largest_component(), "repair_cover")
            if time_limit_reached():
                record_time_limit_stop("phase_balanced_delete_rematch")
                raise CoverError("time limit reached before rematch merge")
            if opts.allow_merge:
                reduced, reduced_history = merge_cover_orbits(
                    reduced,
                    seed=rng.randrange(2**31),
                    max_moves=max(1, opts.max_moves // 2),
                    orbit_guided=opts.orbit_guided,
                    max_candidates_per_round=opts.max_candidates_per_round,
                    deadline=deadline,
                    observer=observer,
                )
            else:
                reduced_history = ()
            candidate_size = len(reduced.largest_component() or ())
            current_size = len(cover.largest_component() or ())
            if candidate_size >= current_size or reduced.orbit_count < cover.orbit_count:
                history.append(
                    {
                        "kind": "phase_balanced_delete_rematch",
                        "before_occupancy": cover.occupancy,
                        "after_occupancy": reduced.occupancy,
                        "before_orbits": cover.orbit_count,
                        "after_orbits": reduced.orbit_count,
                        "removed_orbit_size": len(selected_orbit),
                        "selection_basis": (
                            "smallest_orbit" if opts.deletion_strategy == "guided" else "uniform_random_orbit"
                        ),
                        "objective": "orbit_count" if opts.orbit_guided else "largest_component",
                        "accepted": True,
                    }
                )
                history.extend(reduced_history)
                cover = reduced
            else:
                history.append(
                    {
                        "kind": "phase_balanced_delete_rematch",
                        "before_occupancy": cover.occupancy,
                        "after_occupancy": reduced.occupancy,
                        "removed_orbit_size": len(selected_orbit),
                        "selection_basis": (
                            "smallest_orbit" if opts.deletion_strategy == "guided" else "uniform_random_orbit"
                        ),
                        "objective": "orbit_count" if opts.orbit_guided else "largest_component",
                        "accepted": False,
                    }
                )
        except (CoverError, ValueError) as exc:
            history.append(
                {
                    "kind": "phase_balanced_delete_rematch",
                    "selection_basis": opts.deletion_strategy,
                    "objective": "orbit_count" if opts.orbit_guided else "largest_component",
                    "accepted": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    if time_limit_reached():
        record_time_limit_stop("phase_balanced_reinsert_local_improvement")
    elif opts.allow_reinsert and cover.occupancy < min(len(graph.layer(tau)) for tau in range(graph.m)):
        try:
            if time_limit_reached():
                record_time_limit_stop("phase_balanced_reinsert_local_improvement")
                raise CoverError("time limit reached before reinsertion")
            reinsertion = build_cycle_cover(
                graph,
                occupancy=cover.occupancy + 1,
                seed=rng.randrange(2**31),
                max_attempts=opts.max_attempts,
            )
            if observer is not None:
                observer(reinsertion.largest_component(), "reinsertion_cover")
            if opts.allow_merge:
                reinsertion, reinsertion_history = merge_cover_orbits(
                    reinsertion,
                    seed=rng.randrange(2**31),
                    max_moves=max(1, opts.max_moves // 2),
                    orbit_guided=opts.orbit_guided,
                    max_candidates_per_round=opts.max_candidates_per_round,
                    deadline=deadline,
                    observer=observer,
                )
            else:
                reinsertion_history = ()
            if time_limit_reached():
                record_time_limit_stop("phase_balanced_reinsert_local_improvement")
                raise CoverError("time limit reached before reinsertion acceptance")
            current_size = len(cover.largest_component() or ())
            candidate_size = len(reinsertion.largest_component() or ())
            improves = candidate_size > current_size
            if opts.orbit_guided:
                improves = improves or (
                    candidate_size == current_size
                    and reinsertion.orbit_count <= cover.orbit_count
                )
            if improves:
                history.append(
                    {
                        "kind": "phase_balanced_reinsert_local_improvement",
                        "objective": "orbit_count" if opts.orbit_guided else "largest_component",
                        "before_occupancy": cover.occupancy,
                        "after_occupancy": reinsertion.occupancy,
                        "accepted": True,
                    }
                )
                history.extend(reinsertion_history)
                cover = reinsertion
            else:
                history.append(
                    {
                        "kind": "phase_balanced_reinsert_local_improvement",
                        "objective": "orbit_count" if opts.orbit_guided else "largest_component",
                        "before_occupancy": cover.occupancy,
                        "after_occupancy": reinsertion.occupancy,
                        "accepted": False,
                    }
                )
        except (CoverError, ValueError) as exc:
            history.append(
                {
                    "kind": "phase_balanced_reinsert_local_improvement",
                    "objective": "orbit_count" if opts.orbit_guided else "largest_component",
                    "accepted": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
    result = _policy_from_cover(
        graph,
        cover,
        method=method,
        seed=seed,
        started=started,
        history=history,
    )
    return PolicyResult(
        method=result.method,
        seed=result.seed,
        selected_cycle=result.selected_cycle,
        initial_orbit_count=initial_orbits,
        final_orbit_count=result.final_orbit_count,
        runtime_s=result.runtime_s,
        metrics={
            **result.metrics,
            "initialization": opts.initialization,
            "lccm_features": {
                "merge": opts.allow_merge,
                "repair": opts.allow_repair,
                "reinsertion": opts.allow_reinsert,
                "cover_attempts": opts.max_attempts,
            },
            "lccm_budget": {
                "max_moves": opts.max_moves,
                "max_attempts": opts.max_attempts,
                "max_candidates_per_round": opts.max_candidates_per_round,
                "time_limit_s": opts.time_limit_s,
                "timed_out": deadline is not None and time.perf_counter() >= deadline,
            },
        },
        validation=result.validation,
        history=result.history,
        status=result.status,
        error=result.error,
    )


def run_lccm_variant(
    graph: StateGraph,
    *,
    seed: int = 0,
    variant: str = "full",
    occupancy: int | None = None,
    max_moves: int = 250,
    max_attempts: int = 20,
    max_candidates_per_round: int = 4000,
    time_limit_s: float | None = None,
    observer: CycleObserver | None = None,
) -> PolicyResult:
    """Run one of the preregistered E3B variants."""
    if variant not in {
        "full",
        "no-orbit",
        "random-delete",
        "no-reinsert",
        "greedy-cover",
        "no-merge",
        "no-repair",
        "single-restart",
    }:
        raise ValueError(f"unknown LCCM variant: {variant}")
    options = LCCMOptions(
        occupancy=occupancy,
        max_moves=max_moves,
        max_attempts=1 if variant == "single-restart" else max_attempts,
        max_candidates_per_round=max_candidates_per_round,
        time_limit_s=time_limit_s,
        orbit_guided=variant not in {"no-orbit"},
        allow_merge=variant != "no-merge",
        allow_repair=variant != "no-repair",
        deletion_strategy="random" if variant == "random-delete" else "guided",
        allow_reinsert=variant != "no-reinsert",
        initialization="greedy" if variant == "greedy-cover" else "seeded",
    )
    if variant == "no-orbit":
        options = LCCMOptions(
            occupancy=occupancy,
            max_moves=max_moves,
            max_attempts=max_attempts,
            max_candidates_per_round=max_candidates_per_round,
            time_limit_s=time_limit_s,
            orbit_guided=False,
            allow_merge=True,
            allow_repair=False,
            deletion_strategy="disabled",
            allow_reinsert=True,
        )
    name = {
        "full": "LCCM-full",
        "no-orbit": "LCCM-no-orbit",
        "random-delete": "LCCM-random-delete",
        "no-reinsert": "LCCM-no-reinsert",
        "greedy-cover": "LCCM-greedy-cover",
        "no-merge": "LCCM-no-merge",
        "no-repair": "LCCM-no-repair",
        "single-restart": "LCCM-single-restart",
    }.get(variant, variant)
    return run_lccm(graph, seed=seed, options=options, method=name, observer=observer)
