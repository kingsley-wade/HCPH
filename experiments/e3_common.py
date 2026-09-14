"""Shared contracts for the E3 cycle-cover and heuristic runners."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from hcph_acda.baselines import PolicyResult
from hcph_acda.anytime import CycleObserver, IncumbentRecorder, cycle_digest, validate_incumbent_trace
from hcph_acda.config import ExperimentConfig
from hcph_acda.cycles import validate_cycle
from hcph_acda.graph import State, StateGraph, build_graph
from hcph_acda.lccm import run_lccm_variant
from hcph_acda.records import (
    RunRecord,
    RunStatus,
    environment_snapshot,
    make_run_id,
    read_record,
    utc_now,
    write_record,
)


HEURISTIC_METHODS = (
    "random-admissible",
    "greedy-extension",
    "cycle-cover-largest-component",
    "LCCM-full",
)
LCCM_VARIANTS = {
    "LCCM-full": "full",
    "LCCM-no-orbit": "no-orbit",
    "LCCM-random-delete": "random-delete",
    "LCCM-no-reinsert": "no-reinsert",
    "LCCM-greedy-cover": "greedy-cover",
    "LCCM-no-merge": "no-merge",
    "LCCM-no-repair": "no-repair",
    "LCCM-single-restart": "single-restart",
}


@dataclass(frozen=True, slots=True)
class HeuristicBudget:
    max_steps: int | None = None
    max_starts: int = 32
    time_limit_s: float | None = None
    max_moves: int = 250
    max_attempts: int = 20
    max_candidates_per_round: int = 4000

    def __post_init__(self) -> None:
        if self.max_steps is not None and self.max_steps < 2:
            raise ValueError("max_steps must be at least 2 when provided")
        if self.max_starts < 1:
            raise ValueError("max_starts must be at least 1")
        if self.time_limit_s is not None and self.time_limit_s <= 0:
            raise ValueError("time_limit_s must be positive when provided")
        if self.max_moves < 0:
            raise ValueError("max_moves must be non-negative")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.max_candidates_per_round < 1:
            raise ValueError("max_candidates_per_round must be at least 1")

    def as_dict(self) -> dict[str, object]:
        return {
            "max_steps": self.max_steps,
            "max_starts": self.max_starts,
            "time_limit_s": self.time_limit_s,
            "max_moves": self.max_moves,
            "max_attempts": self.max_attempts,
            "max_candidates_per_round": self.max_candidates_per_round,
        }


def _stable_state_weight(q: int, m: int, state: State, seed: int) -> float:
    """Generate a deterministic positive weight without global RNG state."""
    token = f"{q}|{m}|{state.a}|{state.b}|{state.tau}|{seed}".encode("ascii")
    bucket = int.from_bytes(hashlib.sha256(token).digest()[:4], "big") % 100
    return 1.0 + bucket / 100.0


def build_e3_graph(
    config: ExperimentConfig,
    *,
    q: int,
    m: int,
    seed: int,
    weight_mode: str = "unit",
) -> StateGraph:
    """Build one paired E3 graph instance.

    The same graph object is passed to every method for a given ``q,m,seed``.
    ``hashed`` weights are deterministic and are recorded in the run
    parameters; they are not an assumed theorem or solver conclusion.
    """
    if weight_mode not in {"unit", "hashed"}:
        raise ValueError(f"unknown E3 weight_mode: {weight_mode}")
    if q != config.q and (
        config.availability.by_phase is not None
        or config.availability.state_blacklist
        or config.availability.transition_blacklist
    ):
        raise ValueError(
            "E3 q override cannot reuse availability/blacklists declared for a different q"
        )

    # Construct the constrained state set . 
    availability = config.availability if q == config.q else None
    base = build_graph(
        q=q,
        m=m,
        k=config.k,
        availability=availability,
        state_blacklist=availability.state_blacklist if availability is not None else (),
        transition_blacklist=(
            availability.transition_blacklist if availability is not None else ()
        ),
    )
    if weight_mode == "unit":
        return base
    weights = {
        (state.a, state.b, state.tau): _stable_state_weight(q, m, state, seed)
        for state in base.vertices()
    }
    return build_graph(
        q=q,
        m=m,
        k=config.k,
        availability=availability,
        state_blacklist=availability.state_blacklist if availability is not None else (),
        transition_blacklist=(
            availability.transition_blacklist if availability is not None else ()
        ),
        state_weights=weights,
    )


def _cycle_digest(cycle: Iterable[State] | None) -> str | None:
    return cycle_digest(cycle)


def _metric_value(value: object) -> object:
    """Convert nested dataclass-like metric values into JSON primitives."""
    if hasattr(value, "as_dict"):
        return value.as_dict()  # pragma: no cover - defensive compatibility
    return value


def _policy_status(result: PolicyResult) -> RunStatus:
    if result.status == "feasible" and result.validation.valid:
        return RunStatus.FEASIBLE
    if result.status == "timeout":
        return RunStatus.TIMEOUT
    return RunStatus.ERROR


def run_policy(
    graph: StateGraph,
    *,
    method: str,
    seed: int,
    budget: HeuristicBudget,
    record_trace: bool = False,
) -> PolicyResult:
    """Run a method, optionally observing real incumbent discoveries."""
    if not record_trace:
        return _dispatch_policy(graph, method=method, seed=seed, budget=budget)
    recorder = IncumbentRecorder(graph)
    result = _dispatch_policy(graph, method=method, seed=seed, budget=budget, observer=recorder.observe)
    trace = recorder.finish(result.selected_cycle)
    return replace(result, incumbent_trace=trace)


def _dispatch_policy(
    graph: StateGraph,
    *,
    method: str,
    seed: int,
    budget: HeuristicBudget,
    observer: CycleObserver | None = None,
) -> PolicyResult:
    """Dispatch one method using a common, explicitly bounded contract."""
    observation = {"observer": observer} if observer is not None else {}
    if method == "random-admissible":
        from hcph_acda.baselines import run_random_admissible

        return run_random_admissible(
            graph,
            seed=seed,
            max_steps=budget.max_steps,
            max_starts=budget.max_starts,
            time_limit_s=budget.time_limit_s,
            **observation,
        )
    if method == "greedy-extension":
        from hcph_acda.baselines import run_greedy_extension

        return run_greedy_extension(
            graph,
            seed=seed,
            max_steps=budget.max_steps,
            max_starts=budget.max_starts,
            time_limit_s=budget.time_limit_s,
            **observation,
        )
    if method == "cycle-cover-largest-component":
        from hcph_acda.baselines import run_largest_component

        return run_largest_component(
            graph,
            seed=seed,
            max_attempts=budget.max_attempts,
            **observation,
        )
    if method in LCCM_VARIANTS:
        result = run_lccm_variant(
            graph,
            seed=seed,
            variant=LCCM_VARIANTS[method],
            max_moves=budget.max_moves,
            max_attempts=budget.max_attempts,
            max_candidates_per_round=budget.max_candidates_per_round,
            time_limit_s=budget.time_limit_s,
            **observation,
        )
        return result
    raise ValueError(f"unknown E3 method: {method}")


def policy_record(
    config: ExperimentConfig,
    graph: StateGraph,
    *,
    q: int,
    m: int,
    seed: int,
    method: str,
    result: PolicyResult,
    budget: HeuristicBudget,
    weight_mode: str,
    store_cycle: bool,
) -> RunRecord:
    """Convert a policy result to the project raw-record schema."""
    platform_info, dependencies = environment_snapshot()
    platform_info["execution"] = "uv run"
    platform_info["python_environment"] = ".venv"
    metrics = dict(result.metrics)
    metrics["q"] = q
    metrics["m"] = m
    metrics["method_budget"] = budget.as_dict()
    metrics["cycle_digest_sha256"] = _cycle_digest(result.selected_cycle)
    metrics["cycle_length"] = len(result.selected_cycle or ())
    metrics["cycle_validation_passed"] = result.validation.valid
    if store_cycle:
        metrics["selected_cycle"] = [state.as_tuple() for state in result.selected_cycle or ()]
    status = _policy_status(result)
    error = None
    if status is RunStatus.ERROR:
        error = {"kind": "heuristic_error", "message": result.error or "invalid policy result"}
    metrics.setdefault("runtime_s", result.runtime_s)
    metrics["history"] = list(result.history)
    metrics["initial_orbit_count"] = result.initial_orbit_count
    metrics["final_orbit_count"] = result.final_orbit_count
    return RunRecord(
        run_id=make_run_id(
            config.experiment.value,
            config.fingerprint(),
            seed,
            suffix=(
                f"q{q}-m{m}-{weight_mode}-"
                f"{method.lower().replace('-', '_')}"
            ),
        ),
        experiment_id=config.experiment.value,
        mode=config.mode.value,
        method=method,
        config_fingerprint=config.fingerprint(),
        graph_fingerprint=graph.fingerprint(),
        seed=seed,
        started_at=result.incumbent_trace["started_at_utc"] if result.incumbent_trace else utc_now(),
        finished_at=result.incumbent_trace["finished_at_utc"] if result.incumbent_trace else utc_now(),
        platform=platform_info,
        dependency_versions=dependencies,
        solver_provenance={
            "backend": "heuristic",
            "execution_policy": "single_process",
            "budget": budget.as_dict(),
        },
    data_provenance={
            "graph_family": graph.family,
            "weight_mode": weight_mode,
            "source": "generated_graph",
            # All heuristic constructors choose by admissibility, degree,
            # matching feasibility, or orbit size. State weights are evaluated
            # after construction and are not used to select moves.
            "weight_aware_construction": False,
            "weights_used_for": "post_hoc_utility_evaluation_only",
        },
        parameters={
            "q": q,
            "m": m,
            "seed": seed,
            "method": method,
            "weight_mode": weight_mode,
            "budget": budget.as_dict(),
            "store_cycle": store_cycle,
            "record_incumbent_trace": result.incumbent_trace is not None,
            "initial_orbit_count": result.initial_orbit_count,
            "final_orbit_count": result.final_orbit_count,
        },
        status=status,
        metrics=metrics,
        incumbent_trace=result.incumbent_trace,
        validation={"passed": result.validation.valid, "errors": result.validation.errors},
        artifact_paths={},
        error=error,
    )


def attach_reference_metrics(
    record: RunRecord,
    *,
    reference_best: float | None,
    reference_certified: bool,
) -> RunRecord:
    """Return a copy with an explicitly named exact-reference comparison."""
    metrics = dict(record.metrics)
    cardinality = metrics.get("cardinality")
    if reference_best is None:
        metrics["gap_to_reference"] = {
            "value": None,
            "status": "not_available",
            "reason": "no exact reference was run for this instance",
        }
    elif cardinality is None:
        metrics["gap_to_reference"] = {
            "value": None,
            "status": "not_available",
            "reason": "policy did not return a legal cycle",
        }
    else:
        metrics["gap_to_reference"] = {
            "value": (reference_best - float(cardinality)) / reference_best
            if reference_best
            else None,
            "status": "available",
            "reference_kind": "certified_optimum"
            if reference_certified
            else "uncertified_incumbent",
            "reference_value": reference_best,
        }
    metrics["reference_certified"] = reference_certified
    return record.model_copy(update={"metrics": metrics})


def write_policy_record(
    config: ExperimentConfig,
    graph: StateGraph,
    *,
    q: int,
    m: int,
    seed: int,
    method: str,
    budget: HeuristicBudget,
    weight_mode: str,
    store_cycle: bool,
    output_root: str,
    record_trace: bool = False,
) -> tuple[str, RunRecord]:
    """Run one policy, or replay an existing immutable record.


    """
    run_id = make_run_id(
        config.experiment.value,
        config.fingerprint(),
        seed,
        suffix=(
            f"q{q}-m{m}-{weight_mode}-"
            f"{method.lower().replace('-', '_')}"
        ),
    )
    path = (
        Path(output_root)
        / "raw"
        / config.experiment.value
        / f"{run_id}.json"
    )
    if path.exists():
        existing = read_record(path)
        if existing.run_id != run_id:
            raise ValueError("existing E3 record has an inconsistent run ID")
        if existing.config_fingerprint != config.fingerprint():
            raise ValueError("existing E3 record has a different config fingerprint")
        if existing.graph_fingerprint != graph.fingerprint():
            raise ValueError("existing E3 record has a different graph fingerprint")
        if existing.method != method or existing.seed != seed:
            raise ValueError("existing E3 record has different method or seed")
        if existing.parameters.get("weight_mode") != weight_mode:
            raise ValueError("existing E3 record has a different weight mode")
        if existing.parameters.get("budget") != budget.as_dict():
            raise ValueError("existing E3 record has a different heuristic budget")
        if (existing.incumbent_trace is not None) != record_trace:
            raise ValueError("existing E3 record has incompatible incumbent trace availability")
        if record_trace:
            validate_incumbent_trace(existing.incumbent_trace, graph=graph)
        return str(path), existing
    result = run_policy(graph, method=method, seed=seed, budget=budget, record_trace=record_trace)
    record = policy_record(
        config,
        graph,
        q=q,
        m=m,
        seed=seed,
        method=method,
        result=result,
        budget=budget,
        weight_mode=weight_mode,
        store_cycle=store_cycle,
    )
    path = write_record(record, output_root)
    return str(path), record
