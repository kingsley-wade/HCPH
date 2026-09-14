"""EXP-5: "mean_continues_above_deterministic_plateau."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from hcph_acda.config import ConfigError, ExecutionMode, ObjectiveSpec, SolverSettings
from hcph_acda.cycles import validate_cycle
from hcph_acda.exact_milp import SolveResult, SolveStatus, solve_longest_cycle
from hcph_acda.graph import State, StateGraph, build_graph
from hcph_acda.solver_evidence import validate_solver_claim
from hcph_acda.records import (
    RunManifest,
    RunRecord,
    RunStatus,
    environment_snapshot,
    make_run_id,
    read_record,
    utc_now,
    write_manifest,
    write_record,
)

from .plotting import DOUBLE_COLUMN, PALETTE, configure, plt, save


EXPERIMENT_ID = "e5_deterministic_vs_random"
ALGORITHM_VERSION = "e5-plateau-v1"
SUPPORTED_M_VALUES = (4, 8, 16)
TARGET_NUMERATOR = 11
TARGET_DENOMINATOR = 12
DEFAULT_SEED_COUNT = 30
DEFAULT_STEPS_PER_VERTEX = 20
DEFAULT_OUTPUT_ROOT = Path("results/e5_status_corrected_20260907")


def random_walk_coverage(graph: StateGraph, *, steps: int, seed: int) -> list[float]:
    """Uniformly pick an outgoing transition at each controller update."""
    if steps < 1:
        raise ValueError("steps must be positive")
    vertices = graph.vertices()
    if not vertices:
        raise ValueError("random walk requires a non-empty graph")
    rng = random.Random(seed)
    total = len(vertices)
    state = rng.choice(vertices)
    visited = {state}
    curve: list[float] = []
    for _ in range(steps):
        curve.append(len(visited) / total)
        successors = graph.successors(state)
        if not successors:
            curve.extend([len(visited) / total] * (steps - len(curve)))
            break
        state = rng.choice(successors)
        visited.add(state)
    return curve


def deterministic_coverage(
    cycle: Sequence[State], graph: StateGraph, *, steps: int
) -> list[float]:
    """Replay a closed trajectory; coverage saturates at ``|cycle|/|V|``."""
    if steps < 1:
        raise ValueError("steps must be positive")
    if not cycle:
        raise ValueError("deterministic coverage requires a non-empty cycle")
    total = len(graph.vertices())
    if total < 1:
        raise ValueError("deterministic coverage requires a non-empty graph")
    visited: set[State] = set()
    curve: list[float] = []
    for index in range(steps):
        visited.add(cycle[index % len(cycle)])
        curve.append(len(visited) / total)
    return curve


def first_reach_step(
    curve: Sequence[float],
    *,
    numerator: int = TARGET_NUMERATOR,
    denominator: int = TARGET_DENOMINATOR,
) -> int | None:
    """Return the one-based first sample at or above a rational threshold."""
    if denominator <= 0 or numerator < 0:
        raise ValueError("threshold must be a non-negative rational value")
    threshold = numerator / denominator
    return next(
        (index for index, value in enumerate(curve, start=1) if value >= threshold),
        None,
    )


def mean_coverage_curve(curves: Sequence[Sequence[float]]) -> list[float]:
    """Compute a pointwise mean after checking the trajectory matrix shape."""
    if not curves:
        raise ValueError("at least one coverage curve is required")
    length = len(curves[0])
    if length < 1 or any(len(curve) != length for curve in curves):
        raise ValueError("coverage curves must have the same positive length")
    return [statistics.fmean(values) for values in zip(*curves)]


def _is_nondecreasing(curve: Sequence[float]) -> bool:
    return all(right >= left for left, right in zip(curve, curve[1:]))


def summarize_random_coverage(
    curves: Mapping[int, Sequence[float]],
    *,
    total_vertices: int,
    deterministic_cycle_length: int,
) -> dict[str, Any]:
    """Summarize reproducible curves."""
    ordered = [(seed, list(curves[seed])) for seed in sorted(curves)]
    if not ordered:
        raise ValueError("at least one seeded trajectory is required")
    mean_curve = mean_coverage_curve([curve for _, curve in ordered])
    first_by_seed = {str(seed): first_reach_step(curve) for seed, curve in ordered}
    reached = [step for step in first_by_seed.values() if step is not None]
    plateau_index = min(max(deterministic_cycle_length - 1, 0), len(mean_curve) - 1)
    return {
        "mean_coverage_curve": mean_curve,
        "mean_curve_first_reach_step": first_reach_step(mean_curve),
        "mean_curve_first_reach_t_over_v": (
            first_reach_step(mean_curve) / total_vertices
            if first_reach_step(mean_curve) is not None
            else None
        ),
        "first_reach_step_by_seed": first_by_seed,
        "reached_seed_count": len(reached),
        "unreached_seed_count": len(ordered) - len(reached),
        "mean_first_reach_step": statistics.fmean(reached) if reached else None,
        "median_first_reach_step": statistics.median(reached) if reached else None,
        "min_first_reach_step": min(reached) if reached else None,
        "max_first_reach_step": max(reached) if reached else None,
        "final_mean_coverage": mean_curve[-1],
        "final_mean_above_11_over_12": mean_curve[-1] > TARGET_NUMERATOR / TARGET_DENOMINATOR,
        "all_curves_nondecreasing": all(_is_nondecreasing(curve) for _, curve in ordered),
        "mean_curve_nondecreasing": _is_nondecreasing(mean_curve),
        "mean_strict_increase_count": sum(
            right > left for left, right in zip(mean_curve, mean_curve[1:])
        ),
        "mean_continues_above_deterministic_plateau": mean_curve[-1]
        > mean_curve[plateau_index],
    }


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def _fingerprint(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json_once(path: Path, payload: Mapping[str, Any]) -> Path:
    """Create source data once and reject every overwrite attempt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable E5 source data: {path}")
    temporary_path: Path | None = None
    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(_canonical_json(payload))
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite immutable E5 source data: {path}")
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
    return path


def _solver_provenance(result: SolveResult, settings: SolverSettings) -> dict[str, Any]:
    model_stats = {
        name: getattr(result.model_stats, name) for name in result.model_stats.__slots__
    }
    return {
        "backend": result.backend,
        "backend_version": result.backend_version,
        "execution_policy": "serial",
        "threads": settings.threads,
        "concurrent_mip": 1 if settings.backend == "gurobi" else "not_applicable",
        "time_limit_s": settings.time_limit_s,
        "mip_gap": settings.mip_gap,
        "presolve": settings.presolve,
        "random_seed": settings.random_seed,
        "formulation": "generic",
        "root_strategy": result.root_strategy,
        "root_lp_bound": result.root_lp_bound,
        "model_stats": model_stats,
        "root_results": list(result.root_results),
    }


def _config_payload(
    *, seed_count: int, steps_per_vertex: int, solver: SolverSettings
) -> dict[str, Any]:
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "mode": ExecutionMode.PRODUCTION.value,
        "q": 4,
        "k": 2,
        "m": list(SUPPORTED_M_VALUES),
        "seeds": list(range(seed_count)),
        "steps_per_vertex": steps_per_vertex,
        "threshold": {"numerator": TARGET_NUMERATOR, "denominator": TARGET_DENOMINATOR},
        "solver": solver.model_dump(mode="json"),
    }


def _run_id(config_fingerprint: str, m: int) -> str:
    return make_run_id(EXPERIMENT_ID, config_fingerprint, None, suffix=f"m{m}")


def _cycle_digest(cycle: Sequence[State]) -> str:
    return _fingerprint({"cycle": [state.as_tuple() for state in cycle]})


def _build_source_payload(
    *,
    graph: StateGraph,
    m: int,
    seed_count: int,
    steps_per_vertex: int,
    config_fingerprint: str,
    run_id: str,
    solver: SolverSettings,
    result: SolveResult,
    started_at: str,
    finished_at: str,
    platform: Mapping[str, str],
    dependency_versions: Mapping[str, str],
) -> dict[str, Any]:
    cycle = result.selected_cycle
    if cycle is None:
        raise ValueError("cannot build E5 curves without a selected cycle")
    independent_validation = validate_cycle(graph, cycle)
    if not independent_validation.valid:
        raise ValueError(
            "selected cycle failed independent validation: "
            + "; ".join(independent_validation.errors[:4])
        )
    validate_solver_claim(
        status=result.status.value,
        certified=result.certified,
        provenance=_solver_provenance(result, solver),
        incumbent=result.objective_value,
        best_bound=result.best_bound,
        gap=result.optimality_gap,
    )
    total = len(graph.vertices())
    steps = steps_per_vertex * total
    deterministic = deterministic_coverage(cycle, graph, steps=steps)
    random_curves = {
        seed: random_walk_coverage(graph, steps=steps, seed=seed)
        for seed in range(seed_count)
    }
    random_summary = summarize_random_coverage(
        random_curves,
        total_vertices=total,
        deterministic_cycle_length=len(cycle),
    )
    plateau_matches = TARGET_DENOMINATOR * len(cycle) == TARGET_NUMERATOR * total
    plateau_is_horizontal = all(
        value == deterministic[len(cycle) - 1] for value in deterministic[len(cycle) - 1 :]
    )
    parameters = {
        "q": 4,
        "k": 2,
        "m": m,
        "seeds": list(range(seed_count)),
        "seed_count": seed_count,
        "steps": steps,
        "steps_per_vertex": steps_per_vertex,
        "x_axis": "one_based_step_over_num_vertices",
        "threshold": {"numerator": TARGET_NUMERATOR, "denominator": TARGET_DENOMINATOR},
    }
    return {
        "schema_version": "1.0",
        "experiment_id": EXPERIMENT_ID,
        "algorithm_version": ALGORITHM_VERSION,
        "run_id": run_id,
        "config_fingerprint": config_fingerprint,
        "method": "exact-cycle-plus-uniform-random-walk",
        "execution": {
            "started_at": started_at,
            "finished_at": finished_at,
            "platform": dict(platform),
            "dependency_versions": dict(dependency_versions),
        },
        "graph": {
            "family": graph.family,
            "fingerprint": graph.fingerprint(),
            "q": graph.q,
            "k": 2,
            "m": graph.m,
            "num_vertices": total,
            "num_edges": len(graph.edges()),
        },
        "parameters": parameters,
        "solver": {
            "status": result.status.value,
            "objective_value": result.objective_value,
            "best_bound": result.best_bound,
            "optimality_gap": result.optimality_gap,
            "certified": result.certified,
            "runtime_s": result.runtime_s,
            "node_count": result.node_count,
            "time_to_first_feasible_s": result.time_to_first_feasible_s,
            "time_to_best_s": result.time_to_best_s,
            "message": result.message,
            "validation_passed": result.validation.valid,
            "validation_errors": list(result.validation.errors),
            "provenance": _solver_provenance(result, solver),
        },
        "data_provenance": {
            "source": "analytical_hcph_graph_simulation",
            "graph_family": graph.family,
            "random_walk_policy": "uniform_successor_selection",
            "prng": "python.random.Random",
            "seed_schedule": "consecutive_zero_based",
            "measured_or_trace_driven": False,
        },
        "deterministic": {
            "cycle": [list(state.as_tuple()) for state in cycle],
            "cycle_digest_sha256": _cycle_digest(cycle),
            "cycle_length": len(cycle),
            "coverage_curve": deterministic,
            "plateau_coverage": len(cycle) / total,
            "plateau_fraction": {"numerator": len(cycle), "denominator": total},
            "target_fraction": {
                "numerator": TARGET_NUMERATOR,
                "denominator": TARGET_DENOMINATOR,
            },
            "plateau_matches_11_over_12_exactly": plateau_matches,
            "plateau_horizontal_from_cycle_length": plateau_is_horizontal,
        },
        "random": {
            "trajectories": [
                {
                    "seed": seed,
                    "coverage_curve": random_curves[seed],
                    "first_reach_step": random_summary["first_reach_step_by_seed"][str(seed)],
                }
                for seed in sorted(random_curves)
            ],
            **random_summary,
        },
        "validation": {
            "passed": (
                result.validation.valid
                and independent_validation.valid
                and plateau_is_horizontal
                and random_summary["all_curves_nondecreasing"]
                and random_summary["mean_curve_nondecreasing"]
            ),
            "errors": [],
        },
    }


def _status_from_solver(value: str) -> RunStatus:
    statuses = {
        SolveStatus.OPTIMAL.value: RunStatus.OPTIMAL,
        SolveStatus.FEASIBLE.value: RunStatus.FEASIBLE,
        SolveStatus.TIMEOUT.value: RunStatus.TIMEOUT,
        SolveStatus.INFEASIBLE.value: RunStatus.INFEASIBLE,
        SolveStatus.ERROR.value: RunStatus.ERROR,
        SolveStatus.BLOCKED.value: RunStatus.BLOCKED,
    }
    try:
        return statuses[value]
    except KeyError as exc:
        raise ConfigError(f"unsupported solver status: {value!r}") from exc


def _record_from_source(payload: Mapping[str, Any], source_path: Path) -> RunRecord:
    solver = payload["solver"]
    graph = payload["graph"]
    deterministic = payload["deterministic"]
    random_data = payload["random"]
    validation = payload["validation"]
    status = _status_from_solver(str(solver["status"]))
    if not validation["passed"]:
        status = RunStatus.ERROR
    certified = bool(solver["certified"]) and status is RunStatus.OPTIMAL
    metrics = {
        "m": graph["m"],
        "num_vertices": graph["num_vertices"],
        "num_edges": graph["num_edges"],
        "best_feasible_L": deterministic["cycle_length"],
        "best_bound": solver["best_bound"],
        "final_gap": solver["optimality_gap"],
        "certified_L": deterministic["cycle_length"] if certified else None,
        "coverage": deterministic["plateau_coverage"],
        "deterministic_plateau": deterministic["plateau_coverage"],
        "plateau_matches_11_over_12_exactly": deterministic[
            "plateau_matches_11_over_12_exactly"
        ],
        "plateau_horizontal_from_cycle_length": deterministic[
            "plateau_horizontal_from_cycle_length"
        ],
        "random_final_mean_coverage": random_data["final_mean_coverage"],
        "random_final_mean_above_11_over_12": random_data[
            "final_mean_above_11_over_12"
        ],
        "random_mean_curve_first_reach_step": random_data[
            "mean_curve_first_reach_step"
        ],
        "random_mean_curve_first_reach_t_over_v": random_data[
            "mean_curve_first_reach_t_over_v"
        ],
        "random_mean_first_reach_step": random_data["mean_first_reach_step"],
        "random_unreached_seed_count": random_data["unreached_seed_count"],
        "runtime_s": solver["runtime_s"],
        "solver_status": solver["status"],
        "solver_certified": bool(solver["certified"]),
        "source_data_sha256": _file_sha256(source_path),
        "certified": certified,
    }
    error = None
    if status in {RunStatus.ERROR, RunStatus.BLOCKED}:
        error = {
            "kind": status.value,
            "message": str(solver.get("message", "E5 validation failed")),
        }
    execution = payload["execution"]
    return RunRecord(
        run_id=str(payload["run_id"]),
        experiment_id=EXPERIMENT_ID,
        mode=ExecutionMode.PRODUCTION.value,
        method=str(payload["method"]),
        config_fingerprint=str(payload["config_fingerprint"]),
        graph_fingerprint=str(graph["fingerprint"]),
        seed=None,
        started_at=str(execution["started_at"]),
        finished_at=str(execution["finished_at"]),
        platform=dict(execution["platform"]),
        dependency_versions=dict(execution["dependency_versions"]),
        solver_provenance=dict(solver["provenance"]),
        data_provenance=dict(payload["data_provenance"]),
        parameters=dict(payload["parameters"]),
        status=status,
        metrics=metrics,
        validation={"passed": bool(validation["passed"]), "errors": validation["errors"]},
        artifact_paths={"source_data": str(source_path)},
        error=error,
    )


def _failure_record(
    *,
    graph: StateGraph,
    m: int,
    config_fingerprint: str,
    run_id: str,
    seed_count: int,
    steps_per_vertex: int,
    solver: SolverSettings,
    result: SolveResult,
    started_at: str,
    finished_at: str,
    platform: Mapping[str, str],
    dependency_versions: Mapping[str, str],
) -> RunRecord:
    selected_validation = (
        validate_cycle(graph, result.selected_cycle)
        if result.selected_cycle is not None
        else result.validation
    )
    status = _status_from_solver(result.status.value)
    if status in {RunStatus.OPTIMAL, RunStatus.FEASIBLE}:
        status = RunStatus.ERROR
    errors = list(selected_validation.errors) or ["solver returned no valid selected cycle"]
    error = None
    if status in {RunStatus.ERROR, RunStatus.BLOCKED}:
        error = {"kind": status.value, "message": result.message or "; ".join(errors)}
    return RunRecord(
        run_id=run_id,
        experiment_id=EXPERIMENT_ID,
        mode=ExecutionMode.PRODUCTION.value,
        method="exact-cycle-plus-uniform-random-walk",
        config_fingerprint=config_fingerprint,
        graph_fingerprint=graph.fingerprint(),
        seed=None,
        started_at=started_at,
        finished_at=finished_at,
        platform=dict(platform),
        dependency_versions=dict(dependency_versions),
        solver_provenance=_solver_provenance(result, solver),
        data_provenance={
            "source": "analytical_hcph_graph_simulation",
            "graph_family": graph.family,
            "measured_or_trace_driven": False,
        },
        parameters={
            "q": 4,
            "k": 2,
            "m": m,
            "seeds": list(range(seed_count)),
            "seed_count": seed_count,
            "steps": steps_per_vertex * len(graph.vertices()),
            "steps_per_vertex": steps_per_vertex,
        },
        status=status,
        metrics={
            "m": m,
            "num_vertices": len(graph.vertices()),
            "num_edges": len(graph.edges()),
            "best_feasible_L": result.objective_value,
            "solver_status": result.status.value,
            "solver_certified": result.certified,
            "runtime_s": result.runtime_s,
            "certified": False,
        },
        validation={"passed": False, "errors": errors},
        artifact_paths={},
        error=error,
    )


def _validate_source(
    payload: Mapping[str, Any],
    *,
    graph: StateGraph,
    config_fingerprint: str,
    run_id: str,
    seed_count: int,
    steps_per_vertex: int,
) -> None:
    expected_steps = steps_per_vertex * len(graph.vertices())
    checks = {
        "experiment_id": payload.get("experiment_id") == EXPERIMENT_ID,
        "algorithm_version": payload.get("algorithm_version") == ALGORITHM_VERSION,
        "run_id": payload.get("run_id") == run_id,
        "config_fingerprint": payload.get("config_fingerprint") == config_fingerprint,
        "graph_fingerprint": payload.get("graph", {}).get("fingerprint") == graph.fingerprint(),
        "seed_count": payload.get("parameters", {}).get("seed_count") == seed_count,
        "steps": payload.get("parameters", {}).get("steps") == expected_steps,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ConfigError("existing E5 source data conflicts in: " + ", ".join(failed))
    try:
        solver = payload["solver"]
        validate_solver_claim(
            status=str(solver["status"]),
            certified=bool(solver["certified"]),
            provenance=solver["provenance"],
            incumbent=solver["objective_value"],
            best_bound=solver["best_bound"],
            gap=solver["optimality_gap"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"existing E5 source data has invalid solver evidence: {exc}") from exc
    try:
        cycle = tuple(State(*item) for item in payload["deterministic"]["cycle"])
        deterministic = payload["deterministic"]["coverage_curve"]
        trajectories = payload["random"]["trajectories"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError("existing E5 source data is malformed") from exc
    report = validate_cycle(graph, cycle)
    if not report.valid:
        raise ConfigError("existing E5 source data contains an invalid deterministic cycle")
    if len(deterministic) != expected_steps or len(trajectories) != seed_count:
        raise ConfigError("existing E5 source data has an incomplete trajectory matrix")
    if [item.get("seed") for item in trajectories] != list(range(seed_count)):
        raise ConfigError("existing E5 source data has a conflicting seed schedule")
    if any(len(item.get("coverage_curve", ())) != expected_steps for item in trajectories):
        raise ConfigError("existing E5 source data has a truncated random trajectory")


def _load_source(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ConfigError(f"E5 source data must be a JSON object: {path}")
    return payload


def _validate_existing_record(
    record: RunRecord,
    *,
    graph: StateGraph,
    config_fingerprint: str,
    run_id: str,
    source_path: Path,
) -> None:
    if record.run_id != run_id or record.config_fingerprint != config_fingerprint:
        raise ConfigError("existing E5 record conflicts with the active run identity")
    if record.graph_fingerprint != graph.fingerprint():
        raise ConfigError("existing E5 record conflicts with the active graph")
    if record.artifact_paths.get("source_data"):
        if not source_path.exists():
            raise ConfigError(f"existing E5 record references missing source data: {source_path}")
        if record.metrics.get("source_data_sha256") != _file_sha256(source_path):
            raise ConfigError(f"existing E5 source data hash does not match its record: {source_path}")


def _run_cell(
    *,
    root: Path,
    m: int,
    seed_count: int,
    steps_per_vertex: int,
    config_fingerprint: str,
    solver: SolverSettings,
    solver_fn: Callable[..., SolveResult],
) -> tuple[Path, dict[str, Any] | None, bool]:
    graph = build_graph(q=4, m=m, k=2)
    run_id = _run_id(config_fingerprint, m)
    record_path = root / "raw" / EXPERIMENT_ID / f"{run_id}.json"
    source_path = root / f"e5_m{m}.json"
    if record_path.exists():
        record = read_record(record_path)
        _validate_existing_record(
            record,
            graph=graph,
            config_fingerprint=config_fingerprint,
            run_id=run_id,
            source_path=source_path,
        )
        payload = None
        if source_path.exists():
            payload = _load_source(source_path)
            _validate_source(
                payload,
                graph=graph,
                config_fingerprint=config_fingerprint,
                run_id=run_id,
                seed_count=seed_count,
                steps_per_vertex=steps_per_vertex,
            )
        return record_path, payload, True
    if source_path.exists():
        payload = _load_source(source_path)
        _validate_source(
            payload,
            graph=graph,
            config_fingerprint=config_fingerprint,
            run_id=run_id,
            seed_count=seed_count,
            steps_per_vertex=steps_per_vertex,
        )
        return write_record(_record_from_source(payload, source_path), root), payload, True

    platform, dependencies = environment_snapshot()
    started_at = utc_now()
    result = solver_fn(
        graph,
        objective=ObjectiveSpec(kind="cardinality"),
        formulation="generic",
        solver_profile=solver,
        root_strategy="canonical_vertex_transitive",
    )
    finished_at = utc_now()
    selected_validation = (
        validate_cycle(graph, result.selected_cycle)
        if result.selected_cycle is not None
        else result.validation
    )
    if result.selected_cycle is None or not selected_validation.valid:
        record = _failure_record(
            graph=graph,
            m=m,
            config_fingerprint=config_fingerprint,
            run_id=run_id,
            seed_count=seed_count,
            steps_per_vertex=steps_per_vertex,
            solver=solver,
            result=result,
            started_at=started_at,
            finished_at=finished_at,
            platform=platform,
            dependency_versions=dependencies,
        )
        return write_record(record, root), None, False
    payload = _build_source_payload(
        graph=graph,
        m=m,
        seed_count=seed_count,
        steps_per_vertex=steps_per_vertex,
        config_fingerprint=config_fingerprint,
        run_id=run_id,
        solver=solver,
        result=result,
        started_at=started_at,
        finished_at=finished_at,
        platform=platform,
        dependency_versions=dependencies,
    )
    _write_json_once(source_path, payload)
    record = _record_from_source(payload, source_path)
    return write_record(record, root), payload, False


def plot_e5(
    payloads: Mapping[int, Mapping[str, Any]], *, steps_per_vertex: int
) -> tuple[Path, Path]:
    """Render the three-panel deterministic/random coverage comparison."""
    missing = set(SUPPORTED_M_VALUES) - set(payloads)
    if missing:
        raise ValueError(f"E5 figure requires all m values; missing {sorted(missing)}")
    configure()
    fig, axes = plt.subplots(1, 3, figsize=DOUBLE_COLUMN, sharex=True, sharey=True)
    for panel_index, (axis, m) in enumerate(zip(axes, SUPPORTED_M_VALUES)):
        payload = payloads[m]
        total = int(payload["graph"]["num_vertices"])
        deterministic = payload["deterministic"]["coverage_curve"]
        random_data = payload["random"]
        x_values = [(index + 1) / total for index in range(len(deterministic))]
        for index, trajectory in enumerate(random_data["trajectories"]):
            axis.plot(
                x_values,
                trajectory["coverage_curve"],
                color=PALETTE["baseline"],
                alpha=0.12,
                linewidth=0.45,
                label="seeded random walks" if panel_index == 0 and index == 0 else None,
            )
        axis.plot(
            x_values,
            random_data["mean_coverage_curve"],
            color=PALETTE["heuristic"],
            linewidth=1.2,
            label="random mean" if panel_index == 0 else None,
        )
        axis.plot(
            x_values,
            deterministic,
            color=PALETTE["exact"],
            linewidth=2.0,
            label="deterministic cycle" if panel_index == 0 else None,
        )
        target = TARGET_NUMERATOR / TARGET_DENOMINATOR
        axis.axhline(target, color="#222222", linestyle="--", linewidth=0.7)
        axis.set_title(f"$m={m}$")
        axis.set_xlim(0.0, steps_per_vertex)
        axis.set_ylim(0.0, 1.01)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#222222", linestyle="--", linewidth=0.7))
    labels.append("fixed value")
    axes[0].legend(handles, labels, frameon=False, loc="lower right")
    fig.supxlabel(r"controller updates $t/|V|$")
    fig.supylabel("visited-state fraction")
    fig.tight_layout()
    return save(fig, "e5_plateau")


def run_experiment(
    output_root: str | Path,
    *,
    m_values: Sequence[int] = SUPPORTED_M_VALUES,
    seed_count: int = DEFAULT_SEED_COUNT,
    steps_per_vertex: int = DEFAULT_STEPS_PER_VERTEX,
    solver: SolverSettings | None = None,
    solver_fn: Callable[..., SolveResult] = solve_longest_cycle,
    render_figure: bool = True,
) -> dict[str, Any]:
    """Execute requested E5 cells serially and resume immutable completed cells."""
    requested = tuple(sorted(int(value) for value in m_values))
    if not requested or len(set(requested)) != len(requested):
        raise ConfigError("m_values must be non-empty and contain no duplicates")
    if not set(requested).issubset(SUPPORTED_M_VALUES):
        raise ConfigError(f"m_values must be a subset of {SUPPORTED_M_VALUES}")
    if seed_count < 1:
        raise ConfigError("seed_count must be positive")
    if steps_per_vertex < 1:
        raise ConfigError("steps_per_vertex must be positive")
    settings = solver or SolverSettings(
        backend="gurobi",
        time_limit_s=600,
        mip_gap=0.0,
        threads=1,
        random_seed=0,
    )
    if settings.backend == "gurobi" and settings.threads != 1:
        raise ConfigError("E5 requires serial single-threaded Gurobi")
    root = Path(output_root)
    config_payload = _config_payload(
        seed_count=seed_count,
        steps_per_vertex=steps_per_vertex,
        solver=settings,
    )
    config_fingerprint = _fingerprint(config_payload)
    executed = 0
    reused = 0
    for m in requested:
        _, _, was_reused = _run_cell(
            root=root,
            m=m,
            seed_count=seed_count,
            steps_per_vertex=steps_per_vertex,
            config_fingerprint=config_fingerprint,
            solver=settings,
            solver_fn=solver_fn,
        )
        reused += int(was_reused)
        executed += int(not was_reused)

    expected_ids = [_run_id(config_fingerprint, m) for m in SUPPORTED_M_VALUES]
    records: list[str] = []
    statuses: dict[str, int] = {}
    payloads: dict[int, dict[str, Any]] = {}
    summaries: list[dict[str, Any]] = []
    for m, run_id in zip(SUPPORTED_M_VALUES, expected_ids):
        graph = build_graph(q=4, m=m, k=2)
        record_path = root / "raw" / EXPERIMENT_ID / f"{run_id}.json"
        source_path = root / f"e5_m{m}.json"
        if record_path.exists():
            record = read_record(record_path)
            _validate_existing_record(
                record,
                graph=graph,
                config_fingerprint=config_fingerprint,
                run_id=run_id,
                source_path=source_path,
            )
            records.append(str(record_path))
            statuses[record.status.value] = statuses.get(record.status.value, 0) + 1
        if source_path.exists():
            payload = _load_source(source_path)
            _validate_source(
                payload,
                graph=graph,
                config_fingerprint=config_fingerprint,
                run_id=run_id,
                seed_count=seed_count,
                steps_per_vertex=steps_per_vertex,
            )
            payloads[m] = payload
            summaries.append(
                {
                    "m": m,
                    "cycle_length": payload["deterministic"]["cycle_length"],
                    "deterministic_plateau": payload["deterministic"]["plateau_coverage"],
                    "plateau_matches_11_over_12_exactly": payload["deterministic"][
                        "plateau_matches_11_over_12_exactly"
                    ],
                    "random_final_mean_coverage": payload["random"]["final_mean_coverage"],
                    "random_mean_curve_first_reach_step": payload["random"][
                        "mean_curve_first_reach_step"
                    ],
                    "random_mean_curve_first_reach_t_over_v": payload["random"][
                        "mean_curve_first_reach_t_over_v"
                    ],
                }
            )

    figure_paths: tuple[Path, Path] | tuple[()] = ()
    if render_figure and set(payloads) == set(SUPPORTED_M_VALUES):
        figure_paths = plot_e5(payloads, steps_per_vertex=steps_per_vertex)
    manifest = RunManifest(
        manifest_id=(
            f"{ExecutionMode.PRODUCTION.value}-{config_fingerprint[:12]}-"
            f"{uuid4().hex[:8]}"
        ),
        experiment_id=EXPERIMENT_ID,
        created_at=utc_now(),
        config_fingerprint=config_fingerprint,
        expected_run_ids=tuple(expected_ids),
        records=tuple(records),
        statuses=statuses,
    )
    manifest_path = write_manifest(manifest, root)
    complete = len(records) == len(expected_ids) and len(payloads) == len(expected_ids)
    return {
        "experiment": EXPERIMENT_ID,
        "status": "complete" if complete else "incomplete",
        "config_fingerprint": config_fingerprint,
        "manifest": str(manifest_path),
        "records": records,
        "source_data": [str(root / f"e5_m{m}.json") for m in sorted(payloads)],
        "figures": [str(path) for path in figure_paths],
        "summaries": summaries,
        "statuses": statuses,
        "expected_cells": len(expected_ids),
        "completed_cells": len(payloads),
        "executed_cells": executed,
        "reused_cells": reused,
    }


def _parse_m_values(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise ConfigError("--m-values must be a comma-separated list of integers") from exc
    if not values:
        raise ConfigError("--m-values must not be empty")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Run serial EXP-5 coverage trajectories")
    parser.add_argument("--m-values", default="4,8,16")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEED_COUNT)
    parser.add_argument("--steps-per-vertex", type=int, default=DEFAULT_STEPS_PER_VERTEX)
    parser.add_argument("--time-limit-s", type=float, default=600.0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    args = parser.parse_args()
    try:
        solver = SolverSettings(
            backend="gurobi",
            time_limit_s=args.time_limit_s,
            mip_gap=0.0,
            threads=1,
            random_seed=0,
        )
        result = run_experiment(
            args.output_root,
            m_values=_parse_m_values(args.m_values),
            seed_count=args.seeds,
            steps_per_vertex=args.steps_per_vertex,
            solver=solver,
        )
    except (ConfigError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
