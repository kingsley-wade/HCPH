"""Auditable E6 interference evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from hcph_acda.aggregation import load_record_set, summarize_metric
from hcph_acda.config import (
    ConfigError,
    ExecutionMode,
    ExperimentConfig,
    ExperimentKind,
    load_config,
)
from hcph_acda.graph import State, StateGraph, build_graph, build_graph_from_config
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
from hcph_acda.traces import (
    TraceDataError,
    evaluate_schedule,
    load_trace,
    load_trace_manifest,
    sample_window_offsets,
)

try:  # Support both ``python -m`` and direct-script execution.
    from .e3_common import HeuristicBudget, run_policy
except ImportError:  # pragma: no cover - exercised by CLI smoke checks
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.e3_common import HeuristicBudget, run_policy


EXPERIMENT_ID = "e6_trace_driven"
SYNTHETIC_DATA_VERSION = "synthetic-v1"
SYNTHETIC_PATTERNS = ("periodic", "burst", "channel_biased", "mixed")
SYNTHETIC_METHODS = ("random-admissible", "greedy-extension", "LCCM-full")


def synthetic_interference(channel: int, tau: int, pattern: str, m: int) -> float:
    """Return a deterministic analytical interference level."""
    if m < 1:
        raise ValueError("synthetic interference requires positive m")
    if pattern == "periodic":
        return 1.0 if (tau % 8) < 4 else 0.4
    if pattern == "burst":
        return 2.0 if 6 <= (tau % m) < 10 else 0.4
    if pattern == "channel_biased":
        return 2.0 if channel == 1 else 0.8
    if pattern == "mixed":
        base = 1.0 if (tau % 8) < 4 else 0.4
        return base + (0.6 if channel == 1 else 0.0)
    raise ValueError(f"unknown interference pattern: {pattern}")


def utility_weights(graph: StateGraph, pattern: str) -> dict[tuple[int, int, int], float]:
    """Convert analytical interference into non-negative state weights."""
    return {
        state.as_tuple(): 1.0
        / (1.0 + synthetic_interference(state.b, state.tau, pattern, graph.m))
        for state in graph.vertices()
    }


def _as_unique_names(value: object, *, name: str, allowed: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"E6 synthetic option {name} must be a non-empty sequence")
    names = tuple(str(item) for item in value)
    if len(set(names)) != len(names):
        raise ConfigError(f"E6 synthetic option {name} must contain unique values")
    unknown = sorted(set(names) - set(allowed))
    if unknown:
        raise ConfigError(f"unknown E6 synthetic {name}: {unknown}")
    return names


def _synthetic_budget(config: ExperimentConfig) -> HeuristicBudget:
    raw = config.experiment_options.get("budget", {})
    if not isinstance(raw, dict):
        raise ConfigError("E6 synthetic option budget must be a mapping")
    try:
        return HeuristicBudget(
            max_steps=None if raw.get("max_steps") is None else int(raw["max_steps"]),
            max_starts=int(raw.get("max_starts", 32)),
            time_limit_s=float(raw.get("time_limit_s", config.solver.time_limit_s)),
            max_moves=int(raw.get("max_moves", 250)),
            max_attempts=int(raw.get("max_attempts", 20)),
            max_candidates_per_round=int(raw.get("max_candidates_per_round", 4000)),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid E6 synthetic heuristic budget: {exc}") from exc


def _synthetic_settings(
    config: ExperimentConfig,
) -> tuple[tuple[str, ...], tuple[str, ...], float, HeuristicBudget]:
    options = config.experiment_options
    if options.get("interference_source") != "synthetic":
        raise ConfigError("E6 synthetic execution requires interference_source=synthetic")
    if config.data_version != SYNTHETIC_DATA_VERSION:
        raise ConfigError(f"E6 synthetic execution requires data_version={SYNTHETIC_DATA_VERSION}")
    patterns = _as_unique_names(
        options.get("patterns"), name="patterns", allowed=SYNTHETIC_PATTERNS
    )
    methods = _as_unique_names(
        options.get("methods"), name="methods", allowed=SYNTHETIC_METHODS
    )
    try:
        bad_quantile = float(options.get("bad_quantile", 0.9))
    except (TypeError, ValueError) as exc:
        raise ConfigError("E6 synthetic bad_quantile must be numeric") from exc
    if not 0.0 <= bad_quantile <= 1.0:
        raise ConfigError("E6 synthetic bad_quantile must be in [0,1]")
    if config.solver.threads != 1:
        raise ConfigError("E6 synthetic cells must execute serially with solver.threads=1")
    if config.mode is ExecutionMode.PRODUCTION:
        exact_matrix = (
            config.q == 4
            and config.k == 2
            and config.m == (16,)
            and config.seeds == tuple(range(10))
            and patterns == SYNTHETIC_PATTERNS
            and methods == SYNTHETIC_METHODS
        )
        if not exact_matrix:
            raise ConfigError(
                "E6 synthetic production requires q=4, m={16}, seeds=0..9, "
                "four preregistered patterns, and three preregistered methods"
            )
    return patterns, methods, bad_quantile, _synthetic_budget(config)


def synthetic_plan(config: ExperimentConfig) -> tuple[dict[str, object], ...]:
    """Return the deterministic synthetic cell matrix after validation."""
    patterns, methods, bad_quantile, budget = _synthetic_settings(config)
    return tuple(
        {
            "q": config.q,
            "m": m,
            "seed": seed,
            "pattern": pattern,
            "method": method,
            "bad_quantile": bad_quantile,
            "budget": budget.as_dict(),
        }
        for m in config.m
        for pattern in patterns
        for method in methods
        for seed in config.seeds
    )


def _weighted_graph(config: ExperimentConfig, *, m: int, pattern: str) -> StateGraph:
    base = build_graph_from_config(config, m)
    availability = config.availability
    return build_graph(
        q=config.q,
        m=m,
        k=config.k,
        availability=availability,
        state_blacklist=availability.state_blacklist,
        transition_blacklist=availability.transition_blacklist,
        state_weights=utility_weights(base, pattern),
    )


def _quantile(values: Iterable[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot compute a synthetic threshold from no states")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _synthetic_interference_metrics(
    graph: StateGraph,
    cycle: tuple[State, ...] | None,
    *,
    pattern: str,
    bad_quantile: float,
) -> dict[str, float | int | None]:
    levels = tuple(
        synthetic_interference(state.b, state.tau, pattern, graph.m)
        for state in graph.vertices()
    )
    threshold = _quantile(levels, bad_quantile)
    selected = tuple(
        synthetic_interference(state.b, state.tau, pattern, graph.m)
        for state in (cycle or ())
    )
    return {
        "mean_interference_level": sum(selected) / len(selected) if selected else None,
        "bad_channel_hit_rate": (
            sum(value >= threshold for value in selected) / len(selected) if selected else None
        ),
        "bad_threshold": threshold,
        "bad_quantile": bad_quantile,
        "interference_sample_count": len(selected),
    }


def _cycle_digest(cycle: tuple[State, ...] | None) -> str | None:
    if cycle is None:
        return None
    payload = json.dumps(
        [state.as_tuple() for state in cycle], separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _synthetic_run_id(
    config: ExperimentConfig, *, m: int, pattern: str, method: str, seed: int
) -> str:
    suffix = f"m{m}-{pattern}-{method.lower().replace('-', '_')}"
    return make_run_id(EXPERIMENT_ID, config.fingerprint(), seed, suffix=suffix)


def _synthetic_path(
    root: Path, config: ExperimentConfig, *, m: int, pattern: str, method: str, seed: int
) -> Path:
    run_id = _synthetic_run_id(config, m=m, pattern=pattern, method=method, seed=seed)
    return root / "raw" / EXPERIMENT_ID / f"{run_id}.json"


def _validate_synthetic_replay(
    record: RunRecord,
    *,
    config: ExperimentConfig,
    graph: StateGraph,
    cell: dict[str, object],
) -> None:
    expected_run_id = _synthetic_run_id(
        config,
        m=int(cell["m"]),
        pattern=str(cell["pattern"]),
        method=str(cell["method"]),
        seed=int(cell["seed"]),
    )
    checks = {
        "run_id": (record.run_id, expected_run_id),
        "experiment_id": (record.experiment_id, EXPERIMENT_ID),
        "config_fingerprint": (record.config_fingerprint, config.fingerprint()),
        "graph_fingerprint": (record.graph_fingerprint, graph.fingerprint()),
        "method": (record.method, cell["method"]),
        "seed": (record.seed, cell["seed"]),
    }
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise ConfigError(f"existing E6 synthetic record conflicts in {name}: {record.run_id}")
    for name in ("q", "m", "seed", "pattern", "method", "bad_quantile", "budget"):
        if record.parameters.get(name) != cell[name]:
            raise ConfigError(
                f"existing E6 synthetic record conflicts in parameters.{name}: {record.run_id}"
            )
    expected_provenance = {
        "source": "synthetic",
        "pattern": cell["pattern"],
        "data_version": SYNTHETIC_DATA_VERSION,
    }
    for name, expected in expected_provenance.items():
        if record.data_provenance.get(name) != expected:
            raise ConfigError(
                f"existing E6 synthetic record conflicts in data_provenance.{name}: "
                f"{record.run_id}"
            )


def _synthetic_record(
    config: ExperimentConfig,
    graph: StateGraph,
    *,
    cell: dict[str, object],
    budget: HeuristicBudget,
) -> RunRecord:
    method = str(cell["method"])
    seed = int(cell["seed"])
    pattern = str(cell["pattern"])
    started_at = utc_now()
    result = run_policy(graph, method=method, seed=seed, budget=budget)
    metrics = dict(result.metrics)
    metrics.update(
        _synthetic_interference_metrics(
            graph,
            result.selected_cycle,
            pattern=pattern,
            bad_quantile=float(cell["bad_quantile"]),
        )
    )
    metrics.update(
        {
            "q": int(cell["q"]),
            "m": int(cell["m"]),
            "runtime_s": result.runtime_s,
            "method_budget": budget.as_dict(),
            "cycle_digest_sha256": _cycle_digest(result.selected_cycle),
            "cycle_length": len(result.selected_cycle or ()),
            "selected_cycle": [state.as_tuple() for state in result.selected_cycle or ()],
            "history": list(result.history),
            "initial_orbit_count": result.initial_orbit_count,
            "final_orbit_count": result.final_orbit_count,
            "synthetic_model": True,
        }
    )
    if result.status == "feasible" and result.validation.valid:
        status = RunStatus.FEASIBLE
    elif result.status == "timeout":
        status = RunStatus.TIMEOUT
    else:
        status = RunStatus.ERROR
    error = None
    if status is RunStatus.ERROR:
        error = {
            "kind": "synthetic_heuristic_error",
            "message": result.error or "invalid synthetic policy result",
        }
    platform, dependencies = environment_snapshot()
    platform["execution"] = "uv run"
    platform["python_environment"] = ".venv"
    return RunRecord(
        run_id=_synthetic_run_id(
            config,
            m=int(cell["m"]),
            pattern=pattern,
            method=method,
            seed=seed,
        ),
        experiment_id=EXPERIMENT_ID,
        mode=config.mode.value,
        method=method,
        config_fingerprint=config.fingerprint(),
        graph_fingerprint=graph.fingerprint(),
        seed=seed,
        started_at=started_at,
        finished_at=utc_now(),
        platform=platform,
        dependency_versions=dependencies,
        solver_provenance={
            "backend": "heuristic",
            "execution_policy": "single_process_serial_cells",
            "budget": budget.as_dict(),
        },
        data_provenance={
            "source": "synthetic",
            "pattern": pattern,
            "data_version": SYNTHETIC_DATA_VERSION,
            "evidence_type": "declared_analytical_interference_model",
            "is_measurement": False,
            "weight_formula": "1/(1+interference)",
            "weight_aware_construction": False,
            "weights_used_for": "post_hoc_utility_evaluation_only",
        },
        parameters={
            **cell,
            "interference_source": "synthetic",
            "data_version": SYNTHETIC_DATA_VERSION,
        },
        status=status,
        metrics=metrics,
        validation={
            "passed": result.validation.valid,
            "errors": result.validation.errors,
        },
        artifact_paths={},
        error=error,
    )


def _format_ci(row: dict[str, object] | None) -> str:
    if row is None or row.get("mean") is None:
        return r"--"
    center = float(row["mean"])
    low = float(row["ci95_low"]) if row.get("ci95_low") is not None else center
    high = float(row["ci95_high"]) if row.get("ci95_high") is not None else center
    margin = max(center - low, high - center, 0.0)
    return f"${center:.3f}\\pm{margin:.3f}$"


def _latex_text(value: str) -> str:
    return value.replace("_", r"\_")


def write_utility_table(record_paths: Iterable[str | Path], output_path: str | Path) -> Path:
    """Aggregate synthetic E6 records and write the preregistered LaTeX table."""
    records = load_record_set(record_paths, expected_experiment=EXPERIMENT_ID)
    if any(record.data_provenance.get("source") != "synthetic" for record in records):
        raise ConfigError("E6 utility table accepts synthetic records only")
    if len({record.parameters.get("m") for record in records}) != 1:
        raise ConfigError("E6 utility table requires one fixed m value")
    metric_names = (
        "delta_occ",
        "h_max",
        "coverage",
        "weighted_utility",
        "bad_channel_hit_rate",
    )
    summaries: dict[str, dict[tuple[str, str], dict[str, object]]] = {}
    for metric in metric_names:
        rows = summarize_metric(records, metric=metric, group_by=("pattern", "method"))
        summaries[metric] = {
            (str(row["pattern"]), str(row["method"])): row for row in rows
        }
    keys = sorted(
        summaries["coverage"],
        key=lambda key: (
            SYNTHETIC_PATTERNS.index(key[0]),
            SYNTHETIC_METHODS.index(key[1]),
        ),
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Mean $\pm$ 95\% confidence intervals over seeds under "
            r"declared synthetic interference models (not measured data).}"
        ),
        r"\label{tab:e6-utility}",
        r"\small",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        (
            r"Pattern & Method & $\Delta_{\mathrm{occ}}$ & $H_{\max}$ & "
            r"$\rho$ & Utility & Bad-hit rate\\"
        ),
        r"\midrule",
    ]
    previous_pattern: str | None = None
    for pattern, method in keys:
        if previous_pattern is not None and pattern != previous_pattern:
            lines.append(r"\addlinespace")
        lines.append(
            f"{_latex_text(pattern)} & {_latex_text(method)} & "
            f"{_format_ci(summaries['delta_occ'].get((pattern, method)))} & "
            f"{_format_ci(summaries['h_max'].get((pattern, method)))} & "
            f"{_format_ci(summaries['coverage'].get((pattern, method)))} & "
            f"{_format_ci(summaries['weighted_utility'].get((pattern, method)))} & "
            f"{_format_ci(summaries['bad_channel_hit_rate'].get((pattern, method)))}\\\\"
        )
        previous_pattern = pattern
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run_synthetic_evaluation(
    config: ExperimentConfig,
    root: Path,
    *,
    table_output: str | Path | None,
) -> dict[str, Any]:
    plan = synthetic_plan(config)
    _, _, _, budget = _synthetic_settings(config)
    records: list[str] = []
    expected: list[str] = []
    statuses: dict[str, int] = {}
    anomalous: list[str] = []
    executed = reused = 0
    graphs: dict[tuple[int, str], StateGraph] = {}
    for cell in plan:
        m = int(cell["m"])
        pattern = str(cell["pattern"])
        method = str(cell["method"])
        seed = int(cell["seed"])
        key = (m, pattern)
        if key not in graphs:
            graphs[key] = _weighted_graph(config, m=m, pattern=pattern)
        graph = graphs[key]
        path = _synthetic_path(
            root, config, m=m, pattern=pattern, method=method, seed=seed
        )
        if path.exists():
            record = read_record(path)
            _validate_synthetic_replay(record, config=config, graph=graph, cell=cell)
            reused += 1
        else:
            record = _synthetic_record(config, graph, cell=cell, budget=budget)
            path = write_record(record, root)
            executed += 1
        records.append(str(path))
        expected.append(record.run_id)
        statuses[record.status.value] = statuses.get(record.status.value, 0) + 1
        if record.status not in {RunStatus.FEASIBLE, RunStatus.OPTIMAL}:
            anomalous.append(record.run_id)
    manifest = RunManifest(
        manifest_id=f"{config.mode.value}-{config.fingerprint()[:12]}-{uuid4().hex[:8]}",
        experiment_id=EXPERIMENT_ID,
        created_at=utc_now(),
        config_fingerprint=config.fingerprint(),
        expected_run_ids=tuple(expected),
        records=tuple(records),
        statuses=statuses,
    )
    manifest_path = write_manifest(manifest, root)
    table_path: Path | None = None
    if config.mode is ExecutionMode.PRODUCTION:
        table_path = write_utility_table(
            records, table_output or Path("results/tables/e6_utility.tex")
        )
    return {
        "experiment": EXPERIMENT_ID,
        "evidence_type": "synthetic",
        "data_version": SYNTHETIC_DATA_VERSION,
        "status": "complete" if len(records) == len(plan) else "incomplete",
        "expected_cells": len(plan),
        "records": records,
        "manifest": str(manifest_path),
        "table": str(table_path) if table_path is not None else None,
        "statuses": statuses,
        "anomalous_run_ids": anomalous,
        "executed_cells": executed,
        "reused_cells": reused,
    }


def _trace_record(
    *,
    config: ExperimentConfig,
    method: str,
    seed: int,
    parameters: dict[str, Any],
    metrics: dict[str, Any],
    status: RunStatus,
    error: dict[str, Any] | None = None,
) -> RunRecord:
    platform, dependencies = environment_snapshot()
    platform["execution"] = "uv run"
    platform["python_environment"] = ".venv"
    suffix = (
        f"{parameters.get('source_id', 'blocked')}-"
        f"{parameters.get('window_offset', 'none')}-"
        f"{method.lower().replace('-', '_')}"
    )
    return RunRecord(
        run_id=make_run_id(EXPERIMENT_ID, config.fingerprint(), seed, suffix=suffix),
        experiment_id=EXPERIMENT_ID,
        mode=config.mode.value,
        method=method,
        config_fingerprint=config.fingerprint(),
        graph_fingerprint=None,
        seed=seed,
        started_at=utc_now(),
        finished_at=utc_now(),
        platform=platform,
        dependency_versions=dependencies,
        solver_provenance={"backend": "trace_evaluation", "execution_policy": "single_process"},
        data_provenance={
            "source_id": parameters.get("source_id"),
            "trace_manifest": parameters.get("trace_manifest"),
            "evidence_type": "trace_driven_exposure",
        },
        parameters=parameters,
        status=status,
        metrics=metrics,
        validation={"passed": status is RunStatus.FEASIBLE},
        artifact_paths={},
        error=error,
    )


def _write_or_reuse(record: RunRecord, root: Path) -> tuple[Path, bool]:
    path = root / "raw" / EXPERIMENT_ID / f"{record.run_id}.json"
    if path.exists():
        existing = read_record(path)
        for field in ("run_id", "config_fingerprint", "method", "seed", "parameters", "status"):
            if getattr(existing, field) != getattr(record, field):
                raise ConfigError(f"existing E6 record conflicts in {field}: {path}")
        return path, True
    return write_record(record, root), False


def _summary(values: list[float]) -> dict[str, object]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "ci95_low": None,
            "ci95_high": None,
            "ci_method": "normal_approximation_1.96",
        }
    center = sum(values) / len(values)
    if len(values) < 2:
        return {
            "n": 1,
            "mean": center,
            "std": 0.0,
            "ci95_low": center,
            "ci95_high": center,
            "ci_method": "normal_approximation_1.96",
        }
    variance = sum((value - center) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * math.sqrt(variance) / math.sqrt(len(values))
    return {
        "n": len(values),
        "mean": center,
        "std": math.sqrt(variance),
        "ci95_low": center - margin,
        "ci95_high": center + margin,
        "ci_method": "normal_approximation_1.96",
    }


def _blocked_record(
    config: ExperimentConfig, root: Path, *, manifest_path: Path, reason: str
) -> tuple[Path, bool]:
    record = _trace_record(
        config=config,
        method="trace-prerequisite",
        seed=config.seeds[0],
        parameters={
            "source_id": None,
            "trace_manifest": str(manifest_path),
            "window_offset": None,
            "window_length": int(config.experiment_options.get("window_length", 1)),
            "schedule": None,
        },
        metrics={
            "mean_interference_exposure": None,
            "bad_channel_hit_rate": None,
            "aggregate_status": "blocked",
        },
        status=RunStatus.BLOCKED,
        error={"kind": "trace_prerequisite", "message": reason},
    )
    return _write_or_reuse(record, root)


def run_trace_evaluation(
    config_path: str | Path,
    output_root: str | Path | None = None,
    *,
    table_output: str | Path | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path)
    config = load_config(config_path)
    if config.experiment is not ExperimentKind.E6:
        raise ConfigError(f"E6 runner requires experiment={EXPERIMENT_ID}")
    if config.mode not in {ExecutionMode.SMOKE, ExecutionMode.PRODUCTION}:
        raise ConfigError("E6 runner requires mode_b_smoke or mode_b_production")
    options = dict(config.experiment_options)
    root = Path(output_root or config.output_root)
    if options.get("interference_source") == "synthetic":
        return _run_synthetic_evaluation(config, root, table_output=table_output)

    raw_manifest = options.get("trace_manifest")
    if raw_manifest is None:
        raise ConfigError("E6 option trace_manifest is required")
    manifest_path = Path(raw_manifest)
    if not manifest_path.is_absolute():
        manifest_path = config_path.parent / manifest_path
    try:
        manifest = load_trace_manifest(manifest_path)
        trace = load_trace(manifest, base_dir=manifest_path.parent)
    except (TraceDataError, OSError, ValueError) as exc:
        path, reused = _blocked_record(config, root, manifest_path=manifest_path, reason=str(exc))
        record = read_record(path)
        manifest_record = RunManifest(
            manifest_id=f"{config.mode.value}-{config.fingerprint()[:12]}-{uuid4().hex[:8]}",
            experiment_id=EXPERIMENT_ID,
            created_at=utc_now(),
            config_fingerprint=config.fingerprint(),
            expected_run_ids=(record.run_id,),
            records=(str(path),),
            statuses={record.status.value: 1},
        )
        manifest_path_out = write_manifest(manifest_record, root)
        return {
            "experiment": EXPERIMENT_ID,
            "status": "blocked",
            "records": [str(path)],
            "manifest": str(manifest_path_out),
            "executed_cells": 0 if reused else 1,
            "reused_cells": 1 if reused else 0,
            "reason": str(exc),
        }

    try:
        window_count = int(options.get("window_count", 50))
        window_length = int(options.get("window_length", 1))
        bad_quantile = float(options.get("bad_quantile", 0.9))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid E6 window options: {exc}") from exc
    if window_count < 1 or window_length < 1:
        raise ConfigError("E6 window_count and window_length must be positive")
    schedules_raw = options.get("schedules")
    if not isinstance(schedules_raw, dict) or not schedules_raw:
        raise ConfigError("E6 schedules must be a non-empty mapping")
    schedules: dict[str, tuple[int, ...]] = {}
    for name, schedule in schedules_raw.items():
        if not isinstance(schedule, (list, tuple)) or not schedule:
            raise ConfigError(f"E6 schedule {name!r} must be a non-empty sequence")
        schedules[str(name)] = tuple(int(channel) for channel in schedule)
    offsets = sample_window_offsets(
        trace_length=len(trace.times),
        window_length=window_length,
        count=window_count,
        seed=int(config.seeds[0]),
    )
    records: list[str] = []
    expected: list[str] = []
    statuses: dict[str, int] = {}
    executed = reused = 0
    summaries: dict[str, dict[str, object]] = {}
    for schedule_name, schedule in sorted(schedules.items()):
        exposure_values: list[float] = []
        bad_values: list[float] = []
        for offset in offsets:
            result = evaluate_schedule(
                trace,
                schedule,
                offset=offset,
                window_length=window_length,
                bad_quantile=bad_quantile,
            )
            exposure_values.append(result.mean_interference_exposure)
            bad_values.append(result.bad_channel_hit_rate)
            record = _trace_record(
                config=config,
                method=schedule_name,
                seed=config.seeds[0],
                parameters={
                    "source_id": manifest.source_id,
                    "trace_manifest": str(manifest_path),
                    "window_offset": offset,
                    "window_length": window_length,
                    "window_count": window_count,
                    "schedule": list(schedule),
                    "schedule_name": schedule_name,
                    "bad_quantile": bad_quantile,
                    "time_unit": manifest.time_unit,
                    "value_unit": manifest.value_unit,
                },
                metrics={**result.as_dict(), "aggregate_status": "available"},
                status=RunStatus.FEASIBLE,
            )
            path, was_reused = _write_or_reuse(record, root)
            records.append(str(path))
            expected.append(record.run_id)
            statuses[record.status.value] = statuses.get(record.status.value, 0) + 1
            if was_reused:
                reused += 1
            else:
                executed += 1
        summaries[schedule_name] = {
            "mean_interference_exposure": _summary(exposure_values),
            "bad_channel_hit_rate": _summary(bad_values),
        }
    run_manifest = RunManifest(
        manifest_id=f"{config.mode.value}-{config.fingerprint()[:12]}-{uuid4().hex[:8]}",
        experiment_id=EXPERIMENT_ID,
        created_at=utc_now(),
        config_fingerprint=config.fingerprint(),
        expected_run_ids=tuple(expected),
        records=tuple(records),
        statuses=statuses,
    )
    output_manifest = write_manifest(run_manifest, root)
    return {
        "experiment": EXPERIMENT_ID,
        "status": "complete",
        "records": records,
        "manifest": str(output_manifest),
        "executed_cells": executed,
        "reused_cells": reused,
        "summaries": summaries,
        "window_offsets": list(offsets),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run manifest-gated measured or declared synthetic E6 evaluation"
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--table-output", type=Path, default=None)
    args = parser.parse_args()
    try:
        result = run_trace_evaluation(
            args.config, args.output_root, table_output=args.table_output
        )
    except (ConfigError, TraceDataError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
