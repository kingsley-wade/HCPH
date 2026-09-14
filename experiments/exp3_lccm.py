"""Bounded E3/E3B heuristic runner.

The default configuration is deliberately small enough for a smoke test.  A
production matrix is never inferred from this module; it must be declared in
YAML and is processed serially in deterministic ``q,m,seed,method`` order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from hcph_acda.config import ConfigError, ExecutionMode, ExperimentKind, load_config
from hcph_acda.records import RunManifest, make_run_id, utc_now, write_manifest
from hcph_acda.anytime import TRACE_SCHEMA_VERSION

try:  # Support both ``python -m experiments.exp3_lccm`` and direct scripts.
    from .e3_common import (
        HEURISTIC_METHODS,
        LCCM_VARIANTS,
        HeuristicBudget,
        build_e3_graph,
        write_policy_record,
    )
except ImportError:  # pragma: no cover - exercised by the CLI smoke check
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.e3_common import (
        HEURISTIC_METHODS,
        LCCM_VARIANTS,
        HeuristicBudget,
        build_e3_graph,
        write_policy_record,
    )


DEFAULT_ABLATIONS = ("LCCM-no-orbit", "LCCM-random-delete", "LCCM-no-reinsert")


def _as_int_tuple(value: object, *, name: str) -> tuple[int, ...]:
    if value is None:
        raise ConfigError(f"E3 option {name} is required")
    if isinstance(value, (str, bytes)):
        raise ConfigError(f"E3 option {name} must be a sequence of integers")
    try:
        values = tuple(sorted({int(item) for item in value}))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"E3 option {name} must be a sequence of integers") from exc
    if not values:
        raise ConfigError(f"E3 option {name} must not be empty")
    return values


def _budget(options: dict[str, Any]) -> HeuristicBudget:
    raw = options.get("budget", {})
    if not isinstance(raw, dict):
        raise ConfigError("E3 option budget must be a mapping")
    try:
        return HeuristicBudget(
            max_steps=None if raw.get("max_steps") is None else int(raw.get("max_steps")),
            max_starts=int(raw.get("max_starts", 32)),
            time_limit_s=None if raw.get("time_limit_s") is None else float(raw.get("time_limit_s")),
            max_moves=int(raw.get("max_moves", 250)),
            max_attempts=int(raw.get("max_attempts", 20)),
            max_candidates_per_round=int(raw.get("max_candidates_per_round", 4000)),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid E3 heuristic budget: {exc}") from exc


def _methods(options: dict[str, Any]) -> tuple[str, ...]:
    requested = options.get("methods", HEURISTIC_METHODS + DEFAULT_ABLATIONS)
    if not isinstance(requested, (list, tuple)) or not requested:
        raise ConfigError("E3 methods must be a non-empty sequence")
    result = tuple(str(item) for item in requested)
    known = set(HEURISTIC_METHODS) | set(LCCM_VARIANTS)
    unknown = sorted(set(result) - known)
    if unknown:
        raise ConfigError(f"unknown E3 methods: {unknown}")
    if len(set(result)) != len(result):
        raise ConfigError("E3 methods must be unique")
    return result


def run_benchmark(
    config_path: str | Path,
    output_root: str | Path | None = None,
    *,
    q_values: tuple[int, ...] | None = None,
    m_values: tuple[int, ...] | None = None,
    seed_values: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    if config.experiment not in {ExperimentKind.E3, ExperimentKind.E3_SCALING}:
        raise ConfigError("E3 runner requires experiment=e3_lccm or e3_lccm_scaling")
    experiment_id = config.experiment.value
    if config.mode not in {ExecutionMode.SMOKE, ExecutionMode.PRODUCTION}:
        raise ConfigError("E3 runner requires mode_b_smoke or mode_b_production")
    options = dict(config.experiment_options)
    # The YAML options are the preregistered production matrix.  CLI values
    # are execution selectors and may request a non-empty subset for safe
    # smoke/resume work; they must never redefine the declared matrix.
    declared_qs = _as_int_tuple(options.get("q_values", (config.q,)), name="q_values")
    declared_ms = _as_int_tuple(options.get("m_values", config.m), name="m_values")
    declared_seeds = _as_int_tuple(options.get("seeds", config.seeds), name="seeds")
    qs = _as_int_tuple(q_values if q_values is not None else declared_qs, name="q_values")
    ms = _as_int_tuple(m_values if m_values is not None else declared_ms, name="m_values")
    seeds = _as_int_tuple(seed_values if seed_values is not None else declared_seeds, name="seeds")
    if not set(qs).issubset(set(declared_qs)):
        raise ConfigError("E3 q_values must be a subset of the declared q matrix")
    if not set(ms).issubset(set(declared_ms)) or not set(ms).issubset(set(config.m)):
        raise ConfigError("E3 m_values must be a subset of the configured m matrix")
    if not set(seeds).issubset(set(declared_seeds)) or not set(seeds).issubset(set(config.seeds)):
        raise ConfigError("E3 seeds must be a subset of the configured seed matrix")
    methods = _methods(options)
    weight_modes = tuple(str(item) for item in options.get("weight_modes", ("unit",)))
    if (
        not weight_modes
        or len(set(weight_modes)) != len(weight_modes)
        or any(mode not in {"unit", "hashed"} for mode in weight_modes)
    ):
        raise ConfigError("E3 weight_modes must contain unit and/or hashed")
    if config.mode is ExecutionMode.PRODUCTION and config.experiment is ExperimentKind.E3:
        if config.q != 4 or config.k != 2:
            raise ConfigError("E3 production requires q=4 and k=2 as the base model")
        if (
            tuple(declared_qs) != (4, 6, 8)
            or tuple(declared_ms) != (16, 32, 64)
            or len(declared_seeds) != 20
        ):
            raise ConfigError(
                "E3 production requires declared q={4,6,8}, m={16,32,64}, and 20 configured seeds"
            )
    budget = _budget(options)
    store_cycle = bool(options.get("store_cycle", False))
    record_trace = options.get("record_incumbent_trace", False)
    if not isinstance(record_trace, bool):
        raise ConfigError("record_incumbent_trace must be a boolean")
    if record_trace and options.get("incumbent_trace_version", TRACE_SCHEMA_VERSION) != TRACE_SCHEMA_VERSION:
        raise ConfigError("unsupported incumbent trace version")
    root = Path(output_root or config.output_root)
    records: list[str] = []
    statuses: dict[str, int] = {}
    executed = 0
    reused = 0
    expected_ids: list[str] = []
    for q in sorted(qs):
        if q < 3:
            raise ConfigError("E3 q values must be at least 3")
        for m in sorted(ms):
            for seed in sorted(seeds):
                for weight_mode in weight_modes:
                    graph = build_e3_graph(config, q=q, m=m, seed=seed, weight_mode=weight_mode)
                    for method in methods:
                        expected_path = root / "raw" / experiment_id
                        # Compute the same stable suffix used by
                        # ``write_policy_record`` so resume accounting is
                        # independent of filesystem timestamps.
                        expected_run_id = make_run_id(
                            experiment_id,
                            config.fingerprint(),
                            seed,
                            suffix=(
                                f"q{q}-m{m}-{weight_mode}-"
                                f"{method.lower().replace('-', '_')}"
                            ),
                        )
                        expected_path /= f"{expected_run_id}.json"
                        was_existing = expected_path.exists()
                        path, record = write_policy_record(
                            config,
                            graph,
                            q=q,
                            m=m,
                            seed=seed,
                            method=method,
                            budget=budget,
                            weight_mode=weight_mode,
                            store_cycle=store_cycle,
                            output_root=str(root),
                            **({"record_trace": True} if record_trace else {}),
                        )
                        path_obj = Path(path)
                        if record.run_id not in expected_ids:
                            expected_ids.append(record.run_id)
                        if path_obj.stat().st_mtime_ns <= 0:  # pragma: no cover - filesystem sanity guard
                            raise OSError(f"invalid record timestamp: {path_obj}")
                        records.append(path)
                        statuses[record.status.value] = statuses.get(record.status.value, 0) + 1
                        if was_existing:
                            reused += 1
                        else:
                            executed += 1
    manifest = RunManifest(
        manifest_id=f"{config.mode.value}-{config.fingerprint()[:12]}-{uuid4().hex[:8]}",
        experiment_id=experiment_id,
        created_at=utc_now(),
        config_fingerprint=config.fingerprint(),
        expected_run_ids=tuple(expected_ids),
        records=tuple(records),
        statuses=statuses,
    )
    manifest_path = write_manifest(manifest, root)
    return {
        "experiment": experiment_id,
        "mode": config.mode.value,
        "records": records,
        "manifest": str(manifest_path),
        "statuses": statuses,
        "expected_cells": len(expected_ids),
        "executed_cells": executed,
        "reused_cells": reused,
        "methods": list(methods),
        "q_values": list(qs),
        "m_values": list(ms),
        "seeds": list(seeds),
        "weight_modes": list(weight_modes),
        "record_incumbent_trace": record_trace,
        "status": "complete" if len(records) == len(expected_ids) else "incomplete",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded serial E3/LCCM heuristic cells")
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--q-values", default=None)
    parser.add_argument("--m-values", default=None)
    parser.add_argument("--seeds", default=None)
    args = parser.parse_args()
    try:
        parse = lambda value: tuple(int(item.strip()) for item in value.split(",") if item.strip()) if value else None
        result = run_benchmark(
            args.config,
            args.output_root,
            q_values=parse(args.q_values),
            m_values=parse(args.m_values),
            seed_values=parse(args.seeds),
        )
    except (ConfigError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
