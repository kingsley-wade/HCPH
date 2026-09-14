'''
E4: Perturbation Experiments
'''

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from hcph_acda.config import ConfigError, ExecutionMode, ExperimentKind, load_config
from hcph_acda.graph import (
    GraphError,
    build_graph,
    build_phase_blacklist_graph,
    randomly_delete_transitions,
)
from hcph_acda.lccm import run_lccm_variant
from hcph_acda.metrics import graph_metrics, perturbation_diagnostics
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


EXPERIMENT_ID = "e4_perturbation"


def _ints(value: object, default: Iterable[int], name: str) -> tuple[int, ...]:
    value = default if value is None else value
    if isinstance(value, (str, bytes)):
        raise ConfigError(f"E4 {name} must be a sequence of integers")
    try:
        result = tuple(sorted({int(item) for item in value}))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"E4 {name} must be a sequence of integers") from exc
    if not result:
        raise ConfigError(f"E4 {name} must not be empty")
    return result


def _floats(value: object, default: Iterable[float], name: str) -> tuple[float, ...]:
    value = default if value is None else value
    if isinstance(value, (str, bytes)):
        raise ConfigError(f"E4 {name} must be a sequence of numbers")
    try:
        result = tuple(sorted({float(item) for item in value}))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"E4 {name} must be a sequence of numbers") from exc
    if not result:
        raise ConfigError(f"E4 {name} must not be empty")
    return result


def _budget(options: dict[str, Any]) -> dict[str, int | float | None]:
    raw = options.get("budget", {})
    if not isinstance(raw, dict):
        raise ConfigError("E4 budget must be a mapping")
    raw_time_limit = raw.get("time_limit_s")
    result: dict[str, int | float | None] = {
        "max_moves": int(raw.get("max_moves", 50)),
        "max_attempts": int(raw.get("max_attempts", 10)),
        "max_candidates_per_round": int(raw.get("max_candidates_per_round", 1000)),
        "time_limit_s": None if raw_time_limit is None else float(raw_time_limit),
    }
    if any(int(result[name]) < 1 for name in ("max_moves", "max_attempts", "max_candidates_per_round")):
        raise ConfigError("E4 budget values must be positive")
    if result["time_limit_s"] is not None and float(result["time_limit_s"]) <= 0:
        raise ConfigError("E4 budget time_limit_s must be positive")
    return result


def _method_name(value: object) -> str:
    method = str(value)
    allowed = {
        "LCCM-full",
        "LCCM-no-orbit",
        "LCCM-random-delete",
        "LCCM-no-reinsert",
    }
    if method not in allowed:
        raise ConfigError(f"E4 method must be one of {sorted(allowed)}")
    return method


def _record(
    *,
    config,
    graph,
    seed: int,
    kind: str,
    parameters: dict[str, Any],
    metrics: dict[str, Any],
    status: RunStatus,
    error: dict[str, Any] | None = None,
) -> RunRecord:
    platform, dependencies = environment_snapshot()
    platform["execution"] = "uv run"
    platform["python_environment"] = ".venv"
    run_id = make_run_id(
        EXPERIMENT_ID,
        config.fingerprint(),
        seed,
        suffix=f"{kind}-q{parameters['q']}-m{parameters['m']}-{parameters['condition_id']}",
    )
    return RunRecord(
        run_id=run_id,
        experiment_id=EXPERIMENT_ID,
        mode=config.mode.value,
        method=str(parameters.get("method", "structural-diagnostics")),
        config_fingerprint=config.fingerprint(),
        graph_fingerprint=graph.fingerprint(),
        seed=seed,
        started_at=utc_now(),
        finished_at=utc_now(),
        platform=platform,
        dependency_versions=dependencies,
        solver_provenance={"backend": "heuristic", "execution_policy": "single_process"},
        data_provenance={
            "graph_family": graph.family,
            "perturbation_kind": kind,
            "base_graph_fingerprint": parameters["base_graph_fingerprint"],
        },
        parameters=parameters,
        status=status,
        metrics=metrics,
        validation={"passed": status in {RunStatus.FEASIBLE, RunStatus.INFEASIBLE}},
        artifact_paths={},
        error=error,
    )


def _read_or_write(record: RunRecord, root: Path) -> tuple[Path, bool]:
    path = root / "raw" / EXPERIMENT_ID / f"{record.run_id}.json"
    if path.exists():
        existing = read_record(path)
        if existing.model_dump(mode="json") != record.model_dump(mode="json"):
            # Timestamps/runtime naturally differ on a rerun; compare the
            # immutable identity and experiment semantics instead.
            for field in ("run_id", "config_fingerprint", "graph_fingerprint", "method", "seed", "parameters"):
                if getattr(existing, field) != getattr(record, field):
                    raise ConfigError(f"existing E4 record conflicts in {field}: {path}")
        return path, True
    return write_record(record, root), False


def _existing_cell(
    config,
    root: Path,
    *,
    q: int,
    m: int,
    seed: int,
    kind: str,
    condition_id: str,
    method: str,
    budget: dict[str, Any],
    condition: dict[str, Any],
    method_seeds: tuple[int, ...],
) -> Path | None:
    """Return a validated existing cell without rerunning its heuristic.


    """
    run_id = make_run_id(
        EXPERIMENT_ID,
        config.fingerprint(),
        seed,
        suffix=f"{kind}-q{q}-m{m}-{condition_id}",
    )
    path = root / "raw" / EXPERIMENT_ID / f"{run_id}.json"
    if not path.exists():
        return None
    existing = read_record(path)
    if existing.run_id != run_id:
        raise ConfigError(f"existing E4 record has unexpected run_id: {path}")
    if existing.experiment_id != EXPERIMENT_ID:
        raise ConfigError(f"existing E4 record conflicts in experiment_id: {path}")
    if existing.config_fingerprint != config.fingerprint():
        raise ConfigError(f"existing E4 record conflicts in config_fingerprint: {path}")
    if existing.seed != seed:
        raise ConfigError(f"existing E4 record conflicts in seed: {path}")
    expected = {
        "q": q,
        "m": m,
        "seed": seed,
        "method": method,
        "condition_id": condition_id,
        "perturbation_kind": kind,
    }
    for key, value in expected.items():
        if existing.parameters.get(key) != value:
            raise ConfigError(f"existing E4 record conflicts in parameters.{key}: {path}")
    for key, value in condition.items():
        observed = existing.parameters.get(key)
        if isinstance(value, float):
            if observed is None or abs(float(observed) - value) > 1e-12:
                raise ConfigError(f"existing E4 record conflicts in parameters.{key}: {path}")
        elif observed != value:
            raise ConfigError(f"existing E4 record conflicts in parameters.{key}: {path}")
    observed_seeds = existing.parameters.get("method_seeds")
    if tuple(int(value) for value in (observed_seeds or ())) != method_seeds:
        raise ConfigError(f"existing E4 record conflicts in parameters.method_seeds: {path}")
    if existing.parameters.get("budget") != budget:
        raise ConfigError(f"existing E4 record conflicts in parameters.budget: {path}")
    if existing.data_provenance.get("perturbation_kind") != kind:
        raise ConfigError(f"existing E4 record conflicts in data_provenance: {path}")
    return path


def _evaluate_one(config, root: Path, *, q: int, m: int, seed: int, kind: str, condition_id: str, **kwargs: Any) -> tuple[Path, bool]:
    base = build_graph(q=q, m=m, k=config.k)
    if kind == "random_transition_deletion":
        graph, perturbation = randomly_delete_transitions(base, probability=float(kwargs["probability"]), seed=seed)
    elif kind == "phase_channel_blacklist":
        graph, perturbation = build_phase_blacklist_graph(
            q=q, m=m, blacklist_size=int(kwargs["blacklist_size"]), seed=seed
        )
    else:
        raise ConfigError(f"unknown E4 perturbation kind: {kind}")
    method = _method_name(kwargs.get("method", "LCCM-full"))
    budget = kwargs.get("budget", {})
    method_seeds = tuple(int(value) for value in kwargs.get("method_seeds", (0,)))
    policies = [
        run_lccm_variant(
            graph,
            seed=method_seed,
            variant=method.removeprefix("LCCM-").lower() if method.startswith("LCCM-") else "full",
            max_moves=int(budget.get("max_moves", 50)),
            max_attempts=int(budget.get("max_attempts", 10)),
            max_candidates_per_round=int(budget.get("max_candidates_per_round", 1000)),
            time_limit_s=(
                None
                if budget.get("time_limit_s") is None
                else float(budget["time_limit_s"])
            ),
        )
        for method_seed in method_seeds
    ]

    def policy_rank(candidate):
        coverage = candidate.metrics.get("coverage")
        orbit_count = candidate.final_orbit_count
        return (
            int(candidate.validation.valid),
            float(coverage) if isinstance(coverage, (int, float)) else -1.0,
            -(int(orbit_count) if orbit_count is not None else 10**9),
            -int(candidate.seed),
        )

    policy = max(policies, key=policy_rank)
    diagnostics = perturbation_diagnostics(
        graph,
        cycle=policy.selected_cycle,
        orbit_count=policy.final_orbit_count,
    )
    cover_metrics = graph_metrics(graph)
    cover_orbits = policy.final_orbit_count
    metrics = {
        **diagnostics,
        **{key: value for key, value in cover_metrics.items() if key not in {"orbit_count", "hall", "largest_scc_ratio"}},
        "coverage": policy.metrics.get("coverage"),
        "weighted_utility": policy.metrics.get("weighted_utility"),
        "runtime_s": sum(candidate.runtime_s for candidate in policies),
        "selected_method_runtime_s": policy.runtime_s,
        "method_seed_candidates": list(method_seeds),
        "selected_method_seed": policy.seed,
        "method_restart_count": len(policies),
        "feasibility": policy.validation.valid,
        "orbit_count": cover_orbits if cover_orbits is not None else diagnostics["orbit_count"],
        "method_status": policy.status,
        "perturbation_manifest": perturbation,
        "method_budget": budget,
    }
    if not diagnostics["has_directed_cycle"]:
        status = RunStatus.INFEASIBLE
    elif policy.validation.valid:
        status = RunStatus.FEASIBLE
    else:
        status = RunStatus.ERROR
    parameters = {
        "q": q,
        "m": m,
        "seed": seed,
        "method": method,
        "condition_id": condition_id,
        "perturbation_kind": kind,
        "base_graph_fingerprint": base.fingerprint(),
        "budget": dict(budget),
        **{key: value for key, value in kwargs.items() if key not in {"method", "budget"}},
    }
    error = None if status is not RunStatus.ERROR else {"kind": "heuristic_error", "message": policy.error or "no legal cycle"}
    return _read_or_write(
        _record(config=config, graph=graph, seed=seed, kind=kind, parameters=parameters, metrics=metrics, status=status, error=error),
        root,
    )


def run_perturbations(
    config_path: str | Path,
    output_root: str | Path | None = None,
    *,
    only_kind: str | None = None,
    blacklist_sizes_filter: Iterable[int] | None = None,
    blacklist_m_filter: Iterable[int] | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    if config.experiment is not ExperimentKind.E4:
        raise ConfigError(f"E4 runner requires experiment={EXPERIMENT_ID}")
    if config.mode not in {ExecutionMode.SMOKE, ExecutionMode.PRODUCTION}:
        raise ConfigError("E4 runner requires mode_b_smoke or mode_b_production")
    options = dict(config.experiment_options)
    method = _method_name(options.get("method", "LCCM-full"))
    method_seeds = _ints(options.get("method_seeds"), (0,), "method_seeds")
    budget = _budget(options)
    deletion = options.get("deletion", {})
    blacklist = options.get("blacklist", {})
    if not isinstance(deletion, dict) or not isinstance(blacklist, dict):
        raise ConfigError("E4 deletion and blacklist options must be mappings")
    deletion_q = _ints(deletion.get("q_values"), (config.q,), "deletion.q_values")
    deletion_m = _ints(deletion.get("m_values"), config.m, "deletion.m_values")
    probabilities = _floats(deletion.get("probabilities"), (0.0,), "deletion.probabilities")
    blacklist_q = int(blacklist.get("q", config.q))
    if blacklist_q < 3:
        raise ConfigError("E4 blacklist.q must be at least 3")
    blacklist_m = _ints(blacklist.get("m_values"), config.m, "blacklist.m_values")
    blacklist_sizes = _ints(blacklist.get("sizes"), (0,), "blacklist.sizes")
    if only_kind not in {None, "random_transition_deletion", "phase_channel_blacklist"}:
        raise ConfigError(
            "E4 only_kind must be random_transition_deletion or phase_channel_blacklist"
        )
    if blacklist_sizes_filter is not None:
        selected_sizes = _ints(blacklist_sizes_filter, (), "blacklist_sizes_filter")
        if not set(selected_sizes).issubset(set(blacklist_sizes)):
            raise ConfigError(
                "E4 blacklist_sizes_filter must be a subset of blacklist.sizes"
            )
        blacklist_sizes = selected_sizes
    if blacklist_m_filter is not None:
        selected_m = _ints(blacklist_m_filter, (), "blacklist_m_filter")
        if not set(selected_m).issubset(set(blacklist_m)):
            raise ConfigError(
                "E4 blacklist_m_filter must be a subset of blacklist.m_values"
            )
        blacklist_m = selected_m
    seeds = _ints(options.get("seeds"), config.seeds, "seeds")
    if not set(seeds).issubset(set(config.seeds)):
        raise ConfigError("E4 seeds must be a subset of the configured seed matrix")
    if not set(deletion_m).issubset(set(config.m)) or not set(blacklist_m).issubset(set(config.m)):
        raise ConfigError("E4 m values must be subsets of the configured m matrix")
    if any(q < 3 for q in deletion_q):
        raise ConfigError("E4 deletion q values must be at least 3")
    if any(probability != probability or probability in (float("inf"), float("-inf")) for probability in probabilities):
        raise ConfigError("E4 deletion probabilities must be finite")
    if any(size < 0 or size >= blacklist_q for size in blacklist_sizes):
        raise ConfigError(f"E4 blacklist sizes must be in [0,{blacklist_q - 1}]")
    root = Path(output_root or config.output_root)
    records: list[str] = []
    expected: list[str] = []
    statuses: dict[str, int] = {}
    executed = reused = 0
    cells: list[tuple[str, int, int, int, str, dict[str, Any]]] = []
    if only_kind != "phase_channel_blacklist":
        for q in deletion_q:
            for m in deletion_m:
                for probability in probabilities:
                    for seed in seeds:
                        cells.append(("random_transition_deletion", q, m, seed, f"p{probability:g}", {"probability": probability, "method_seeds": list(method_seeds)}))
    if only_kind != "random_transition_deletion":
        for m in blacklist_m:
            for blacklist_size in blacklist_sizes:
                for seed in seeds:
                    cells.append(("phase_channel_blacklist", blacklist_q, m, seed, f"b{blacklist_size}", {"blacklist_size": blacklist_size, "method_seeds": list(method_seeds)}))
    for kind, q, m, seed, condition_id, kwargs in cells:
        condition = {
            key: value
            for key, value in kwargs.items()
            if key not in {"method_seeds"}
        }
        existing = _existing_cell(
            config,
            root,
            q=q,
            m=m,
            seed=seed,
            kind=kind,
            condition_id=condition_id,
            method=method,
            budget=budget,
            condition=condition,
            method_seeds=method_seeds,
        )
        if existing is not None:
            record = read_record(existing)
            expected.append(record.run_id)
            records.append(str(existing))
            statuses[record.status.value] = statuses.get(record.status.value, 0) + 1
            reused += 1
            continue
        path, was_reused = _evaluate_one(
            config, root, q=q, m=m, seed=seed, kind=kind, condition_id=condition_id,
            method=method, budget=budget, **kwargs
        )
        record = read_record(path)
        expected.append(record.run_id)
        records.append(str(path))
        statuses[record.status.value] = statuses.get(record.status.value, 0) + 1
        if was_reused:
            reused += 1
        else:
            executed += 1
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
    return {
        "experiment": EXPERIMENT_ID,
        "status": "complete" if len(records) == len(expected) else "incomplete",
        "records": records,
        "manifest": str(manifest_path),
        "statuses": statuses,
        "expected_cells": len(expected),
        "executed_cells": executed,
        "reused_cells": reused,
        "only_kind": only_kind,
        "blacklist_sizes_filter": None if blacklist_sizes_filter is None else list(blacklist_sizes),
        "blacklist_m_filter": None if blacklist_m_filter is None else list(blacklist_m),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run serial E4 perturbation diagnostics")
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--only-kind",
        choices=("random_transition_deletion", "phase_channel_blacklist"),
        default=None,
        help="run only one perturbation family without changing the config fingerprint",
    )
    parser.add_argument(
        "--blacklist-sizes",
        default=None,
        help="comma-separated blacklist sizes to run (a runtime filter; YAML is unchanged)",
    )
    parser.add_argument(
        "--blacklist-m-values",
        default=None,
        help="comma-separated blacklist m values to run (a runtime filter; YAML is unchanged)",
    )
    args = parser.parse_args()
    def parse_filter(raw: str | None, name: str) -> tuple[int, ...] | None:
        if raw is None:
            return None
        try:
            values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
        except ValueError as exc:
            parser.error(f"{name} must be comma-separated integers")
        if not values:
            parser.error(f"{name} must not be empty")
        return values
    blacklist_sizes_filter = parse_filter(args.blacklist_sizes, "--blacklist-sizes")
    blacklist_m_filter = parse_filter(args.blacklist_m_values, "--blacklist-m-values")
    try:
        result = run_perturbations(
            args.config,
            args.output_root,
            only_kind=args.only_kind,
            blacklist_sizes_filter=blacklist_sizes_filter,
            blacklist_m_filter=blacklist_m_filter,
        )
    except (ConfigError, GraphError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
