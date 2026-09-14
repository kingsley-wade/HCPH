"""E2 controlled generic versus layer-aware MILP comparison."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from hcph_acda.config import ConfigError, ExecutionMode, ExperimentKind, SolverSettings, load_config
from hcph_acda.exact_milp import SolveResult, SolveStatus, solve_longest_cycle
from hcph_acda.graph import StateGraph, build_graph_from_config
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


EXPERIMENT_ID = "e2_solver_comparison"
E2_M_VALUES = (4, 8, 12, 16, 24, 32, 48, 64)


@dataclass(frozen=True, slots=True)
class E2Variant:
    name: str
    formulation: Literal["generic", "layer-aware"]


def configured_variants() -> tuple[E2Variant, ...]:
    return (
        E2Variant("generic", "generic"),
        E2Variant("layer-aware", "layer-aware"),
    )


def _model_stats(result: SolveResult) -> dict[str, Any]:
    return {name: getattr(result.model_stats, name) for name in result.model_stats.__slots__}


def _status_for_result(result: SolveResult) -> RunStatus:
    return {
        SolveStatus.OPTIMAL: RunStatus.OPTIMAL,
        SolveStatus.FEASIBLE: RunStatus.FEASIBLE,
        SolveStatus.TIMEOUT: RunStatus.TIMEOUT,
        SolveStatus.INFEASIBLE: RunStatus.INFEASIBLE,
        SolveStatus.ERROR: RunStatus.ERROR,
        SolveStatus.BLOCKED: RunStatus.BLOCKED,
    }[result.status]


def _record_for_result(
    *,
    config,
    graph: StateGraph,
    m: int,
    variant: E2Variant,
    solver: SolverSettings,
    result: SolveResult,
    run_id: str,
    started_at: str,
    finished_at: str,
) -> RunRecord:
    platform_info, dependencies = environment_snapshot()
    platform_info["execution"] = "uv run"
    platform_info["python_environment"] = ".venv"
    stats = _model_stats(result)
    root_bound_status = "available" if result.root_lp_bound is not None else "not_available"
    metrics: dict[str, Any] = {
        "m": m,
        "num_vertices": len(graph.vertices()),
        "num_edges": len(graph.edges()),
        "variant": variant.name,
        "formulation": variant.formulation,
        "best_feasible_L": result.objective_value,
        "best_bound": result.best_bound,
        "final_gap": result.optimality_gap,
        "runtime_s": result.runtime_s,
        "bb_nodes": result.node_count,
        "time_to_first_feasible_s": result.time_to_first_feasible_s,
        "time_to_best_s": result.time_to_best_s,
        "root_lp_bound": result.root_lp_bound,
        "root_lp_bound_status": root_bound_status,
        "certified": result.certified,
        "cycle_validation_passed": result.validation.valid,
        "model_stats": stats,
        "solver_message": result.message,
    }
    error = None
    if result.status in {SolveStatus.ERROR, SolveStatus.BLOCKED}:
        error = {"kind": result.status.value, "message": result.message}
    return RunRecord(
        run_id=run_id,
        experiment_id=EXPERIMENT_ID,
        mode=config.mode.value,
        method=f"exact-milp-{result.backend}-{variant.name}",
        config_fingerprint=config.fingerprint(),
        graph_fingerprint=graph.fingerprint(),
        seed=config.seeds[0],
        started_at=started_at,
        finished_at=finished_at,
        platform=platform_info,
        dependency_versions=dependencies,
        solver_provenance={
            "backend": result.backend,
            "backend_version": result.backend_version,
            "execution_policy": "serial" if result.backend == "gurobi" else "backend_default",
            "threads": 1 if result.backend == "gurobi" else solver.threads,
            "concurrent_mip": 1 if result.backend == "gurobi" else "not_applicable",
            "time_limit_s": solver.time_limit_s,
            "mip_gap": solver.mip_gap,
            "presolve": solver.presolve,
            "random_seed": solver.random_seed,
            "root_strategy": result.root_strategy,
            "root_results": list(result.root_results),
            "model_stats": stats,
        },
        data_provenance={"graph_family": graph.family},
        parameters={
            "q": config.q,
            "k": config.k,
            "m": m,
            "variant": variant.name,
            "formulation": variant.formulation,
            "objective": config.objective.model_dump(mode="json"),
            "profile_name": config.profile_name,
            "solver_backend": solver.backend,
            "solver_time_limit_s": solver.time_limit_s,
            "solver_mip_gap": solver.mip_gap,
            "solver_threads": 1 if result.backend == "gurobi" else solver.threads,
            "solver_concurrent_mip": 1 if result.backend == "gurobi" else None,
            "solver_presolve": solver.presolve,
            "solver_random_seed": solver.random_seed,
        },
        status=_status_for_result(result),
        metrics=metrics,
        validation={"passed": result.validation.valid, "errors": result.validation.errors},
        artifact_paths={},
        error=error,
    )


def _validate_existing_record(
    record: RunRecord,
    *,
    config_fingerprint: str,
    graph_fingerprint: str,
    variant: E2Variant,
    solver: SolverSettings,
) -> None:
    if record.config_fingerprint != config_fingerprint:
        raise ConfigError("existing E2 record has a different config fingerprint")
    if record.graph_fingerprint != graph_fingerprint:
        raise ConfigError("existing E2 record has a different graph fingerprint")
    if record.parameters.get("variant") != variant.name:
        raise ConfigError("existing E2 record has a different formulation variant")

    # Resume is valid only for an identical solver contract.  In particular,
    # accepting a HiGHS record while a Gurobi profile is requested would make a
    # paired comparison silently mix backends.
    expected_backend = (
        "gurobi" if solver.backend == "gurobi" else "scipy-highs"
        if solver.backend in {"highs", "scipy", "scipy-highs"}
        else solver.backend
    )
    provenance = record.solver_provenance
    if provenance.get("backend") != expected_backend:
        raise ConfigError("existing E2 record has a different solver backend")
    expected_threads = 1 if expected_backend == "gurobi" else solver.threads
    if provenance.get("threads") != expected_threads:
        raise ConfigError("existing E2 record has different solver threads")
    expected_concurrent_mip: object = 1 if expected_backend == "gurobi" else "not_applicable"
    if provenance.get("concurrent_mip") != expected_concurrent_mip:
        raise ConfigError("existing E2 record has a different solver ConcurrentMIP setting")

    numeric_settings = (
        ("time_limit_s", solver.time_limit_s, "solver time limit"),
        ("mip_gap", solver.mip_gap, "solver MIP gap"),
    )
    for field, expected, label in numeric_settings:
        try:
            actual = float(provenance[field])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"existing E2 record has an invalid {label}") from exc
        if actual != float(expected):
            raise ConfigError(f"existing E2 record has a different {label}")
    for field, expected, label in (
        ("presolve", solver.presolve, "solver presolve setting"),
        ("random_seed", solver.random_seed, "solver random seed"),
    ):
        if provenance.get(field) != expected:
            raise ConfigError(f"existing E2 record has a different {label}")


def run_comparison(
    config_path: str | Path,
    output_root: str | Path | None = None,
    *,
    m_values: tuple[int, ...] | None = None,
    time_limit_s: float | None = None,
) -> dict[str, Any]:
    """Run matched E2 cells in deterministic serial order."""
    config = load_config(config_path)
    if config.experiment is not ExperimentKind.E2:
        raise ConfigError(f"E2 runner requires experiment={EXPERIMENT_ID}")
    if config.mode not in {ExecutionMode.SMOKE, ExecutionMode.PRODUCTION}:
        raise ConfigError("E2 runner requires mode_b_smoke or mode_b_production")
    if config.mode is ExecutionMode.PRODUCTION:
        if config.q != 4 or config.k != 2 or config.m != E2_M_VALUES:
            raise ConfigError(f"E2 production requires q=4,k=2,m={E2_M_VALUES}")
        if config.solver.backend != "gurobi":
            raise ConfigError("E2 production requires the declared Gurobi backend")
    run_m = config.m if m_values is None else tuple(sorted(m_values))
    if not run_m or len(set(run_m)) != len(run_m) or not set(run_m).issubset(set(config.m)):
        raise ConfigError("m_values must be a unique non-empty subset of the configured E2 matrix")
    solver = (
        config.solver.model_copy(update={"time_limit_s": time_limit_s})
        if time_limit_s is not None
        else config.solver
    )
    variants = configured_variants()
    root = Path(output_root or config.output_root)
    records_by_key: dict[tuple[int, str], tuple[Path, RunRecord]] = {}
    summaries: list[dict[str, Any]] = []

    # Gurobi is invoked synchronously, one cell at a time. The backend lock is
    # a second guard against accidental cross-process concurrency.
    for m in run_m:
        graph = build_graph_from_config(config, m)
        for variant in variants:
            run_id = make_run_id(EXPERIMENT_ID, config.fingerprint(), config.seeds[0], f"m{m}-{variant.name}")
            record_path = root / "raw" / EXPERIMENT_ID / f"{run_id}.json"
            if record_path.exists():
                record = read_record(record_path)
                _validate_existing_record(
                    record,
                    config_fingerprint=config.fingerprint(),
                    graph_fingerprint=graph.fingerprint(),
                    variant=variant,
                    solver=solver,
                )
                path = record_path
            else:
                started_at = utc_now()
                result = solve_longest_cycle(
                    graph,
                    objective=config.objective,
                    formulation=variant.formulation,
                    solver_profile=solver,
                    root_strategy="canonical_vertex_transitive",
                )
                record = _record_for_result(
                    config=config,
                    graph=graph,
                    m=m,
                    variant=variant,
                    solver=solver,
                    result=result,
                    run_id=run_id,
                    started_at=started_at,
                    finished_at=utc_now(),
                )
                path = write_record(record, root)
            records_by_key[(m, variant.name)] = (path, record)
            summaries.append(
                {
                    "m": m,
                    "variant": variant.name,
                    "run_id": run_id,
                    "status": record.status.value,
                    "best_feasible_L": record.metrics.get("best_feasible_L"),
                    "best_bound": record.metrics.get("best_bound"),
                    "runtime_s": record.metrics.get("runtime_s"),
                    "bb_nodes": record.metrics.get("bb_nodes"),
                    "final_gap": record.metrics.get("final_gap"),
                    "certified": record.metrics.get("certified"),
                }
            )

    for m in config.m:
        graph = build_graph_from_config(config, m)
        for variant in variants:
            key = (m, variant.name)
            if key in records_by_key:
                continue
            run_id = make_run_id(EXPERIMENT_ID, config.fingerprint(), config.seeds[0], f"m{m}-{variant.name}")
            path = root / "raw" / EXPERIMENT_ID / f"{run_id}.json"
            if path.exists():
                record = read_record(path)
                _validate_existing_record(
                    record,
                    config_fingerprint=config.fingerprint(),
                    graph_fingerprint=graph.fingerprint(),
                    variant=variant,
                    solver=solver,
                )
                records_by_key[key] = (path, record)

    expected = tuple(
        make_run_id(EXPERIMENT_ID, config.fingerprint(), config.seeds[0], f"m{m}-{variant.name}")
        for m in config.m
        for variant in variants
    )
    written: list[str] = []
    statuses: dict[str, int] = {}
    for m in config.m:
        for variant in variants:
            item = records_by_key.get((m, variant.name))
            if item is None:
                continue
            path, record = item
            written.append(str(path))
            statuses[record.status.value] = statuses.get(record.status.value, 0) + 1
    manifest = RunManifest(
        manifest_id=f"{config.mode.value}-{config.fingerprint()[:12]}-{uuid4().hex[:8]}",
        experiment_id=EXPERIMENT_ID,
        created_at=utc_now(),
        config_fingerprint=config.fingerprint(),
        expected_run_ids=expected,
        records=tuple(written),
        statuses=statuses,
    )
    manifest_path = write_manifest(manifest, root)
    return {
        "experiment": EXPERIMENT_ID,
        "mode": config.mode.value,
        "execution_policy": "serial",
        "variants": [variant.name for variant in variants],
        "manifest": str(manifest_path),
        "records": written,
        "summaries": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the serial E2 formulation comparison")
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--m-values", type=str, default=None)
    parser.add_argument("--time-limit-s", type=float, default=None)
    args = parser.parse_args()
    try:
        m_values = None
        if args.m_values is not None:
            m_values = tuple(int(item.strip()) for item in args.m_values.split(",") if item.strip())
        result = run_comparison(
            args.config,
            args.output_root,
            m_values=m_values,
            time_limit_s=args.time_limit_s,
        )
    except (ConfigError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
