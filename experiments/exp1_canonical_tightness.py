"""E1 canonical circumference pilot runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from hcph_acda.config import ConfigError, ExecutionMode, SolverSettings, load_config
from hcph_acda.cycles import cycle_digest_sha256, cycle_from_payload, cycle_to_payload, validate_cycle
from hcph_acda.exact_milp import SolveResult, SolveStatus, solve_longest_cycle
from hcph_acda.graph import build_graph_from_config
from hcph_acda.records import (
    RunManifest,
    RunStatus,
    RunRecord,
    make_run_id,
    read_record,
    utc_now,
    write_manifest,
    write_record,
)
from hcph_acda.solver_backends import capability_report_dict


def _record_for_result(
    config,
    graph,
    m: int,
    result: SolveResult,
    run_id: str,
    solver: SolverSettings | None = None,
) -> RunRecord:
    active_solver = solver or config.solver
    status_map = {
        SolveStatus.OPTIMAL: RunStatus.OPTIMAL,
        SolveStatus.FEASIBLE: RunStatus.FEASIBLE,
        SolveStatus.TIMEOUT: RunStatus.TIMEOUT,
        SolveStatus.INFEASIBLE: RunStatus.INFEASIBLE,
        SolveStatus.ERROR: RunStatus.ERROR,
        SolveStatus.BLOCKED: RunStatus.BLOCKED,
    }
    selected = result.selected_cycle
    objective = result.objective_value
    metrics: dict[str, Any] = {
        "m": m,
        "num_vertices": len(graph.vertices()),
        "num_edges": len(graph.edges()),
        "best_feasible_L": objective,
        "certified_L": objective if result.certified else None,
        "L_over_m": objective / m if result.certified and objective is not None else None,
        "coverage": objective / len(graph.vertices()) if objective is not None else None,
        "runtime_s": result.runtime_s,
        "bb_nodes": result.node_count,
        "final_gap": result.optimality_gap,
        "best_bound": result.best_bound,
        "certified": result.certified,
        "cycle_cardinality": len(selected) if selected is not None else None,
        "cycle_validation_passed": result.validation.valid,
        # Keep the actual incumbent available for deterministic replay and
        # figure generation.  ``None`` is retained for cells without a cycle.
        "selected_cycle": cycle_to_payload(selected),
        "cycle_digest_sha256": cycle_digest_sha256(selected),
        "cycle_storage": "metrics.selected_cycle",
        "reference_10m": 10 * m,
        "reference_11m_prior": 11 * m,
        "reference_status": "reference_only",
        "root_strategy": result.root_strategy,
        "time_to_first_feasible_s": result.time_to_first_feasible_s,
        "time_to_best_s": result.time_to_best_s,
        "solver_message": result.message,
    }
    error = None
    if result.status in {SolveStatus.ERROR, SolveStatus.BLOCKED}:
        error = {"kind": result.status.value, "message": result.message}
    return RunRecord(
        run_id=run_id,
        experiment_id="e1_canonical_tightness",
        mode=config.mode.value,
        method=f"exact-milp-{result.backend}",
        config_fingerprint=config.fingerprint(),
        graph_fingerprint=graph.fingerprint(),
        seed=config.seeds[0],
        started_at=utc_now(),
        finished_at=utc_now(),
        platform={"execution": "uv run", "python_environment": ".venv"},
        dependency_versions={item["name"]: item["version"] for item in capability_report_dict()},
        solver_provenance={
            "backend": result.backend,
            "backend_version": result.backend_version,
            "execution_policy": "serial" if result.backend == "gurobi" else "backend_default",
            "threads": 1 if result.backend == "gurobi" else active_solver.threads,
            "concurrent_mip": 1 if result.backend == "gurobi" else "not_applicable",
            "time_limit_s": active_solver.time_limit_s,
            "mip_gap": active_solver.mip_gap,
            "presolve": active_solver.presolve,
            "random_seed": active_solver.random_seed,
            "model_stats": result.model_stats.__dict__ if hasattr(result.model_stats, "__dict__") else {
                name: getattr(result.model_stats, name) for name in result.model_stats.__slots__
            },
            "root_results": list(result.root_results),
        },
        data_provenance={
            "graph_family": graph.family,
            "cycle_provenance": "solver_decoded_incumbent",
        },
        parameters={
            "q": config.q,
            "k": config.k,
            "m": m,
            "objective": config.objective.model_dump(mode="json"),
            "profile_name": config.profile_name,
            "solver_backend": active_solver.backend,
            "solver_time_limit_s": active_solver.time_limit_s,
            "solver_mip_gap": active_solver.mip_gap,
            "solver_threads": 1 if result.backend == "gurobi" else active_solver.threads,
            "solver_concurrent_mip": 1 if result.backend == "gurobi" else None,
            "solver_presolve": active_solver.presolve,
            "solver_random_seed": active_solver.random_seed,
        },
        status=status_map[result.status],
        metrics=metrics,
        validation={"passed": result.validation.valid, "errors": result.validation.errors},
        artifact_paths={},
        error=error,
    )


def _validate_record_cycle(record: RunRecord, graph) -> None:
    """Replay-check a serialized cycle when a record contains one.

    Historical E1 records predate cycle storage and are deliberately accepted
    without this field.  New records are checked against both the digest and
    the graph so an artifact cannot silently drift from its source run.
    """
    payload = record.metrics.get("selected_cycle")
    if payload is None:
        return
    try:
        cycle = cycle_from_payload(payload)
    except ValueError as exc:
        raise ConfigError(f"existing E1 record has an invalid serialized cycle: {record.run_id}") from exc
    expected_digest = cycle_digest_sha256(cycle)
    recorded_digest = record.metrics.get("cycle_digest_sha256")
    if recorded_digest != expected_digest:
        raise ConfigError(f"existing E1 record has a cycle digest mismatch: {record.run_id}")
    report = validate_cycle(graph, cycle or ())
    if bool(record.metrics.get("cycle_validation_passed")) != report.valid:
        raise ConfigError(f"existing E1 record has a cycle validation mismatch: {record.run_id}")
    if report.valid != bool(record.validation.passed):
        raise ConfigError(f"existing E1 record disagrees with its validation summary: {record.run_id}")


def _run_matrix(
    config_path: str | Path,
    output_root: str | Path | None = None,
    *,
    m_values: tuple[int, ...] | None = None,
    time_limit_s: float | None = None,
    expected_mode: ExecutionMode,
) -> dict[str, Any]:
    """Run one E1 matrix in deterministic, strictly serial cell order."""
    config = load_config(config_path)
    if config.mode is not expected_mode:
        raise ConfigError(f"E1 runner requires {expected_mode.value}")
    if config.experiment.value != "e1_canonical_tightness":
        raise ConfigError("E1 runner requires experiment=e1_canonical_tightness")
    if m_values is not None:
        if not m_values or not set(m_values).issubset(set(config.m)):
            raise ConfigError("m_values must be a non-empty subset of the configured matrix")
        if len(set(m_values)) != len(m_values):
            raise ConfigError("m_values must not contain duplicates")
        run_m = tuple(sorted(m_values))
    else:
        run_m = config.m
    solver = (
        config.solver.model_copy(update={"time_limit_s": time_limit_s})
        if time_limit_s is not None
        else config.solver
    )
    root = Path(output_root or config.output_root)
    record_by_m: dict[int, tuple[Path, RunRecord]] = {}
    summaries: list[dict[str, Any]] = []
    for m in run_m:
        graph = build_graph_from_config(config, m)
        run_id = make_run_id("e1_canonical_tightness", config.fingerprint(), config.seeds[0], suffix=f"m{m}")
        record_path = root / "raw" / "e1_canonical_tightness" / f"{run_id}.json"
        if record_path.exists():
            # A restarted matrix reuses an immutable completed cell. It does
            # not rerun or overwrite a prior solver result.
            record = read_record(record_path)
            if record.config_fingerprint != config.fingerprint() or record.mode != config.mode.value:
                raise ConfigError(f"existing record does not match the active config: {record_path}")
            if record.graph_fingerprint != graph.fingerprint():
                raise ConfigError(f"existing record does not match the active graph: {record_path}")
            _validate_record_cycle(record, graph)
            recorded_limit = record.solver_provenance.get("time_limit_s")
            if recorded_limit is not None and float(recorded_limit) != float(solver.time_limit_s):
                raise ConfigError(f"existing record has a different solver time limit: {record_path}")
            path = record_path
        else:
            result = solve_longest_cycle(
                graph,
                objective=config.objective,
                formulation="generic",
                solver_profile=solver,
                mode=config.mode,
                root_strategy="canonical_vertex_transitive" if graph.is_unrestricted_canonical() else "all",
            )
            record = _record_for_result(config, graph, m, result, run_id, solver)
            path = write_record(record, root)
        record_by_m[m] = (path, record)
        summaries.append(
            {
                "m": m,
                "run_id": run_id,
                "status": record.status.value,
                "best_feasible_L": record.metrics["best_feasible_L"],
                "certified_L": record.metrics["certified_L"],
                "coverage": record.metrics["coverage"],
                "runtime_s": record.metrics["runtime_s"],
                "certified": record.metrics["certified"],
            }
        )

    # Include previously completed cells in the completeness manifest without
    # rerunning them. Missing cells remain represented by expected_run_ids.
    for m in config.m:
        if m in record_by_m:
            continue
        graph = build_graph_from_config(config, m)
        run_id = make_run_id("e1_canonical_tightness", config.fingerprint(), config.seeds[0], suffix=f"m{m}")
        record_path = root / "raw" / "e1_canonical_tightness" / f"{run_id}.json"
        if not record_path.exists():
            continue
        record = read_record(record_path)
        if record.config_fingerprint != config.fingerprint() or record.mode != config.mode.value:
            raise ConfigError(f"existing record does not match the active config: {record_path}")
        if record.graph_fingerprint != graph.fingerprint():
            raise ConfigError(f"existing record does not match the active graph: {record_path}")
        _validate_record_cycle(record, graph)
        record_by_m[m] = (record_path, record)

    written: list[str] = []
    statuses: dict[str, int] = {}
    for m in config.m:
        if m not in record_by_m:
            continue
        path, record = record_by_m[m]
        written.append(str(path))
        statuses[record.status.value] = statuses.get(record.status.value, 0) + 1

    expected = [
        make_run_id("e1_canonical_tightness", config.fingerprint(), config.seeds[0], suffix=f"m{m}")
        for m in config.m
    ]
    manifest = RunManifest(
        manifest_id=(
            f"{config.mode.value}-{config.fingerprint()[:12]}-"
            f"{uuid4().hex[:8]}"
        ),
        experiment_id="e1_canonical_tightness",
        created_at=utc_now(),
        config_fingerprint=config.fingerprint(),
        expected_run_ids=tuple(expected),
        records=tuple(written),
        statuses=statuses,
    )
    manifest_path = write_manifest(manifest, root)
    return {
        "experiment": "e1_canonical_tightness",
        "mode": config.mode.value,
        "manifest": str(manifest_path),
        "records": written,
        "summaries": summaries,
    }


def run_pilot(
    config_path: str | Path,
    output_root: str | Path | None = None,
    *,
    m_values: tuple[int, ...] | None = None,
    time_limit_s: float | None = None,
) -> dict[str, Any]:
    """Run the registered cut-free E1 pilot."""
    return _run_matrix(
        config_path,
        output_root,
        m_values=m_values,
        time_limit_s=time_limit_s,
        expected_mode=ExecutionMode.PILOT,
    )


def run_production(
    config_path: str | Path,
    output_root: str | Path | None = None,
    *,
    m_values: tuple[int, ...] | None = None,
    time_limit_s: float | None = None,
) -> dict[str, Any]:
    """Run the registered E1 production matrix in serial cell order."""
    return _run_matrix(
        config_path,
        output_root,
        m_values=m_values,
        time_limit_s=time_limit_s,
        expected_mode=ExecutionMode.PRODUCTION,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the serial E1 canonical matrix")
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--m-values", type=str, default=None, help="comma-separated subset of configured m values")
    parser.add_argument("--time-limit-s", type=float, default=None)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        m_values = None
        if args.m_values is not None:
            try:
                m_values = tuple(int(item.strip()) for item in args.m_values.split(",") if item.strip())
            except ValueError as exc:
                raise ConfigError("--m-values must be a comma-separated list of integers") from exc
        runner = run_pilot if config.mode is ExecutionMode.PILOT else run_production
        result = runner(args.config, args.output_root, m_values=m_values, time_limit_s=args.time_limit_s)
    except (ConfigError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
