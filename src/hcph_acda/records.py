"""Append-only raw run records and manifests.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import __version__
from .solver_evidence import validate_solver_claim


class RunStatus(StrEnum):
    STARTED = "started"
    OPTIMAL = "optimal"
    FEASIBLE = "feasible"
    TIMEOUT = "timeout"
    INFEASIBLE = "infeasible"
    ERROR = "error"
    BLOCKED = "blocked"
    DEFERRED = "deferred"


class ValidationSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    passed: bool = True
    errors: tuple[str, ...] = ()


class RunRecord(BaseModel):
    """Schema for one immutable raw execution record."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    mode: str = Field(min_length=1)
    method: str = Field(min_length=1)
    config_fingerprint: str = Field(min_length=1)
    graph_fingerprint: str | None = None
    seed: int | None = Field(default=None, ge=0)
    started_at: str
    finished_at: str | None = None
    platform: dict[str, str]
    dependency_versions: dict[str, str]
    solver_provenance: dict[str, Any] = Field(default_factory=dict)
    data_provenance: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    status: RunStatus
    metrics: dict[str, Any] = Field(default_factory=dict)
    incumbent_trace: dict[str, Any] | None = None
    validation: ValidationSummary = Field(default_factory=ValidationSummary)
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    error: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_status_fields(self) -> "RunRecord":
        if self.parameters.get("record_incumbent_trace") is True and self.incumbent_trace is None:
            raise ValueError("record requires an incumbent trace; legacy data cannot be substituted")
        if self.incumbent_trace is not None:
            from .anytime import validate_incumbent_trace

            trace = self.incumbent_trace
            validate_incumbent_trace(trace)
            if trace["graph_fingerprint"] != self.graph_fingerprint:
                raise ValueError("incumbent trace graph differs from record graph")
            for coordinate in ("q", "m"):
                if coordinate in self.parameters and self.parameters[coordinate] != trace[coordinate]:
                    raise ValueError(f"incumbent trace {coordinate} differs from record parameters")
            if trace["returned_cycle_length"] != self.metrics.get("cardinality"):
                raise ValueError("incumbent trace returned cycle differs from record cardinality")
            if trace["returned_cycle_digest_sha256"] != self.metrics.get("cycle_digest_sha256"):
                raise ValueError("incumbent trace returned digest differs from record cycle")
            if trace["started_at_utc"] != self.started_at or trace["finished_at_utc"] != self.finished_at:
                raise ValueError("incumbent trace timestamps differ from record timestamps")
        if self.status in {RunStatus.OPTIMAL, RunStatus.FEASIBLE} and not self.validation.passed:
            raise ValueError("successful statuses require passed validation")
        if self.status in {RunStatus.ERROR, RunStatus.BLOCKED} and self.error is None:
            raise ValueError(f"status={self.status.value} requires an error/blocked reason")
        if self.status is RunStatus.OPTIMAL and self.metrics.get("certified") is not True:
            raise ValueError("optimal status requires metrics.certified=true")
        if self.status is not RunStatus.OPTIMAL and self.metrics.get("certified") is True:
            raise ValueError("only optimal status may have metrics.certified=true")
        validate_solver_claim(
            status=self.status.value,
            certified=self.metrics.get("certified") is True,
            provenance=self.solver_provenance,
            incumbent=self.metrics.get(
                "best_feasible_L", self.metrics.get("objective_value", self.metrics.get("objective"))
            ),
            best_bound=self.metrics.get("best_bound"),
            gap=self.metrics.get("final_gap", self.metrics.get("optimality_gap")),
        )
        if self.status in {RunStatus.OPTIMAL, RunStatus.FEASIBLE, RunStatus.TIMEOUT, RunStatus.INFEASIBLE}:
            solver_status = self.metrics.get("solver_status")
            if solver_status is not None and solver_status != self.status.value:
                raise ValueError("solver_status contradicts the run status")
            solver_certified = self.metrics.get("solver_certified")
            if solver_certified is not None and solver_certified != (self.status is RunStatus.OPTIMAL):
                raise ValueError("solver_certified contradicts the run status")
        return self

    def as_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=2, ensure_ascii=True) + "\n"


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    manifest_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    created_at: str
    config_fingerprint: str
    expected_run_ids: tuple[str, ...] = ()
    records: tuple[str, ...] = ()
    statuses: dict[str, int] = Field(default_factory=dict)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def environment_snapshot() -> tuple[dict[str, str], dict[str, str]]:
    """Capture only deterministic, non-secret environment provenance."""
    platform_info = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "interpreter": str(Path(sys.executable).resolve()),
    }
    dependencies: dict[str, str] = {"hcph_acda": __version__}
    for module_name, import_name in (("numpy", "numpy"), ("scipy", "scipy"), ("networkx", "networkx"), ("pydantic", "pydantic"), ("yaml", "yaml")):
        try:
            module = __import__(import_name)
            dependencies[module_name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            dependencies[module_name] = "not_installed"
    return platform_info, dependencies


def make_run_id(experiment_id: str, config_fingerprint: str, seed: int | None, suffix: str | None = None) -> str:
    """Create a stable-readable ID with an explicit uniqueness suffix."""
    seed_part = "none" if seed is None else str(seed)
    digest = hashlib.sha256(f"{experiment_id}|{config_fingerprint}|{seed_part}".encode()).hexdigest()[:12]
    return f"{experiment_id}-{seed_part}-{digest}-{suffix or uuid4().hex[:8]}"


def _atomic_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def write_record(record: RunRecord, output_root: str | Path) -> Path:
    """Write one record atomically and reject accidental overwrites."""
    root = Path(output_root)
    path = root / "raw" / record.experiment_id / f"{record.run_id}.json"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing run record: {path}")
    _atomic_write(path, record.as_json())
    return path


def write_manifest(manifest: RunManifest, output_root: str | Path) -> Path:
    root = Path(output_root)
    path = root / "manifests" / f"{manifest.experiment_id}-{manifest.manifest_id}.json"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing manifest: {path}")
    _atomic_write(path, json.dumps(manifest.model_dump(mode="json"), sort_keys=True, indent=2) + "\n")
    return path


def read_record(path: str | Path) -> RunRecord:
    return RunRecord.model_validate_json(Path(path).read_text(encoding="utf-8"))


def build_fixture_record(
    *,
    experiment_id: str,
    mode: str,
    method: str,
    config_fingerprint: str,
    seed: int | None,
    status: RunStatus,
    metrics: Mapping[str, Any] | None = None,
    graph_fingerprint: str | None = None,
    error: Mapping[str, Any] | None = None,
) -> RunRecord:
    platform_info, dependencies = environment_snapshot()
    certified = bool((metrics or {}).get("certified", False))
    data = dict(metrics or {})
    data.setdefault("certified", certified)
    return RunRecord(
        run_id=make_run_id(experiment_id, config_fingerprint, seed),
        experiment_id=experiment_id,
        mode=mode,
        method=method,
        config_fingerprint=config_fingerprint,
        graph_fingerprint=graph_fingerprint,
        seed=seed,
        started_at=utc_now(),
        finished_at=utc_now(),
        platform=platform_info,
        dependency_versions=dependencies,
        status=status,
        metrics=data,
        error=dict(error) if error is not None else None,
    )
