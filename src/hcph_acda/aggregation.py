"""Validation and descriptive aggregation for immutable run records.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Sequence

from .records import RunRecord, RunStatus, read_record


class AggregationError(ValueError):
    """Raised when raw records cannot be combined without changing meaning."""


def _as_paths(paths: Iterable[str | Path]) -> tuple[Path, ...]:
    result = tuple(Path(path) for path in paths)
    if not result:
        raise AggregationError("at least one raw record is required")
    return result


def _solver_signature(record: RunRecord) -> tuple[object, ...]:
    provenance = record.solver_provenance
    return tuple(
        provenance.get(name)
        for name in (
            "backend",
            "backend_version",
            "threads",
            "concurrent_mip",
            "time_limit_s",
            "mip_gap",
            "presolve",
            "random_seed",
        )
    )


def load_record_set(
    paths: Iterable[str | Path],
    *,
    expected_experiment: str | None = None,
    allow_mixed_configs: bool = False,
    allow_mixed_solvers: bool = False,
) -> tuple[RunRecord, ...]:
    """Read and validate a set of raw records for one analysis.

    Configuration and solver identity are part of the analysis boundary by
    default.
    """
    record_paths = _as_paths(paths)
    records: list[RunRecord] = []
    seen_ids: set[str] = set()
    for path in record_paths:
        try:
            record = read_record(path)
        except Exception as exc:  # normalize parser/model errors at the API boundary
            raise AggregationError(f"cannot read valid run record {path}: {exc}") from exc
        if record.run_id in seen_ids:
            raise AggregationError(f"duplicate run ID: {record.run_id}")
        seen_ids.add(record.run_id)
        if expected_experiment is not None and record.experiment_id != expected_experiment:
            raise AggregationError(
                f"record {record.run_id} belongs to {record.experiment_id!r}, "
                f"expected {expected_experiment!r}"
            )
        if record.status in {RunStatus.OPTIMAL, RunStatus.FEASIBLE} and not record.validation.passed:
            raise AggregationError(f"successful record has failed validation: {record.run_id}")
        records.append(record)

    config_fingerprints = {record.config_fingerprint for record in records}
    if len(config_fingerprints) > 1 and not allow_mixed_configs:
        raise AggregationError(
            "mixed config fingerprints; combine records only with an explicit analysis boundary"
        )
    solver_signatures = {_solver_signature(record) for record in records}
    if len(solver_signatures) > 1 and not allow_mixed_solvers:
        raise AggregationError(
            "mixed solver settings; use separate analyses or explicitly allow mixed solvers"
        )
    return tuple(sorted(records, key=lambda item: (item.experiment_id, item.method, item.seed or 0, item.run_id)))


def _lookup(record: RunRecord, field: str) -> object:
    if field in type(record).model_fields:
        return getattr(record, field)
    if field in record.parameters:
        return record.parameters[field]
    if field in record.metrics:
        return record.metrics[field]
    return None


def _scalar_metric(record: RunRecord, metric: str) -> float | None:
    value: object = record.metrics.get(metric)
    if isinstance(value, Mapping):
        status = value.get("status")
        if status not in (None, "available"):
            return None
        value = value.get("value")
    if isinstance(value, bool) or value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _ci95(values: Sequence[float]) -> tuple[float | None, float | None, str]:
    if not values:
        return None, None, "normal_approximation_1.96"
    center = mean(values)
    if len(values) < 2:
        return center, center, "normal_approximation_1.96"
    margin = 1.96 * stdev(values) / math.sqrt(len(values))
    return center - margin, center + margin, "normal_approximation_1.96"


def summarize_metric(
    records: Iterable[RunRecord],
    *,
    metric: str,
    group_by: Sequence[str] = (),
) -> list[dict[str, object]]:
    """Return deterministic mean/dispersion/95% CI rows for one metric."""
    records = tuple(records)
    groups: dict[tuple[object, ...], list[RunRecord]] = defaultdict(list)
    for record in records:
        key = tuple(_lookup(record, field) for field in group_by)
        groups[key].append(record)
    rows: list[dict[str, object]] = []
    for key in sorted(groups, key=lambda item: tuple("" if value is None else str(value) for value in item)):
        members = groups[key]
        values = [value for member in members if (value := _scalar_metric(member, metric)) is not None]
        ci_low, ci_high, ci_method = _ci95(values)
        statuses = Counter(member.status.value for member in members)
        row: dict[str, object] = {field: value for field, value in zip(group_by, key)}
        row.update(
            {
                "metric": metric,
                "n": len(values),
                "missing": len(members) - len(values),
                "mean": mean(values) if values else None,
                "std": stdev(values) if len(values) >= 2 else (0.0 if values else None),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "ci_method": ci_method,
                "status_counts": dict(sorted(statuses.items())),
                "run_ids": [member.run_id for member in sorted(members, key=lambda item: item.run_id)],
            }
        )
        rows.append(row)
    return rows


def paired_differences(
    records: Iterable[RunRecord],
    *,
    metric: str,
    method_a: str,
    method_b: str,
    pair_by: Sequence[str] = ("seed",),
) -> dict[str, object]:
    records = tuple(records)
    indexed: dict[tuple[object, ...], dict[str, RunRecord]] = defaultdict(dict)
    for record in records:
        if record.method not in {method_a, method_b}:
            continue
        key = tuple(_lookup(record, field) for field in pair_by)
        if record.method in indexed[key]:
            raise AggregationError(f"duplicate paired method {record.method!r} for key {key!r}")
        indexed[key][record.method] = record
    pairs: list[dict[str, object]] = []
    for key in sorted(indexed, key=lambda item: tuple("" if value is None else str(value) for value in item)):
        members = indexed[key]
        if method_a not in members or method_b not in members:
            continue
        value_a = _scalar_metric(members[method_a], metric)
        value_b = _scalar_metric(members[method_b], metric)
        if value_a is None or value_b is None:
            continue
        row = {field: value for field, value in zip(pair_by, key)}
        row.update(
            {
                "method_a": method_a,
                "method_b": method_b,
                "value_a": value_a,
                "value_b": value_b,
                "difference_b_minus_a": value_b - value_a,
                "run_id_a": members[method_a].run_id,
                "run_id_b": members[method_b].run_id,
            }
        )
        pairs.append(row)
    differences = [float(row["difference_b_minus_a"]) for row in pairs]
    ci_low, ci_high, ci_method = _ci95(differences)
    return {
        "metric": metric,
        "method_a": method_a,
        "method_b": method_b,
        "pair_by": list(pair_by),
        "pairs": pairs,
        "summary": {
            "n": len(differences),
            "mean": mean(differences) if differences else None,
            "std": stdev(differences) if len(differences) >= 2 else (0.0 if differences else None),
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "ci_method": ci_method,
        },
    }


def write_rows_csv(rows: Iterable[Mapping[str, object]], path: str | Path) -> Path:
    rows = tuple(dict(row) for row in rows)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row})
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True, ensure_ascii=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )
    return destination
