"""Manifest-gated trace loading and schedule exposure metrics.

This module treats an RSSI/energy trace as measured exposure data.  It never
renames the result to a packet-delivery metric and refuses to read a source
whose checksum or provenance metadata is incomplete.
"""

from __future__ import annotations

import csv
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class TraceDataError(ValueError):
    """Raised when a trace manifest or source cannot be audited safely."""


@dataclass(frozen=True, slots=True)
class TraceManifest:
    source_id: str
    source_url: str
    license_name: str
    license_status: str
    source_sha256: str
    raw_path: str
    parser_version: str
    channel_columns: dict[int, str]
    time_column: str
    time_unit: str
    value_unit: str
    normalization: str
    missing_data_policy: str
    higher_is_worse: bool = True
    delimiter: str = ","

    def as_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "source_url": self.source_url,
            "license_name": self.license_name,
            "license_status": self.license_status,
            "source_sha256": self.source_sha256,
            "raw_path": self.raw_path,
            "parser_version": self.parser_version,
            "channel_columns": {str(key): value for key, value in sorted(self.channel_columns.items())},
            "time_column": self.time_column,
            "time_unit": self.time_unit,
            "value_unit": self.value_unit,
            "normalization": self.normalization,
            "missing_data_policy": self.missing_data_policy,
            "higher_is_worse": self.higher_is_worse,
            "delimiter": self.delimiter,
        }


@dataclass(frozen=True, slots=True)
class ProcessedTrace:
    manifest: TraceManifest
    source_path: str
    times: tuple[float, ...]
    values: Mapping[int, tuple[float, ...]]

    @property
    def channels(self) -> tuple[int, ...]:
        return tuple(sorted(self.values))

    def all_values(self) -> tuple[float, ...]:
        return tuple(value for channel in self.channels for value in self.values[channel] if math.isfinite(value))


@dataclass(frozen=True, slots=True)
class TraceWindowResult:
    offset: int
    window_length: int
    schedule_length: int
    mean_interference_exposure: float
    bad_channel_hit_rate: float
    bad_threshold: float
    sample_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "offset": self.offset,
            "window_length": self.window_length,
            "schedule_length": self.schedule_length,
            "mean_interference_exposure": self.mean_interference_exposure,
            "bad_channel_hit_rate": self.bad_channel_hit_rate,
            "bad_threshold": self.bad_threshold,
            "sample_count": self.sample_count,
        }


def _required(raw: Mapping[str, Any], name: str) -> str:
    value = raw.get(name)
    if value is None or not str(value).strip():
        raise TraceDataError(f"trace manifest requires non-empty {name}")
    return str(value)


def load_trace_manifest(path: str | Path) -> TraceManifest:
    manifest_path = Path(path)
    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TraceDataError(f"cannot read trace manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise TraceDataError("trace manifest must contain a mapping")
    channel_raw = raw.get("channel_columns")
    if not isinstance(channel_raw, Mapping) or not channel_raw:
        raise TraceDataError("trace manifest requires channel_columns mapping")
    try:
        channel_columns = {int(channel): str(column) for channel, column in channel_raw.items()}
    except (TypeError, ValueError) as exc:
        raise TraceDataError("channel_columns keys must be integer channel IDs") from exc
    if len(channel_columns) != len(channel_raw) or any(not name.strip() for name in channel_columns.values()):
        raise TraceDataError("channel_columns contains duplicate or empty column names")
    checksum = _required(raw, "source_sha256").lower()
    if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
        raise TraceDataError("source_sha256 must be a 64-character hexadecimal checksum")
    license_status = _required(raw, "license_status").lower()
    if license_status not in {"verified", "approved"}:
        raise TraceDataError("trace license_status must be verified or approved before evaluation")
    delimiter = str(raw.get("delimiter", ","))
    if len(delimiter) != 1:
        raise TraceDataError("trace delimiter must be one character")
    policy = str(raw.get("missing_data_policy", "error")).lower()
    if policy not in {"error", "skip_row", "forward_fill"}:
        raise TraceDataError(f"unsupported missing_data_policy: {policy}")
    normalization = str(raw.get("normalization", "none")).lower()
    if normalization not in {"none", "minmax", "zscore", "divide_by_max"}:
        raise TraceDataError(f"unsupported normalization: {normalization}")
    return TraceManifest(
        source_id=_required(raw, "source_id"),
        source_url=_required(raw, "source_url"),
        license_name=_required(raw, "license_name"),
        license_status=license_status,
        source_sha256=checksum,
        raw_path=_required(raw, "raw_path"),
        parser_version=_required(raw, "parser_version"),
        channel_columns=channel_columns,
        time_column=_required(raw, "time_column"),
        time_unit=_required(raw, "time_unit"),
        value_unit=_required(raw, "value_unit"),
        normalization=normalization,
        missing_data_policy=policy,
        higher_is_worse=bool(raw.get("higher_is_worse", True)),
        delimiter=delimiter,
    )


def _normalize(values: list[float], mode: str) -> list[float]:
    if not values or mode == "none":
        return values
    if mode == "minmax":
        low, high = min(values), max(values)
        return [0.0 if high == low else (value - low) / (high - low) for value in values]
    if mode == "divide_by_max":
        scale = max(abs(value) for value in values)
        return [0.0 if scale == 0 else value / scale for value in values]
    center = sum(values) / len(values)
    variance = sum((value - center) ** 2 for value in values) / len(values)
    scale = math.sqrt(variance)
    return [0.0 if scale == 0 else (value - center) / scale for value in values]


def load_trace(manifest: TraceManifest, *, base_dir: str | Path = ".") -> ProcessedTrace:
    source_path = Path(base_dir) / manifest.raw_path
    try:
        raw_bytes = source_path.read_bytes()
    except OSError as exc:
        raise TraceDataError(f"cannot read trace source {source_path}: {exc}") from exc
    actual_checksum = hashlib.sha256(raw_bytes).hexdigest().lower()
    if actual_checksum != manifest.source_sha256.lower():
        raise TraceDataError(
            f"trace checksum mismatch for {source_path}: expected {manifest.source_sha256}, got {actual_checksum}"
        )
    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(text.splitlines(), delimiter=manifest.delimiter)
    if reader.fieldnames is None:
        raise TraceDataError("trace source has no header")
    required_columns = {manifest.time_column, *manifest.channel_columns.values()}
    missing_columns = sorted(required_columns - set(reader.fieldnames))
    if missing_columns:
        raise TraceDataError(f"trace source is missing columns: {missing_columns}")
    times: list[float] = []
    channel_values: dict[int, list[float | None]] = {channel: [] for channel in manifest.channel_columns}
    previous: dict[int, float | None] = {channel: None for channel in manifest.channel_columns}
    for row_number, row in enumerate(reader, start=2):
        try:
            timestamp = float(row[manifest.time_column])
        except (TypeError, ValueError) as exc:
            raise TraceDataError(f"invalid time at trace row {row_number}") from exc
        parsed: dict[int, float | None] = {}
        missing = False
        for channel, column in manifest.channel_columns.items():
            raw_value = row.get(column)
            if raw_value is None or not str(raw_value).strip():
                missing = True
                parsed[channel] = previous[channel]
                continue
            try:
                value = float(raw_value)
            except ValueError as exc:
                raise TraceDataError(f"invalid channel value at trace row {row_number}, column {column}") from exc
            if not math.isfinite(value):
                missing = True
                parsed[channel] = previous[channel]
            else:
                parsed[channel] = value
        if missing and manifest.missing_data_policy == "error":
            raise TraceDataError(f"missing channel value at trace row {row_number}")
        if missing and manifest.missing_data_policy == "skip_row":
            continue
        times.append(timestamp)
        for channel, value in parsed.items():
            channel_values[channel].append(value)
            previous[channel] = value
    if not times:
        raise TraceDataError("trace contains no usable rows")
    if any(right <= left for left, right in zip(times, times[1:])):
        raise TraceDataError("trace time column must be strictly increasing")
    normalized: dict[int, tuple[float, ...]] = {}
    for channel, values in channel_values.items():
        if any(value is None for value in values):
            raise TraceDataError(
                f"channel {channel} still has missing values; use forward_fill or provide complete data"
            )
        normalized[channel] = tuple(_normalize([float(value) for value in values], manifest.normalization))
    return ProcessedTrace(manifest, str(source_path.resolve()), tuple(times), normalized)


def sample_window_offsets(*, trace_length: int, window_length: int, count: int, seed: int) -> tuple[int, ...]:
    if trace_length < 1 or window_length < 1 or window_length > trace_length:
        raise TraceDataError("window_length must be in [1, trace_length]")
    if count < 1:
        raise TraceDataError("window count must be positive")
    starts = list(range(trace_length - window_length + 1))
    rng = random.Random(int(seed))
    if count <= len(starts):
        rng.shuffle(starts)
        return tuple(sorted(starts[:count]))
    # Sampling with replacement is explicit when a caller requests more
    # windows than distinct offsets; the returned tuple remains reproducible.
    return tuple(rng.choice(starts) for _ in range(count))


def _quantile(values: tuple[float, ...], probability: float) -> float:
    if not values:
        raise TraceDataError("cannot compute a threshold from an empty trace")
    if not 0.0 <= probability <= 1.0:
        raise TraceDataError("bad_quantile must be in [0,1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def evaluate_schedule(
    trace: ProcessedTrace,
    schedule: tuple[int, ...] | list[int],
    *,
    offset: int,
    window_length: int,
    bad_quantile: float = 0.9,
) -> TraceWindowResult:
    schedule = tuple(int(channel) for channel in schedule)
    if not schedule:
        raise TraceDataError("schedule must contain at least one channel")
    if offset < 0 or window_length < 1 or offset + window_length > len(trace.times):
        raise TraceDataError("trace window is outside the available samples")
    unknown = sorted(set(schedule) - set(trace.channels))
    if unknown:
        raise TraceDataError(f"schedule references unavailable channels: {unknown}")
    threshold = _quantile(trace.all_values(), float(bad_quantile))
    selected: list[float] = []
    for index in range(window_length):
        channel = schedule[index % len(schedule)]
        selected.append(trace.values[channel][offset + index])
    if trace.manifest.higher_is_worse:
        bad = sum(value >= threshold for value in selected)
    else:
        bad = sum(value <= threshold for value in selected)
    return TraceWindowResult(
        offset=offset,
        window_length=window_length,
        schedule_length=len(schedule),
        mean_interference_exposure=sum(selected) / len(selected),
        bad_channel_hit_rate=bad / len(selected),
        bad_threshold=threshold,
        sample_count=len(selected),
    )

