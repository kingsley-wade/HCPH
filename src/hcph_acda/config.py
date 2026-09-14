
from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ConfigError(ValueError):
    """Raised when a project configuration cannot be executed safely."""


class ExecutionMode(StrEnum):
    TRACK_A = "track_a"
    PILOT = "mode_b_pilot"
    SMOKE = "mode_b_smoke"
    PRODUCTION = "mode_b_production"


class ExperimentKind(StrEnum):
    E0 = "e0_sanity"
    E1 = "e1_canonical_tightness"
    E2 = "e2_solver_comparison"
    E3 = "e3_lccm"
    E3_SCALING = "e3_lccm_scaling"
    E4 = "e4_perturbation"
    E5 = "e5_synthetic_wireless"
    E6 = "e6_trace_driven"


class ObjectiveSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["cardinality", "weighted"] = "cardinality"
    sense: Literal["maximize"] = "maximize"


class SolverSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str = "highs"
    time_limit_s: float = Field(default=600.0, gt=0)
    mip_gap: float = Field(default=0.0, ge=0.0, lt=1.0)
    threads: int = Field(default=1, ge=1)
    presolve: bool = True
    random_seed: int = Field(default=0, ge=0)

    @field_validator("backend")
    @classmethod
    def normalize_backend(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("backend must be non-empty")
        return normalized

    @model_validator(mode="after")
    def validate_serial_gurobi(self) -> "SolverSettings":
        if self.backend == "gurobi" and self.threads != 1:
            raise ValueError("gurobi execution is serial-only; threads must be 1")
        return self


class AvailabilitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Optional per-phase channel availability. None means all channels available.
    by_phase: dict[int, tuple[int, ...]] | None = None
    state_blacklist: tuple[tuple[int, int, int], ...] = ()
    transition_blacklist: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = ()

    @field_validator("by_phase")
    @classmethod
    def validate_phase_keys(cls, value: dict[int, tuple[int, ...]] | None) -> dict[int, tuple[int, ...]] | None:
        if value is None:
            return None
        for phase, channels in value.items():
            if phase < 0:
                raise ValueError("availability phase keys must be non-negative")
            if len(set(channels)) != len(channels):
                raise ValueError(f"availability phase {phase} contains duplicate channels")
        return {int(phase): tuple(sorted(channels)) for phase, channels in value.items()}


class ExperimentConfig(BaseModel):
    """Top-level configuration shared by every experiment entry point."""

    model_config = ConfigDict(extra="forbid")

    mode: ExecutionMode
    experiment: ExperimentKind
    q: int = Field(default=4, ge=3)
    k: Literal[2] = 2
    m: tuple[int, ...] = Field(min_length=1)
    seeds: tuple[int, ...] = (0,)
    availability: AvailabilitySpec = Field(default_factory=AvailabilitySpec)
    objective: ObjectiveSpec = Field(default_factory=ObjectiveSpec)
    solver: SolverSettings = Field(default_factory=SolverSettings)
    output_root: str = "results"
    data_version: str = "none"
    profile_name: str = "custom"
    
    experiment_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("m")
    @classmethod
    def validate_m(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(item < 1 for item in value):
            raise ValueError("m values must be positive")
        if len(set(value)) != len(value):
            raise ValueError("m values must be unique")
        return tuple(sorted(value))

    @field_validator("seeds")
    @classmethod
    def validate_seeds(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value:
            raise ValueError("seeds must contain at least one value")
        if any(item < 0 for item in value):
            raise ValueError("seeds must be non-negative")
        if len(set(value)) != len(value):
            raise ValueError("seeds must be unique")
        return tuple(value)

    @field_validator("output_root")
    @classmethod
    def validate_output_root(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("output_root must be non-empty")
        return value

    @model_validator(mode="after")
    def validate_mode_contract(self) -> "ExperimentConfig":
        if self.mode is ExecutionMode.TRACK_A:
            raise ValueError("track_a is documentation-only and cannot execute experiments")
        if self.mode is ExecutionMode.PILOT:
            if self.q != 4 or self.k != 2:
                raise ValueError("mode_b_pilot requires q=4 and k=2")
            if not set(self.m).issubset({2, 3, 4, 5, 6}):
                raise ValueError("mode_b_pilot permits only m in {2,3,4,5,6}")
        if self.experiment is ExperimentKind.E1 and self.mode is ExecutionMode.PILOT and self.q != 4:
            raise ValueError("E1 pilot must use canonical q=4")
        if self.experiment is ExperimentKind.E4:
            self._validate_e4_options()
        if self.experiment is ExperimentKind.E6:
            self._validate_e6_options()
        # These declarations are shared by every graph built from this config.
        # Validate them against the shortest configured period so a later
        # per-cell graph build cannot fail for a smaller m.
        minimum_m = min(self.m)
        if self.availability.by_phase is not None:
            invalid = [phase for phase in self.availability.by_phase if phase >= minimum_m]
            if invalid:
                raise ValueError(f"availability phases {invalid} are outside all configured m values")
        self._validate_blacklists()
        return self

    def _validate_e4_options(self) -> None:
        options = self.experiment_options
        for section_name in ("deletion", "blacklist"):
            section = options.get(section_name)
            if section is not None and not isinstance(section, dict):
                raise ValueError(f"experiment_options.{section_name} must be a mapping")
        deletion = options.get("deletion", {})
        if isinstance(deletion, dict) and "probabilities" in deletion:
            try:
                probabilities = tuple(float(value) for value in deletion["probabilities"])
            except (TypeError, ValueError) as exc:
                raise ValueError("E4 deletion probabilities must be numeric") from exc
            if not probabilities or any(not 0.0 <= value <= 1.0 for value in probabilities):
                raise ValueError("E4 deletion probabilities must be in [0,1]")
        blacklist = options.get("blacklist", {})
        blacklist_q = self.q
        if isinstance(blacklist, dict) and "q" in blacklist:
            try:
                blacklist_q = int(blacklist["q"])
            except (TypeError, ValueError) as exc:
                raise ValueError("E4 blacklist q must be an integer") from exc
            if blacklist_q < 3:
                raise ValueError("E4 blacklist q must be at least 3")
        if isinstance(blacklist, dict) and "sizes" in blacklist:
            try:
                sizes = tuple(int(value) for value in blacklist["sizes"])
            except (TypeError, ValueError) as exc:
                raise ValueError("E4 blacklist sizes must be integers") from exc
            if not sizes or any(value < 0 or value >= blacklist_q for value in sizes):
                raise ValueError(
                    f"E4 blacklist sizes must be in [0,{blacklist_q - 1}] for blacklist q={blacklist_q}"
                )
        budget = options.get("budget", {})
        if budget is not None and not isinstance(budget, dict):
            raise ValueError("experiment_options.budget must be a mapping")
        if isinstance(budget, dict) and "time_limit_s" in budget:
            try:
                if float(budget["time_limit_s"]) <= 0:
                    raise ValueError("E4 budget time_limit_s must be positive")
            except (TypeError, ValueError) as exc:
                if str(exc).startswith("E4 "):
                    raise
                raise ValueError("E4 budget time_limit_s must be numeric") from exc

    def _validate_e6_options(self) -> None:
        options = self.experiment_options
        if self.mode is ExecutionMode.PILOT:
            raise ValueError("E6 is not available in mode_b_pilot")
        if "trace_manifest" in options and not str(options["trace_manifest"]).strip():
            raise ValueError("E6 trace_manifest must be non-empty")
        if "window_count" in options:
            try:
                if int(options["window_count"]) < 1:
                    raise ValueError("E6 window_count must be positive")
            except (TypeError, ValueError) as exc:
                if str(exc).startswith("E6 "):
                    raise
                raise ValueError("E6 window_count must be a positive integer") from exc
        if "bad_quantile" in options:
            try:
                quantile = float(options["bad_quantile"])
            except (TypeError, ValueError) as exc:
                raise ValueError("E6 bad_quantile must be numeric") from exc
            if not 0.0 <= quantile <= 1.0:
                raise ValueError("E6 bad_quantile must be in [0,1]")

    def _validate_blacklists(self) -> None:
        # Blacklist entries are also shared across all configured periods.
        max_m = min(self.m)
        for state in self.availability.state_blacklist:
            if len(state) != 3:
                raise ValueError("state blacklist entries must be (a,b,tau)")
            a, b, tau = state
            if not 0 <= a < self.q or not 0 <= b < self.q or a == b:
                raise ValueError(f"invalid blacklisted state {state}")
            if not 0 <= tau < max_m:
                raise ValueError(f"blacklisted state phase must be in [0,{max_m})")
        for transition in self.availability.transition_blacklist:
            if len(transition) != 2 or any(len(item) != 3 for item in transition):
                raise ValueError("transition blacklist entries must contain two states")
            source, target = transition
            for state in (source, target):
                a, b, tau = state
                if not 0 <= a < self.q or not 0 <= b < self.q or a == b:
                    raise ValueError(f"invalid blacklisted transition state {state}")
                if not 0 <= tau < max_m:
                    raise ValueError(f"blacklisted transition phase must be in [0,{max_m})")

    def canonical_dict(self) -> dict[str, Any]:
        result = self.model_dump(mode="json", exclude_none=False)
        # Preserve fingerprints of the original pilot/production records,
        # which predate this optional empty mapping.
        if not result.get("experiment_options"):
            result.pop("experiment_options", None)
        return result

    def fingerprint(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML configuration."""
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config {config_path} must contain a mapping")
    try:
        return ExperimentConfig.model_validate(raw)
    except ValidationError as exc:
        messages = "; ".join(f"{'.'.join(str(x) for x in error['loc'])}: {error['msg']}" for error in exc.errors())
        raise ConfigError(messages) from exc


def config_summary(config: ExperimentConfig) -> dict[str, Any]:
    """Return a stable, human-readable dry-run summary."""
    return {
        "mode": config.mode.value,
        "experiment": config.experiment.value,
        "q": config.q,
        "k": config.k,
        "m": list(config.m),
        "seeds": list(config.seeds),
        "experiment_options": config.experiment_options,
        "config_fingerprint": config.fingerprint(),
        "output_root": config.output_root,
    }
