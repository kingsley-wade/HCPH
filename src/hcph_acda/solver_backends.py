"""Runtime capability report for optional exact-solver backends."""

from __future__ import annotations

import importlib.util
import inspect
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import scipy

from .serial_execution import SerialResourceBusyError, gurobi_serial_lock


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    name: str
    version: str
    available: bool
    license_status: str
    metrics: dict[str, str]
    settings: dict[str, str]
    notes: tuple[str, ...] = ()


def capability_report() -> tuple[BackendCapabilities, ...]:
    highs = BackendCapabilities(
        name="scipy-highs",
        version=scipy.__version__,
        available=True,
        license_status="open-source-runtime",
        metrics={
            "root_lp_bound": "not_available",
            "node_count": "available",
            "time_to_first_feasible": "not_available",
            "time_to_best": "not_available",
            "lazy_cuts": "not_available",
        },
        settings={
            "threads": "not_exposed_by_scipy_milp",
            "time_limit_s": "supported",
            "mip_gap": "supported",
            "presolve": "supported",
            "random_seed": "not_exposed_by_scipy_milp",
        },
        notes=(
            "scipy.optimize.milp exposes final-result telemetry only; "
            "incumbent event timings are unavailable",
        ),
    )
    gurobi_available = importlib.util.find_spec("gurobipy") is not None
    try:
        gurobi_version = version("gurobipy") if gurobi_available else "not_installed"
    except PackageNotFoundError:
        gurobi_version = "unknown"
    gurobi_license = "not_installed"
    gurobi_notes: tuple[str, ...] = ()
    if gurobi_available:
        try:
            import gurobipy as gp

            with gurobi_serial_lock():
                env = gp.Env(empty=True)
                env.setParam("OutputFlag", 0)
                env.start()
                env.dispose()
            gurobi_license = "verified"
        except SerialResourceBusyError:
            gurobi_license = "busy"
            gurobi_notes = ("serial Gurobi lock is held by another process",)
        except Exception as exc:  # license availability is an optional probe
            gurobi_license = "unavailable"
            gurobi_notes = (f"license probe failed: {type(exc).__name__}",)
    gurobi = BackendCapabilities(
        name="gurobi",
        version=gurobi_version,
        available=gurobi_available and gurobi_license == "verified",
        license_status=gurobi_license,
        metrics={
            "root_lp_bound": "available_if_verified",
            "node_count": "available_if_verified",
            "time_to_first_feasible": "available_if_verified",
            "time_to_best": "available_if_verified",
            "lazy_cuts": "available_if_verified",
        },
        settings={
            "threads": "fixed_to_1_serial_only",
            "time_limit_s": "supported_if_verified",
            "mip_gap": "supported_if_verified",
            "presolve": "supported_if_verified",
            "random_seed": "supported_if_verified",
        },
        notes=gurobi_notes + ("local execution policy requires one serial Gurobi solve; Threads=1 and ConcurrentMIP=1",),
    )
    return highs, gurobi


def capability_report_dict() -> list[dict[str, object]]:
    return [asdict(item) for item in capability_report()]


def capability_snapshot() -> dict[str, object]:
    """Return a serializable, auditable local capability snapshot."""
    try:
        from scipy.optimize import milp

        milp_signature = str(inspect.signature(milp))
    except Exception:
        milp_signature = "not_available"
    return {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "interpreter": str(Path(sys.executable).resolve()),
        },
        "scipy_milp_signature": milp_signature,
        "backends": capability_report_dict(),
    }


def main() -> int:
    """Print the capability report and optionally save it as JSON."""
    import argparse

    parser = argparse.ArgumentParser(description="Report local exact-solver capabilities")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    payload = capability_snapshot()
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
