"""Checks for exact-solver claims, shared by producers and saved evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


BOUND_ABS_TOL = 1e-7
BOUND_REL_TOL = 1e-9


def finite_number(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def bounds_close(incumbent: object, bound: object) -> bool:
    lower, upper = finite_number(incumbent), finite_number(bound)
    return lower is not None and upper is not None and math.isclose(
        lower, upper, rel_tol=BOUND_REL_TOL, abs_tol=BOUND_ABS_TOL
    )


def root_is_proved(root: Mapping[str, Any]) -> bool:
    """A completed call or a positive configured MIP gap is not a proof."""
    if root.get("status") == "infeasible":
        return True
    return root.get("status") == "optimal" and bounds_close(
        root.get("objective"), root.get("bound")
    )


def validate_solver_claim(
    *,
    status: str,
    certified: bool,
    provenance: Mapping[str, Any],
    incumbent: object = None,
    best_bound: object = None,
    gap: object = None,
) -> None:
    """Reject claims contradicted by available solver evidence.

    Oracle/legacy records without root summaries remain readable. This checks
    the evidence actually supplied; it does not reconstruct a missing proof.
    """
    if status == "optimal" and not certified:
        raise ValueError("optimal status requires certified=true")
    if status != "optimal" and certified:
        raise ValueError("only optimal status may have certified=true")
    if status not in {"optimal", "infeasible"}:
        return

    roots = provenance.get("root_results") or ()
    if not isinstance(roots, (list, tuple)) or any(not isinstance(root, Mapping) for root in roots):
        raise ValueError("solver root_results must contain root evidence objects")
    if roots:
        expected_count = None
        if provenance.get("root_strategy") == "canonical_vertex_transitive":
            expected_count = 1
        elif provenance.get("root_strategy") == "all":
            expected_count = provenance.get("model_stats", {}).get("state_variable_count")
        if expected_count is not None and len(roots) != expected_count:
            raise ValueError("solver claim has incomplete root enumeration")

    if status == "infeasible":
        if incumbent is not None:
            raise ValueError("infeasible status cannot have a feasible incumbent")
        if any(root.get("status") != "infeasible" for root in roots):
            raise ValueError("infeasible status requires proved infeasibility for every root")
        return

    if roots:
        if not all(root_is_proved(root) for root in roots):
            raise ValueError("optimal certificate requires proved root results with closed bounds")
        optimal_roots = [root for root in roots if root.get("status") == "optimal"]
        if not optimal_roots:
            raise ValueError("optimal certificate has no optimal root result")
        root_bound = max(float(root["bound"]) for root in optimal_roots)
        if incumbent is not None and not bounds_close(incumbent, root_bound):
            raise ValueError("optimal incumbent does not close the global root bound")
    if best_bound is not None and not bounds_close(incumbent, best_bound):
        raise ValueError("optimal certificate requires closed incumbent and bound")
    if gap is not None:
        numeric_gap = finite_number(gap)
        if numeric_gap is None or not math.isclose(numeric_gap, 0.0, abs_tol=BOUND_REL_TOL):
            raise ValueError("optimal certificate cannot have an open optimality gap")
