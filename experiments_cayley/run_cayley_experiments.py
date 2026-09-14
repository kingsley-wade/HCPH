#!/usr/bin/env python3
"""Run and persist the Cayley longest-cycle validation suite.

"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

from cayley_graph import CayleyDigraph, serialize_vertex
from cayley_milp import BackendName, construct_cayley_cycle, solve_longest_cycle


def _atomic_json_dump(payload: Any, path: Path) -> None:


    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _time_limit_for_k(k: int, default: int) -> int:
    if default != 3600:
        return default
    return 600 if k == 1 else 3600


def run_experiment(
    k: int,
    *,
    time_limit: int = 3600,
    threads: int = 1,
    verbose: bool = True,
    backend: BackendName = "auto",
    output_dir: str | Path = ".",
    overwrite: bool = True,
) -> dict[str, Any]:
    """Build and solve one instance, then save its result immediately."""

    output_path = Path(output_dir)
    result_path = output_path / f"cayley_k{k}_result.json"
    if result_path.exists() and not overwrite:
        with result_path.open(encoding="utf-8") as stream:
            return json.load(stream)

    started_at = dt.datetime.now(dt.timezone.utc)
    print("\n" + "=" * 72)
    print(f"Starting k={k} at {started_at.isoformat(timespec='seconds')}")
    print("=" * 72)
    graph = CayleyDigraph(k)
    validation = graph.validate()
    print(f"Graph: {graph}")
    print(f"Validation: {validation}")
    if any(value is False for value in validation.values()):
        raise RuntimeError(f"graph validation failed for k={k}: {validation}")

    result = solve_longest_cycle(
        graph,
        time_limit=time_limit,
        threads=threads,
        verbose=verbose,
        backend=backend,
    )
    # Record runner-level provenance without changing solver fields.
    result["started_at"] = started_at.isoformat()
    result["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    result["requested_time_limit_s"] = int(time_limit)
    result["requested_threads"] = int(threads)
    result["requested_backend"] = backend
    result["result_file"] = result_path.name
    _atomic_json_dump(result, result_path)
    print(f"Saved to {result_path}")

    if result["best_L"] > result["theoretical_bound"]:
        raise RuntimeError(
            f"CRITICAL: k={k} returned L={result['best_L']} > "
            f"{result['theoretical_bound']}"
        )
    return result


def _parse_ks(value: str) -> list[int]:
    values = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not values or any(k < 1 for k in values):
        raise argparse.ArgumentTypeError("ks must be a comma-separated list of positive integers")
    return values


def _load_or_run(
    k: int,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    path = Path(args.output_dir) / f"cayley_k{k}_result.json"
    if args.resume and path.exists():
        print(f"Resuming from existing {path}")
        with path.open(encoding="utf-8") as stream:
            result = json.load(stream)
        canonical = construct_cayley_cycle(CayleyDigraph(k))
        should_normalize_cycle = result.get("incumbent_source") != "solver"
        if canonical is not None and should_normalize_cycle:
            result["cycle"] = [serialize_vertex(vertex) for vertex in canonical]
            result["cycle_length"] = len(canonical)
            result["constructive_cycle_length"] = len(canonical)
            result["minimum_cycle_length_constraint"] = len(canonical)
            result["root"] = serialize_vertex(canonical[0])
            if result.get("status_string") not in {"optimal", "feasible"}:
                result["incumbent_source"] = "constructive_hex_lift"
            result.setdefault("requested_threads", int(args.threads))
            result.setdefault("requested_backend", args.backend)
            result.setdefault("result_file", path.name)
            result.setdefault("requested_time_limit_s", _time_limit_for_k(k, args.time_limit))
            best_bound = result.get("best_bound")
            if isinstance(best_bound, (int, float)) and math.isfinite(float(best_bound)):
                if abs(float(best_bound) - round(float(best_bound))) <= 1e-8:
                    result["best_bound"] = float(round(float(best_bound)))
            _atomic_json_dump(result, path)
        if result.get("best_L", 0) > result.get("theoretical_bound", 0):
            raise RuntimeError(f"existing result violates theorem bound: {path}")
        return result
    return run_experiment(
        k,
        time_limit=_time_limit_for_k(k, args.time_limit),
        threads=args.threads,
        verbose=not args.quiet,
        backend=args.backend,
        output_dir=args.output_dir,
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", type=_parse_ks, default=[1, 2, 3], help="instances to run, e.g. 1,2,3")
    parser.add_argument("--time-limit", type=int, default=3600, help="per-instance limit in seconds")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--backend", choices=("auto", "gurobi", "scipy-highs", "scipy"), default="auto")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--resume", action="store_true", help="reuse existing per-k JSON files")
    parser.add_argument("--quiet", action="store_true", help="suppress solver progress")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.time_limit <= 0 or args.threads < 1:
        parser.error("time-limit must be positive and threads must be at least one")

    results: list[dict[str, Any]] = []
    for k in args.ks:
        result = _load_or_run(k, args=args)
        results.append(result)
        if not result.get("satisfies_theorem", False):
            print(f"CRITICAL: k={k} does not satisfy the theorem bound; stopping.")
            break

    summary_path = Path(args.output_dir) / "cayley_summary.json"
    _atomic_json_dump(results, summary_path)
    print("\n" + "=" * 72)
    print("EXPERIMENT SUMMARY")
    print("=" * 72)
    for result in results:
        status = "certified" if result.get("certified") else result.get("status_string", "unknown")
        check = "PASS" if result.get("satisfies_theorem") else "FAIL"
        print(
            f"k={result.get('k')}, m={result.get('m'):2d}: "
            f"L={result.get('best_L'):4d}, bound={result.get('theoretical_bound'):4d} "
            f"({status}) {check}"
        )
        print(
            f"  runtime={float(result.get('runtime_s', 0.0)):.3f}s; "
            f"backend={result.get('backend', 'unknown')}; "
            f"incumbent_source={result.get('incumbent_source', 'unknown')}; "
            f"best_bound={result.get('best_bound', 'unknown')}"
        )
    print(f"Results saved to {summary_path}")
    return 0 if all(result.get("satisfies_theorem", False) for result in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
