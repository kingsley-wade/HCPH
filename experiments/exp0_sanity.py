"""Experiment 0: graph and cycle-oracle correctness gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hcph_acda.config import ConfigError, load_config
from hcph_acda.cycles import maximum_cardinality_cycle, validate_cycle
from hcph_acda.graph import build_graph


def run_sanity(config_path: str | Path) -> dict[str, object]:
    config = load_config(config_path)
    if config.experiment.value != "e0_sanity":
        raise ConfigError(f"E0 runner requires experiment=e0_sanity, got {config.experiment.value}")
    checks: list[dict[str, object]] = []
    for m in config.m:
        graph = build_graph(q=config.q, m=m, k=config.k, availability=config.availability)
        report = graph.validate()
        expected_vertices = config.q * (config.q - 1) * m
        expected_edges = expected_vertices * (config.q - 2)
        count_ok = len(graph.vertices()) == expected_vertices and len(graph.edges()) == expected_edges
        phase_ok = all(edge.target.tau == (edge.source.tau + 1) % m for edge in graph.edges())
        reuse_ok = all(edge.target.a == edge.source.b and edge.target.b not in (edge.source.a, edge.source.b) for edge in graph.edges())
        degree_ok = True
        if config.q == 4 and config.availability.by_phase is None and not config.availability.state_blacklist:
            degree_ok = all(len(graph.successors(v)) == 2 and len(graph.predecessors(v)) == 2 for v in graph.vertices())
        oracle = maximum_cardinality_cycle(graph, max_prefixes=200_000)
        oracle_ok = oracle.best_cycle is None or validate_cycle(graph, oracle.best_cycle).valid
        checks.append(
            {
                "m": m,
                "vertices": len(graph.vertices()),
                "edges": len(graph.edges()),
                "expected_vertices": expected_vertices,
                "expected_edges": expected_edges,
                "graph_valid": report.passed,
                "count_ok": count_ok,
                "phase_ok": phase_ok,
                "reuse_ok": reuse_ok,
                "degree_ok": degree_ok,
                "oracle_ok": oracle_ok,
                "oracle_objective": oracle.objective_value,
                "oracle_explored_prefixes": oracle.explored_prefixes,
            }
        )
    passed = all(all(bool(item[key]) for key in ("graph_valid", "count_ok", "phase_ok", "reuse_ok", "degree_ok", "oracle_ok")) for item in checks)
    return {"experiment": "e0_sanity", "mode": config.mode.value, "passed": passed, "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E0 graph sanity checks")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        result = run_sanity(args.config)
    except (ConfigError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

