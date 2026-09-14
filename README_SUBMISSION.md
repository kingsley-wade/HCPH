# Supplementary Computational Artifact

Supplementary material for **"Beyond Sequence Metrics: State-Space Coverage and Algorithmic Design in Deterministic Channel Hopping"**

This supplementary package contains the core library, experiment programs,
declared configurations, tests, anonymized aggregate result data, and pinned
environment files needed to inspect the paper's computational results.

## Directory Structure

```
.
├── src/
│   ├── hcph_acda/              # Core library (graph, cycles, LCCM, MILP, metrics)
│   └── generate_figure1_two_panel.py  # Figure 1 generator
│
├── experiments/
│   ├── configs/                # YAML experiment configurations
│   ├── exp0_sanity.py ... exp6_trace_driven.py  # Experiment runners
│   ├── run_experiment.py       # Main entry point
│   └── e3_common.py            # Shared E3 experiment logic
│
├── experiments_cayley/
│   ├── cayley_graph.py, cayley_milp.py  # Cayley digraph construction & MILP
│   ├── analyze_k3.py           # k=3 analysis and validation
│   ├── cayley_k{1,2,3}_result.json, cayley_summary.json  # Raw results
│   └── run_cayley_experiments.py  # Cayley experiment runner
│
├── results/
│   └── source_data/            # Anonymized CSV aggregates for E1--E6
│
└── tests/                      # Core correctness tests (graph, cycles, LCCM, MILP, metrics)
```

## Environment

- **Python**: 3.11 (managed by `uv`)
- **Dependencies**: Pinned in `uv.lock`
- **MILP solver**: Gurobi (serial: `Threads=1`, 600s timeout); E1 replay uses SciPy/HiGHS
- **Platform**: Results reported from Windows 11, AMD64, Python 3.11.6

Due to supplementary-package size limits and anonymization requirements, the
submitted package retains only the aggregated source data needed for the
reported results. The `results/source_data/` directory contains anonymized
aggregate CSV files for E1--E6; detailed raw per-run solver records, local
interpreter paths, and execution-specific metadata are omitted. The raw
records can be provided upon further request if required for review.

The active configurations are the formal experiment files under
`experiments/configs/`: `e1_canonical.yaml`, `e2_solver_comparison.yaml`,
`e3_lccm.yaml`, `e3_lccm_scaling.yaml`, `e3_anytime.yaml`,
`e3_greedy_cover.yaml`, `e4_perturbation.yaml`, `e4_paper.yaml`,
`e6_synthetic.yaml`, and `mode_b_production.yaml`.

## Reproduce

**Environment setup**:
```powershell
uv sync --cache-dir .uv-cache --extra test
```

**Run tests**:
```powershell
uv run --cache-dir .uv-cache pytest -q
```

**Run experiments** (examples):
```powershell
# E1 canonical (dry-run to verify)
uv run python experiments/run_experiment.py experiments/configs/e1_canonical.yaml --dry-run

# E3 LCCM primary evaluation (writes new raw runs under the configured output root)
uv run python experiments/run_experiment.py experiments/configs/e3_lccm.yaml

# E5 random walk plateau
uv run python experiments/exp5_deterministic_vs_random.py --m-values 4,8,16
```

## Paper Mapping

| Paper Item | Experiment | Artifact Location |
|------------|-----------|-------------------|
| E1 cycle trajectory | E1 | `results/source_data/e1_tightness.csv` |
| MILP comparison tables | E2 | `results/source_data/e2_comparison.csv` |
| LCCM summaries and coverage data | E3 | `results/source_data/e3_*.csv` |
| Perturbation summaries | E4 | `results/source_data/e4_*.csv` |
| Plateau and solver-status data | E5 | `experiments/exp5_deterministic_vs_random.py` |
| Synthetic utility data | E6 | `experiments/configs/e6_synthetic.yaml` and regenerated outputs |

**To inspect the submitted results**: Read the anonymized CSV files under
`results/source_data/`. **To regenerate detailed runs**: run
`experiments/run_experiment.py` with the matching configuration under
`experiments/configs/`; the raw per-run outputs are intentionally not included
in this package.

