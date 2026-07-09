# Reproducibility Guide

All paper figures and Table 1 can be regenerated from the experimental results in `results/pub/`.
Pre-generated outputs are already in `figures/` and `outputs/`.

## Prerequisites

```bash
pip install -r requirements.txt
```

Python 3.10+ is required.

## Running a single experiment

```bash
python scripts/run_experiment.py --task nback --method all --n-back 2 --neurons 64 --save
```

This saves results under `results/nback2_neurons64_seed42/` by default.

## Reproducing the full paper sweep

The results used in the paper are pre-computed in `results/pub/` (150 run directories:
n-back 1–4 × N=32/64/128 × 10 seeds, plus robot arm × N=32/64/128 × 10 seeds).
To re-run them from scratch, repeat the following for all task/n-back/neurons/seed
combinations (replace values as needed):

```bash
python scripts/run_experiment.py \
  --task nback --n-back 2 --neurons 64 --seed 42 \
  --method all --ea-gens 300 --ea-pop 128 --ea-trials 20 \
  --bptt-iters 1000 --scale-sigma --scale-pop --save \
  --output results/pub/nback2_neurons64_seed42

python scripts/run_experiment.py \
  --task robot --neurons 64 --seed 42 \
  --method all --ea-gens 300 --ea-pop 128 --ea-trials 20 \
  --bptt-iters 1000 --scale-sigma --scale-pop --save \
  --output results/pub/robot_T20_neurons64_seed42
```

## Figure and table generation

| Paper item | Command | Output in `figures/` |
|---|---|---|
| Fig 4 (accuracy vs n-back) | `python scripts/make_paper_figures.py` | `fig04_accuracy.png` |
| Fig 5 (effective rank + baseline) | `python scripts/reviewer_analyses.py` | `fig05_eff_rank.png/.svg` |
| Fig 6 (per-layer ΔW fractions) | `python scripts/make_paper_figures.py` | `fig06_per_layer_fractions.png` |
| Fig 7 (W_out fraction trend) | `python scripts/make_paper_figures.py` | `fig07_wout_fraction.png` |
| Fig 8 (total Frobenius norm) | `python scripts/make_paper_figures.py` | `fig08_total_frob_norm.png` |
| Fig 9 (learning curves) | `python scripts/make_paper_figures.py` | `fig09_learning_curves.png` |
| Fig 10 (PCA dims, bar summary) | `python scripts/make_paper_figures.py` | `fig10_pca_dims.png` |
| Fig 11 (state-space clouds) | `python scripts/plot_pca_clouds.py --save` | `fig11_state_clouds.pdf/.png` |
| Fig 11 (cluster scatter) | `python scripts/reviewer_analyses.py` | `fig11_cluster_scatter.png/.svg` |
| Fig 12 (cross-task allocation) | `python scripts/make_paper_figures.py` | `fig12_cross_task.png` |
| Table 1 (accuracy) | `python scripts/make_paper_figures.py` | `outputs/table1_accuracy.csv` |
| All stats (Table 1, in-text) | `python scripts/stats_analysis.py` | `outputs/stats_10seed.json` |

All scripts default to reading from `results/pub/` and writing to `figures/` or `outputs/`.
Pass `--results-dir` and `--out` to override.

## Statistical analysis

```bash
python scripts/stats_analysis.py --results-dir results/pub --out outputs/
```

Produces `outputs/stats_10seed.json` (all Mann-Whitney U, Spearman ρ, bootstrap CIs,
Holm-Šidák corrections) and `outputs/stats_10seed_report.txt` (human-readable summary).

## Activity PCA (Fig 10 inputs)

```bash
python scripts/analyze_activity_pca.py --save --seeds 42 123 456 789 1011 1213 1415 1617 1819 2021
```

## PCA state clouds (Fig 11)

```bash
python scripts/plot_pca_clouds.py \
  --results-dir results/pub \
  --out figures \
  --n-back 2 --neurons 64 --seed 42 \
  --n-trials 200 --save
```
