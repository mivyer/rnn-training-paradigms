# rnn-training-paradigms

Companion code for:

> **The Role of Training Paradigms in Shaping Connectivity and Dynamics: A Comparison of Gradient-Based and Evolutionary Methods in Recurrent Neural Network Models**
> Ivyer Mingwei Qu, Jiayue Dora Li, Yuqing Zhu
> *Neural Computation*, 2026

We train rate-coded recurrent neural networks (N = 32, 64, 128 neurons) using four methods
— BPTT, Evolution Strategies (ES), Genetic Algorithm (GA), and GA with Oja's Hebbian plasticity
(GA+Oja) — on two tasks: a letter n-back working-memory task and a two-joint robot arm endpoint
prediction task. We compare task accuracy, weight-change structure (per-layer ΔW fractions and
Frobenius norms), effective rank of the recurrent weight matrix, and the PCA dimensionality of
hidden-state dynamics.

## Repository layout

```
src/
  config.py            — Config dataclass (all hyperparameters)
  tasks/
    letter_nback.py    — Letter n-back task (NumPy + Torch)
    robot_arm.py       — Two-joint robot arm task
  models/
    rsnn_policy.py     — Rate-coded RNN policy (NumPy, for ES/GA)
    bptt_rnn.py        — RNN with PyTorch autograd (for BPTT)
  methods/
    train_es.py        — OpenAI-ES with Adam + Rechenberg 1/5 rule
    train_ga.py        — GA with tournament selection + neuron-blend crossover
    train_ga_oja.py    — GA+Oja: GA evolves weights; Oja rule on W_rec at each eval
    train_bptt.py      — BPTT with surrogate-free rate-coded RNN
scripts/
  run_experiment.py    — Single-experiment entry point
  make_paper_figures.py — Figs 4–12 and Table 1
  stats_analysis.py    — All statistical tests (Mann-Whitney U, Spearman, bootstrap, Holm)
  reviewer_analyses.py — Fig 5 (eff. rank + random-init baseline) + Fig 11 clustering
  plot_pca_clouds.py   — Fig 11 state-space clouds
  analyze_activity_pca.py — PCA dimensionality of hidden states
  load_results.py      — Utility loader for saved result directories
figures/               — Pre-generated paper figures (PDFs and PNGs)
outputs/               — Pre-generated stats JSON, report, and Table 1 CSV
configs/               — Example configuration files
docs/
  reproducibility.md   — Figure-by-figure reproduction commands
results/pub/           — Raw experimental data (150 run directories; not in this repo)
```

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10 or later. No GPU required; BPTT uses CPU PyTorch.

## Quickstart

Run one experiment (n-back level 2, N=64, all four methods):

```bash
python scripts/run_experiment.py \
  --task nback --n-back 2 --neurons 64 \
  --method all --ea-gens 300 --bptt-iters 1000 \
  --scale-sigma --scale-pop --save
```

Regenerate all paper figures from the pre-computed results:

```bash
python scripts/make_paper_figures.py
python scripts/reviewer_analyses.py
python scripts/plot_pca_clouds.py --save
```

See `docs/reproducibility.md` for the full figure-by-figure command reference.

## Methods summary

**BPTT** — Standard backpropagation through time with cross-entropy loss and Adam optimizer.

**ES** — OpenAI-ES: antithetical Gaussian perturbations of the full parameter vector,
fitness-weighted gradient estimate, Adam optimizer update, Rechenberg 1/5-success rule
for sigma adaptation.

**GA** — Genetic Algorithm: tournament selection, neuron-level blend crossover, per-gene
self-adaptive Gaussian mutation with shared sigma that adapts via the 1/5 rule.

**GA+Oja** — GA evolves W_in, W_rec, W_out jointly. At each fitness evaluation,
Oja's plasticity rule is applied to W_rec: `dW = eta * (outer(h, h) - (h**2)[:, None] * W_rec)`.
The plastic weights are used for rollout but are not written back to the genotype
(no Lamarckian inheritance).

All four methods use the same rate-coded RNN (`h_t = tanh(W_rec h_{t-1} + W_in x_t)`),
5-class softmax readout for n-back, and MSE readout for the robot arm.
Network sizes N = 32, 64, 128 are trained across 10 random seeds each.

## Results

Pre-generated figures are in `figures/`. Statistical results (Mann-Whitney U tests,
Spearman correlations, bootstrap CIs, Holm-Šidák corrections) are in
`outputs/stats_10seed.json` and `outputs/stats_10seed_report.txt`.

## Citation

```bibtex
@article{qu2026training,
  author  = {Qu, Ivyer Mingwei and Li, Jiayue Dora and Zhu, Yuqing},
  title   = {The Role of Training Paradigms in Shaping Connectivity and Dynamics:
             A Comparison of Gradient-Based and Evolutionary Methods in
             Recurrent Neural Network Models},
  journal = {Neural Computation},
  year    = {2026},
}
```

## License

MIT — see `LICENSE`.
