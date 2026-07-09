#!/usr/bin/env python3
"""
Reviewer analyses for Neural Computation submission.

Task 1 (REQUIRED):  Random-init effective-rank baseline for N=32/64/128.
Task 2 (OPTIONAL):  Five-cluster PCA geometry across sizes and n-backs.
Task 3 (OPTIONAL):  3-panel effective-rank figure with random-init overlay.

Outputs written to analysis/ (never overwrites existing files).
"""

import sys
import os
import json
import re
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Import the *actual* effective-rank function from the stats pipeline
# This is the 90%-variance function used to generate stats_10seed.json.
# Do NOT write a new one.
from scripts.stats_analysis import effective_rank   # noqa: E402

ANALYSIS_DIR = ROOT / "analysis"
PUB_DIR      = ROOT / "results" / "pub"
STATS_JSON   = ROOT / "results" / "stats_10seed.json"

SEEDS   = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021]
NEURONS = [32, 64, 128]
NBACKS  = [1, 2, 3, 4]
METHODS = ["bptt", "es", "ga", "ga_oja"]
METHOD_LABELS = {"bptt": "BPTT", "es": "ES", "ga": "GA", "ga_oja": "GA+Oja"}
METHOD_COLORS = {"bptt": "#1565C0", "es": "#00838F", "ga": "#EF6C00", "ga_oja": "#B71C1C"}
MARKER = {"bptt": "o", "es": "s", "ga": "^", "ga_oja": "D"}

plt.rcParams.update({
    "font.family":     "DejaVu Sans",  # Liberation Sans not present on this system
    "font.size":        10,
    "axes.labelsize":   11,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "svg.fonttype":     "none",   # text as text in SVG (editable in Illustrator/Inkscape)
})

NBACK_PAT = re.compile(r"nback(\d+)_neurons(\d+)_seed(\d+)$")


def _guard(path: Path) -> bool:
    """Return True (proceed) only if path does not already exist."""
    if path.exists():
        print(f"  [SKIP] {path.name} already exists — not overwriting.")
        return False
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# TASK 1: Random-init effective-rank baseline
# ═══════════════════════════════════════════════════════════════════════════════

def task1_random_init_baseline() -> dict:
    """
    Draw W_rec with the same init used in EA training (normal, std=sqrt(2/N)).
    Effective rank is scale-invariant, so this also characterises BPTT init.
    10 seeds per N; report mean ± std and min–max.
    """
    print("\n" + "=" * 70)
    print("TASK 1 — Random-init effective-rank baseline")
    print("=" * 70)

    init_stats = {}
    for N in NEURONS:
        scale = np.sqrt(2.0 / N)
        seed_ranks = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            W_rec = scale * rng.standard_normal((N, N))
            r = effective_rank(W_rec)
            seed_ranks.append(int(r))
        mean_r = float(np.mean(seed_ranks))
        std_r  = float(np.std(seed_ranks, ddof=1))
        init_stats[N] = {
            "seed_ranks": seed_ranks,
            "mean":       mean_r,
            "std":        std_r,
            "min":        int(min(seed_ranks)),
            "max":        int(max(seed_ranks)),
        }
        print(f"  N={N:3d}  random-init eff_rank: {mean_r:.2f} ± {std_r:.2f}  "
              f"[{min(seed_ranks)}, {max(seed_ranks)}]")

    return init_stats


def _load_trained_eff_rank_per_seed() -> dict:
    """
    Load per-seed effective rank from saved pub weight files.
    Returns dict[(N, nb, method)] -> list of eff_ranks (one per seed).
    Calls the existing effective_rank() — does NOT write new SVD logic.
    """
    data = defaultdict(list)
    for entry in sorted(PUB_DIR.iterdir()):
        if not entry.is_dir() or entry.name == "logs":
            continue
        m = NBACK_PAT.match(entry.name)
        if not m:
            continue
        nb, nn = int(m.group(1)), int(m.group(2))
        if nn not in NEURONS or nb not in NBACKS:
            continue
        for method in METHODS:
            final_path = entry / method / "weights_final.npz"
            if not final_path.exists():
                continue
            d = np.load(final_path)
            W_rec = d["W_rec"].astype(np.float64)
            data[(nn, nb, method)].append(int(effective_rank(W_rec)))
    return dict(data)


def task1_comparison_table(init_stats: dict, trained: dict):
    """
    Print and return comparison table:
    N | random-init | BPTT (pooled n-back) | ES | GA | GA+Oja
    """
    print("\nComparison table (trained = mean across n-back 1–4):")
    header = (f"  {'N':>4} | {'random-init':>12} | {'BPTT':>8} | "
              f"{'ES':>8} | {'GA':>8} | {'GA+Oja':>8}")
    print(header)
    print("  " + "-" * 64)

    table = {}
    for N in NEURONS:
        row = {"random_init_mean": init_stats[N]["mean"],
               "random_init_std":  init_stats[N]["std"]}
        for method in METHODS:
            all_ranks = []
            for nb in NBACKS:
                all_ranks.extend(trained.get((N, nb, method), []))
            if all_ranks:
                row[f"{method}_mean"] = float(np.mean(all_ranks))
                row[f"{method}_std"]  = float(np.std(all_ranks, ddof=1))
            else:
                row[f"{method}_mean"] = float("nan")
                row[f"{method}_std"]  = float("nan")
        table[N] = row

        ri_str    = f"{row['random_init_mean']:.1f} ± {row['random_init_std']:.2f}"
        bptt_str  = f"{row.get('bptt_mean', float('nan')):.1f}"
        es_str    = f"{row.get('es_mean',   float('nan')):.1f}"
        ga_str    = f"{row.get('ga_mean',   float('nan')):.1f}"
        gaoja_str = f"{row.get('ga_oja_mean', float('nan')):.1f}"
        print(f"  {N:>4} | {ri_str:>12} | {bptt_str:>8} | "
              f"{es_str:>8} | {ga_str:>8} | {gaoja_str:>8}")

    return table


def task1_flag_and_sentence(init_stats: dict):
    """Flag if N=32 baseline differs from '19–20'; compute descriptive text for Methods."""
    n32 = init_stats[32]
    claimed_low, claimed_high = 19, 20
    mean_r = n32["mean"]

    print()
    if abs(mean_r - 19.5) > 1.5:   # more than 1.5 away from midpoint of "19–20"
        print(f"  *** FLAG: recomputed N=32 baseline = {mean_r:.1f} ± {n32['std']:.2f}; "
              f"claimed '19–20' is INACCURATE ***")
    else:
        print(f"  [OK] N=32 baseline {mean_r:.1f} ± {n32['std']:.2f} is consistent with '19–20'.")

    # Replacement sentence for Methods §2.8
    n32_str  = f"{init_stats[32]['mean']:.1f} ± {init_stats[32]['std']:.1f}"
    n64_str  = f"{init_stats[64]['mean']:.1f} ± {init_stats[64]['std']:.1f}"
    n128_str = f"{init_stats[128]['mean']:.1f} ± {init_stats[128]['std']:.1f}"

    sentence = (
        f"Across 10 random seeds, untrained W_rec (normal initialisation, "
        f"σ = √(2/N)) yields an effective rank of "
        f"{n32_str} for N = 32, "
        f"{n64_str} for N = 64, and "
        f"{n128_str} for N = 128."
    )
    print(f"\nReplacement sentence for Methods §2.8:\n  \"{sentence}\"")
    return sentence


def task1_save(init_stats: dict, table: dict, sentence: str, trained: dict):
    """Write analysis/random_init_eff_rank.{json,txt} (no overwrite)."""
    json_path = ANALYSIS_DIR / "random_init_eff_rank.json"
    txt_path  = ANALYSIS_DIR / "random_init_eff_rank.txt"

    payload = {
        "description": (
            "Random-init effective rank (90% variance threshold) for W_rec ~ N(0, 2/N), "
            "10 seeds per N. Effective rank computed with the same function used in "
            "stats_analysis.py (scripts/stats_analysis.py::effective_rank)."
        ),
        "init_formula": "W_rec = sqrt(2/N) * N(0,1);  effective_rank threshold=0.90",
        "per_N": {str(N): v for N, v in init_stats.items()},
        "comparison_table": {str(N): v for N, v in table.items()},
        "methods_sentence": sentence,
    }

    if _guard(json_path):
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"  Saved {json_path.name}")

    if _guard(txt_path):
        lines = [
            "=" * 70,
            "TASK 1: RANDOM-INIT EFFECTIVE RANK BASELINE",
            "Effective rank function: 90%-variance threshold (stats_analysis.py)",
            "Init: W_rec = sqrt(2/N) * standard_normal(N, N)  [same as EA training]",
            "Scale-invariant: BPTT init (std=0.1) gives identical effective rank.",
            "=" * 70,
            "",
            "Per-N baseline (10 seeds):",
            f"  {'N':>4}  {'Mean':>7}  {'Std':>6}  {'Min':>4}  {'Max':>4}  {'Seed ranks'}",
            "  " + "-" * 65,
        ]
        for N in NEURONS:
            v = init_stats[N]
            sr = " ".join(str(r) for r in v["seed_ranks"])
            lines.append(f"  {N:>4}  {v['mean']:>7.2f}  {v['std']:>6.2f}  "
                         f"{v['min']:>4d}  {v['max']:>4d}  {sr}")

        lines += [
            "",
            "Comparison table (trained = pooled mean across n-back 1–4):",
            f"  {'N':>4} | {'random-init':>14} | {'BPTT':>8} | {'ES':>8} | {'GA':>8} | {'GA+Oja':>8}",
            "  " + "-" * 68,
        ]
        for N in NEURONS:
            row = table[N]
            ri = f"{row['random_init_mean']:.1f} ± {row['random_init_std']:.2f}"
            lines.append(
                f"  {N:>4} | {ri:>14} | "
                f"{row.get('bptt_mean', float('nan')):>8.1f} | "
                f"{row.get('es_mean',   float('nan')):>8.1f} | "
                f"{row.get('ga_mean',   float('nan')):>8.1f} | "
                f"{row.get('ga_oja_mean', float('nan')):>8.1f}"
            )

        lines += [
            "",
            "Flag check (N=32, claimed '19–20'):",
        ]
        n32_mean = init_stats[32]["mean"]
        if abs(n32_mean - 19.5) > 1.5:
            lines.append(f"  *** INACCURATE: recomputed = {n32_mean:.1f} ***")
        else:
            lines.append(f"  OK: {n32_mean:.1f} is consistent with '19–20'.")

        lines += [
            "",
            "Replacement sentence for Methods §2.8:",
            f'  "{sentence}"',
        ]

        with open(txt_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"  Saved {txt_path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# TASK 3: 3-panel effective-rank figure
# ═══════════════════════════════════════════════════════════════════════════════

def task3_eff_rank_figure(trained: dict, init_stats: dict):
    """
    3 side-by-side panels (N=32 / 64 / 128), shared y-axis.
    One line per method (mean ± std across seeds) vs n-back level.
    Dashed horizontal = random-init baseline from Task 1.
    """
    print("\n" + "=" * 70)
    print("TASK 3 — 3-panel effective-rank figure")
    print("=" * 70)

    png_path = ANALYSIS_DIR / "eff_rank_3panel.png"
    svg_path = ANALYSIS_DIR / "eff_rank_3panel.svg"
    if not (_guard(png_path) and _guard(svg_path)):
        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    fig.subplots_adjust(wspace=0.08)

    # Global y-range: from 0 to max(trained) + buffer
    all_means = []
    for N in NEURONS:
        for method in METHODS:
            for nb in NBACKS:
                ranks = trained.get((N, nb, method), [])
                if ranks:
                    all_means.append(np.mean(ranks))
    y_max = max(all_means) * 1.12 if all_means else 80

    for ax, N in zip(axes, NEURONS):
        for method in METHODS:
            means, stds = [], []
            for nb in NBACKS:
                ranks = trained.get((N, nb, method), [])
                if ranks:
                    means.append(np.mean(ranks))
                    stds.append(np.std(ranks, ddof=1))
                else:
                    means.append(np.nan)
                    stds.append(0.0)

            ax.plot(NBACKS, means,
                    color=METHOD_COLORS[method],
                    marker=MARKER[method],
                    lw=1.8, ms=5,
                    label=METHOD_LABELS[method])
            ax.fill_between(NBACKS,
                            np.array(means) - np.array(stds),
                            np.array(means) + np.array(stds),
                            color=METHOD_COLORS[method], alpha=0.12)

        # Random-init baseline
        baseline = init_stats[N]["mean"]
        ax.axhline(baseline, color="gray", lw=1.2, ls="--", alpha=0.8,
                   label=f"Random init rank")

        ax.set_title(f"N = {N}", fontsize=11)
        ax.set_xlabel("n-back level")
        ax.set_xticks(NBACKS)
        ax.set_xlim(0.6, 4.4)
        ax.set_ylim(0, y_max)

    axes[0].set_ylabel("Effective rank (W_rec, 90% var.)")
    axes[0].legend(fontsize=8, framealpha=0.9, loc="upper left")

    fig.suptitle("Effective rank of W_rec across n-back levels and network sizes",
                 y=1.01, fontsize=12)
    fig.tight_layout()

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {png_path.name}")
    print(f"  Saved {svg_path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# TASK 2: Five-cluster geometry across sizes and n-backs
# ═══════════════════════════════════════════════════════════════════════════════

def _load_policy(path: Path):
    from src.models.rsnn_policy import RSNNPolicy
    d = np.load(path)
    return RSNNPolicy(d["W_rec"], d["W_in"], d["W_out"])


def _collect_activity(policy, task, n_trials: int, rng) -> np.ndarray:
    """Return (total_timesteps, N) hidden-state matrix."""
    states = []
    for _ in range(n_trials):
        inputs, *_ = task.get_trial(rng=rng)
        policy.reset()
        for t in range(len(inputs)):
            policy.act(inputs[t])
            states.append(policy.h.copy())
    return np.array(states, dtype=np.float32)


def _pca_top3(activity: np.ndarray):
    """Return (projection (T,3), ev_ratio (N,), top3_var_frac)."""
    X = activity - activity.mean(axis=0)
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    ev = s ** 2
    ev_ratio = ev / ev.sum()
    top3_var = float(ev_ratio[:3].sum())
    proj = X @ Vt[:3].T       # (T, 3)
    return proj, ev_ratio, top3_var


def _kmeans_silhouette(proj: np.ndarray, k: int = 5, seed: int = 42) -> tuple:
    """Fit KMeans(k) on 2D (top-2 PCs), return (labels, silhouette_score)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    # Use top 2 PCs for 2D clustering (top 3 would require 3D silhouette)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(proj[:, :2])
    if len(set(labels)) < 2:
        return labels, float("nan")
    sil = float(silhouette_score(proj[:, :2], labels))
    return labels, sil


def task2_clustering_geometry(trained_eff_rank: dict):
    """
    Run PCA + KMeans(k=5) for each (N, n-back, method).
    Gate: flag cells where any EA method accuracy < 0.85.
    """
    print("\n" + "=" * 70)
    print("TASK 2 — Five-cluster PCA geometry")
    print("=" * 70)

    # Load accuracy from stats_10seed.json for gating
    with open(STATS_JSON) as f:
        stats = json.load(f)
    desc = stats["descriptive"]

    def get_accuracy(N, nb, method):
        key = str(("nback", nb, N))
        return desc.get(key, {}).get(method, {}).get("accuracy", {}).get("mean", None)

    from src.tasks.letter_nback import LetterNBackTask

    N_TRIALS = 8
    FIXED_SEED = 42
    rng = np.random.default_rng(FIXED_SEED)

    rows = []          # for CSV table
    scatter_data = {}  # (N, nb, method) → {proj, labels, sil, top3_var, acc, gated}

    print(f"  Running for {len(NEURONS)} sizes × {len(NBACKS)} n-backs × {len(METHODS)} methods …")

    for N in NEURONS:
        for nb in NBACKS:
            task = LetterNBackTask(n_back=nb, seq_length=20)
            # gate: True if any EA method accuracy < 0.85
            ea_accs = [get_accuracy(N, nb, m) for m in ["es", "ga", "ga_oja"]]
            ea_accs = [a for a in ea_accs if a is not None]
            gated = any(a < 0.85 for a in ea_accs) if ea_accs else False

            for method in METHODS:
                path = PUB_DIR / f"nback{nb}_neurons{N}_seed{FIXED_SEED}" / method / "weights_final.npz"
                if not path.exists():
                    print(f"    MISSING: {path.relative_to(ROOT)}")
                    continue
                policy = _load_policy(path)
                activity = _collect_activity(policy, task, N_TRIALS, rng)
                proj, ev_ratio, top3_var = _pca_top3(activity)
                labels, sil = _kmeans_silhouette(proj, k=5, seed=FIXED_SEED)
                acc = get_accuracy(N, nb, method)

                scatter_data[(N, nb, method)] = {
                    "proj": proj, "labels": labels, "sil": sil,
                    "top3_var": top3_var, "acc": acc, "gated": gated,
                    "ev_ratio": ev_ratio,
                }
                rows.append({
                    "N": N, "n_back": nb, "method": METHOD_LABELS[method],
                    "accuracy": f"{acc:.3f}" if acc is not None else "—",
                    "silhouette": f"{sil:.3f}",
                    "top3_var_pct": f"{top3_var * 100:.1f}",
                    "ea_lag_flag": "YES" if gated else "",
                })
                flag = " [EA lags]" if gated else ""
                acc_str = f"{acc:.3f}" if acc is not None else "—"
                print(f"    N={N} nback{nb} {METHOD_LABELS[method]:6s}: "
                      f"sil={sil:.3f}  top3={top3_var*100:.1f}%  "
                      f"acc={acc_str}{flag}")

    # Save CSV table
    csv_path = ANALYSIS_DIR / "clustering_table.csv"
    if _guard(csv_path) and rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["N", "n_back", "method", "accuracy",
                                               "silhouette", "top3_var_pct", "ea_lag_flag"])
            w.writeheader()
            w.writerows(rows)
        print(f"  Saved {csv_path.name}")

    # Multi-panel figure: rows=N, cols=n-back, PC1 vs PC2 scatter for BPTT
    # (BPTT is the method making the five-cluster claim)
    _task2_figure_scatter(scatter_data)
    _task2_figure_silhouette(scatter_data)

    return scatter_data, rows


def _task2_figure_scatter(scatter_data: dict):
    """3×4 panel: PC1 vs PC2 scatter for BPTT, KMeans(k=5) colouring."""
    png_path = ANALYSIS_DIR / "clustering_pca_scatter.png"
    svg_path = ANALYSIS_DIR / "clustering_pca_scatter.svg"
    if not (_guard(png_path) and _guard(svg_path)):
        return

    from matplotlib.colors import to_rgba
    CLUSTER_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for ri, N in enumerate(NEURONS):
        for ci, nb in enumerate(NBACKS):
            ax = axes[ri, ci]
            key = (N, nb, "bptt")
            if key not in scatter_data:
                ax.set_visible(False)
                continue
            d = scatter_data[key]
            proj, labels = d["proj"], d["labels"]
            gated = d["gated"]

            for k, color in enumerate(CLUSTER_COLORS):
                mask = labels == k
                ax.scatter(proj[mask, 0], proj[mask, 1],
                           c=color, s=6, alpha=0.6, rasterized=True)

            sil_str = f"sil={d['sil']:.2f}"
            top3_str = f"top3={d['top3_var']*100:.0f}%"
            ax.text(0.98, 0.98, f"{sil_str}\n{top3_str}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    color="gray")
            if gated:
                ax.text(0.02, 0.98, "EA lags",
                        transform=ax.transAxes, ha="left", va="top",
                        fontsize=7, color="red", style="italic")

            if ri == 0:
                ax.set_title(f"n-back {nb}", fontsize=10)
            if ci == 0:
                ax.set_ylabel(f"N={N}", fontsize=10)
            ax.set_xlabel("PC1" if ri == 2 else "")
            ax.tick_params(labelsize=6)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.suptitle("BPTT: PC1 vs PC2 hidden-state scatter, KMeans k=5\n"
                 "(red = EA-lag flag)", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {png_path.name}")
    print(f"  Saved {svg_path.name}")


def _task2_figure_silhouette(scatter_data: dict):
    """3×4 panel silhouette score comparison across all methods."""
    png_path = ANALYSIS_DIR / "clustering_silhouette_comparison.png"
    svg_path = ANALYSIS_DIR / "clustering_silhouette_comparison.svg"
    if not (_guard(png_path) and _guard(svg_path)):
        return

    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharey=False)

    for ri, N in enumerate(NEURONS):
        for ci, nb in enumerate(NBACKS):
            ax = axes[ri, ci]
            sils = [scatter_data.get((N, nb, m), {}).get("sil", np.nan) for m in METHODS]
            colors = [METHOD_COLORS[m] for m in METHODS]
            labels = [METHOD_LABELS[m] for m in METHODS]
            gated = scatter_data.get((N, nb, "bptt"), {}).get("gated", False)

            bars = ax.bar(labels, sils, color=colors, alpha=0.85, edgecolor="white")
            ax.set_ylim(-0.1, 0.55)
            ax.axhline(0, color="gray", lw=0.7, ls="--")
            ax.set_xticks(range(len(METHODS)))
            ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if gated:
                ax.set_facecolor("#fff0f0")

            if ri == 0:
                ax.set_title(f"n-back {nb}", fontsize=10)
            if ci == 0:
                ax.set_ylabel(f"N={N}\nSilhouette", fontsize=9)

    fig.suptitle("KMeans k=5 silhouette score on top-2 PCs (pink = EA-lag cells)",
                 y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {png_path.name}")
    print(f"  Saved {svg_path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    # TASK 1
    init_stats = task1_random_init_baseline()

    print("\nLoading per-seed trained eff_rank from pub weight files …")
    trained = _load_trained_eff_rank_per_seed()
    print(f"   Loaded {len(trained)} (N, n-back, method) cells.")

    table    = task1_comparison_table(init_stats, trained)
    sentence = task1_flag_and_sentence(init_stats)
    task1_save(init_stats, table, sentence, trained)

    # TASK 3
    task3_eff_rank_figure(trained, init_stats)

    # TASK 2
    task2_clustering_geometry(trained)

    print("\n" + "=" * 70)
    print("All analyses complete.  Outputs in analysis/")
    print("=" * 70)


if __name__ == "__main__":
    main()
