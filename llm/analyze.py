"""Plot and summarize 125M Llama pretraining sweep and main run results from saved JSON logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm.cluster import REPO_ROOT

RESULTS_DIR = REPO_ROOT / "llm" / "results"
PLOTS_DIR = REPO_ROOT / "llm" / "plots"


def _load_run(run_name: str) -> dict[str, Any]:
    with open(RESULTS_DIR / run_name / "summary.json", "r") as f:
        return json.load(f)


def plot_sweep(summary_filename: str = "sweep_summary.json") -> None:
    sweep_path = RESULTS_DIR / summary_filename
    if not sweep_path.exists():
        print(f"No {summary_filename} found yet.")
        return
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(sweep_path, "r") as f:
        sweep = json.load(f)

    arms = sweep["arms"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=200)

    muon_colors = ["#1f77b4", "#2b5c8f", "#17becf", "#6baed6", "#08306b", "#4292c6"]
    sagion_colors = ["#d62728", "#e6550d", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#a50f15"]
    mi, si = 0, 0

    for arm in arms:
        s = _load_run(arm["run_name"])
        vh = s["val_history"]
        toks_b = [v["tokens"] / 1e9 for v in vh if v["tokens"] > 0]
        walls = [v["wall_sec"] / 60.0 for v in vh if v["tokens"] > 0]
        vloss = [v["val_loss"] for v in vh if v["tokens"] > 0]
        if arm["family"] == "muon":
            col = muon_colors[mi % len(muon_colors)]
            ls = "--"
            mi += 1
        else:
            col = sagion_colors[si % len(sagion_colors)]
            ls = "-"
            si += 1
        lbl = f"{arm['label']} ({arm['final_val_loss']:.4f})"
        ax1.plot(toks_b, vloss, linestyle=ls, marker="o", markersize=3, linewidth=1.8, color=col, label=lbl)
        ax2.plot(walls, vloss, linestyle=ls, marker="o", markersize=3, linewidth=1.8, color=col, label=lbl)

    ax1.set_xlabel("Tokens Seen (Billions)")
    ax1.set_ylabel("Held-out Validation Loss")
    ax1.set_title("1B Sweep: Validation Loss vs. Tokens")
    ax1.grid(True, alpha=0.25)

    ax2.set_xlabel("TPU v4-64 Training Wall-Clock Time (min)")
    ax2.set_ylabel("Held-out Validation Loss")
    ax2.set_title("1B Sweep: Validation Loss vs. Wall-Clock Time")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sweep_val_curves.png")
    plt.close(fig)

    # Diagnostics plot for Sagitta-LMO / SAGION arms
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), dpi=200)
    si = 0
    for arm in arms:
        if arm["family"] != "sagion":
            continue
        s = _load_run(arm["run_name"])
        th = s["train_history"]
        toks_b = [r["tokens"] / 1e9 for r in th]
        col = sagion_colors[si % len(sagion_colors)]
        si += 1
        axes[0, 0].plot(toks_b, [r["c_t_mean"] for r in th], color=col, label=arm["label"])
        axes[0, 1].plot(toks_b, [r["rho_bar_mean"] for r in th], color=col, label=arm["label"])
        axes[1, 0].plot(toks_b, [r["polar_frac_mean"] for r in th], color=col, label=arm["label"])
        axes[1, 1].plot(toks_b, [r["tilde_lam_mean"] for r in th], color=col, label=arm["label"])

    axes[0, 0].set_title("Effective Spectral Budget Ratio c_t")
    axes[0, 1].set_title("Signed Gradient-Momentum Coherence rho_bar")
    axes[1, 0].set_title("FANS Polar Trace Fraction (ideal=1.0)")
    axes[1, 1].set_title("Normalized Dual Multiplier tilde_lambda")
    for ax in axes.flat:
        ax.set_xlabel("Tokens (Billions)")
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sweep_diagnostics.png")
    plt.close(fig)
    print(f"Saved sweep plots to {PLOTS_DIR}")


if __name__ == "__main__":
    plot_sweep()
