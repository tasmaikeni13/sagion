"""Compile the Post-Sweep Master Leaderboard, Causal Breakdown Data, and Comparison Plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from llm.cluster import REPO_ROOT

RESULTS_DIR = REPO_ROOT / "llm" / "results"
PLOTS_DIR = REPO_ROOT / "llm" / "plots"


def main() -> None:
    with open(RESULTS_DIR / "combined_sweep_summary.json") as f:
        phase2_base = json.load(f)
    baseline_muon = phase2_base["best_muon"]
    baseline_loss = float(baseline_muon["final_val_loss"])

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Key baseline & Sagitta-LMO sweep anchors
    anchors = [
        ("sweep_m3_pe5_lr025_wd05", "baseline", "Muon-PE5 (lr=0.025, wd=0.05) [Baseline]"),
        ("sweep_m5_pe5_lr035_wd05", "baseline", "Muon-PE5 (lr=0.035, wd=0.05)"),
        ("sweep_m2_pe5_lr015_wd02", "baseline", "Muon-PE5 (lr=0.015, wd=0.02)"),
        ("sweep_s5_sagion_c85_matched", "sagion_static", "Sagitta-LMO (c=0.85, K=6, lr=0.025, wd=0.05)"),
        ("sweep_s6_sagion_c75_hot", "sagion_static", "Sagitta-LMO (c=0.75, K=6, lr=0.035, wd=0.05)"),
        ("sweep_s8_sagion_late_anneal", "sagion_static", "Sagitta-LMO (c=0.95->0.40, K=6)"),
        ("sweep_s7_sagion_c50_rms", "sagion_static", "Sagitta-LMO (c=0.50, K=6, RMS-matched)"),
    ]
    for rn, fam, lbl in anchors:
        p = RESULTS_DIR / rn / "summary.json"
        if p.exists() and rn not in seen:
            seen.add(rn)
            s = json.load(open(p))
            vh = {str(v["step"]): v["val_loss"] for v in s["val_history"]}
            th_mid = s["train_history"][len(s["train_history"]) // 2]
            th_end = s["train_history"][-1]
            rows.append({
                "run_name": rn,
                "round": "phase2_sweep",
                "family": fam,
                "label": lbl,
                "final_val_loss": s["final_val_loss"],
                "final_val_ppl": s["final_val_ppl"],
                "delta_vs_muon_pe5": s["final_val_loss"] - baseline_loss,
                "steady_ms_per_step": s["steady_ms_per_step"],
                "mfu_pct": s["mfu_pct_exact_causal"],
                "wall_sec": s["total_train_wall_sec"],
                "val_curve": {k: vh.get(k) for k in ("240", "960", "1920", "2880", "3840")},
                "mid_upd_rms": th_mid.get("upd_rms_mean"),
                "mid_w_rms": th_mid.get("w_rms_mean"),
                "end_w_rms": th_end.get("w_rms_mean"),
            })

    for round_tag, fname in [
        ("round1", "explore_round1_summary.json"),
        ("round2", "explore_round2_summary.json"),
        ("round3", "explore_round3_summary.json"),
        ("round4", "explore_round4_summary.json"),
        ("round5", "explore_round5_summary.json"),
    ]:
        fpath = RESULTS_DIR / fname
        if not fpath.exists():
            continue
        data = json.load(open(fpath))
        for arm in data["arms"]:
            rn = arm["run_name"]
            if rn in seen:
                continue
            seen.add(rn)
            s = json.load(open(RESULTS_DIR / rn / "summary.json"))
            vh = {str(v["step"]): v["val_loss"] for v in s["val_history"]}
            th_mid = s["train_history"][len(s["train_history"]) // 2]
            th_end = s["train_history"][-1]
            rows.append({
                "run_name": rn,
                "round": round_tag,
                "family": arm["family"],
                "label": arm["label"],
                "final_val_loss": s["final_val_loss"],
                "final_val_ppl": s["final_val_ppl"],
                "delta_vs_muon_pe5": s["final_val_loss"] - baseline_loss,
                "steady_ms_per_step": s["steady_ms_per_step"],
                "mfu_pct": s["mfu_pct_exact_causal"],
                "wall_sec": s["total_train_wall_sec"],
                "val_curve": {k: vh.get(k) for k in ("240", "960", "1920", "2880", "3840")},
                "mid_upd_rms": th_mid.get("upd_rms_mean"),
                "mid_w_rms": th_mid.get("w_rms_mean"),
                "end_w_rms": th_end.get("w_rms_mean"),
            })

    rows.sort(key=lambda r: r["final_val_loss"])
    master = {"baseline_muon_pe5": baseline_loss, "leaderboard": rows}
    with open(RESULTS_DIR / "post_sweep_master.json", "w") as f:
        json.dump(master, f, indent=2)

    print(f"{'Rank':>4} {'Run':<34} {'Round':<12} {'ValLoss':>9} {'Delta':>9} {'PPL':>7} {'ms/st':>6} {'MFU%':>5} {'Wall':>6}")
    for i, r in enumerate(rows, 1):
        print(
            f"{i:4d} {r['run_name']:<34} {r['round']:<12} {r['final_val_loss']:9.5f} "
            f"{r['delta_vs_muon_pe5']:+9.5f} {r['final_val_ppl']:7.3f} {r['steady_ms_per_step']:6.2f} "
            f"{r['mfu_pct']:5.2f} {r['wall_sec']:6.1f}"
        )

    # Plot top candidates vs baselines (tokens & wall-clock)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_names = [
        "sweep_m3_pe5_lr025_wd05",
        "sweep_s5_sagion_c85_matched",
        "exp_d2b_grad_rowcol",
        "exp_d1a_tilt_m025",
        "exp_d3_bandpass_fans",
        "r5_d3_bandpass_lr015",
        "r2_a1_sel_tilt_no_fans",
        "r3_sel_bandpass_no_normuon",
        "exp_d4b_layer_selective",
        "r4_d4b_lr015",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=200)
    cmap = plt.get_cmap("tab10")
    for idx, rn in enumerate(plot_names):
        p = RESULTS_DIR / rn / "summary.json"
        if not p.exists():
            continue
        s = json.load(open(p))
        vh = [v for v in s["val_history"] if v["tokens"] >= 150_000_000]
        toks = [v["tokens"] / 1e9 for v in vh]
        walls = [v["wall_sec"] / 60.0 for v in vh]
        vals = [v["val_loss"] for v in vh]
        ls = "--" if rn.startswith("sweep_") else "-"
        lw = 2.4 if rn in ("exp_d4b_layer_selective", "r3_d4b_lr030", "r3_fast_s0_d4b_k6") else 1.7
        lbl = f"{rn} ({s['final_val_loss']:.4f})"
        ax1.plot(toks, vals, linestyle=ls, linewidth=lw, marker="o", markersize=2.8, color=cmap(idx % 10), label=lbl)
        ax2.plot(walls, vals, linestyle=ls, linewidth=lw, marker="o", markersize=2.8, color=cmap(idx % 10), label=lbl)

    ax1.set_xlabel("Tokens Seen (Billions)")
    ax1.set_ylabel("Held-out Validation Loss")
    ax1.set_title("Post-Sweep Exploration: Val Loss vs. Tokens (0.15B -> 1.01B)")
    ax1.grid(True, alpha=0.25)

    ax2.set_xlabel("TPU v4-64 Training Wall-Clock Time (min)")
    ax2.set_ylabel("Held-out Validation Loss")
    ax2.set_title("Post-Sweep Exploration: Val Loss vs. Wall-Clock Time")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "post_sweep_val_curves.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
