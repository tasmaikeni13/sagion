"""Summarize Stage 3C (350M 1B sweep + 10B main + 10B horizon-controlled lr=0.012) and plot results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm.run_stage3c_main import _interp_crossing, attach_relative_savings

RESULTS_DIR = Path("/home/tasma/sagion/llm/results")
PLOTS_DIR = Path("/home/tasma/sagion/llm/plots")

FAMILY_STYLE: dict[str, tuple[str, str, str, float]] = {
    "muon_pe5": ("Muon-PE5", "#4C566A", "--", 2.1),
    "normuon_pe5": ("NorMuon-PE5", "#5E81AC", "-.", 2.2),
    "bp_sagion_uniform": ("BP-SAGION Uniform", "#2E86AB", "-", 2.3),
    "bp_sagion_selective": ("BP-SAGION Selective", "#D9480F", "-", 2.6),
}

ZS9_ORDER = [
    ("arc_easy", "ARC-E"),
    ("arc_challenge", "ARC-C"),
    ("hellaswag", "Hella"),
    ("piqa", "PIQA"),
    ("winogrande", "WinoG"),
    ("sciq", "SciQ"),
    ("openbookqa", "OBQA"),
    ("boolq", "BoolQ"),
    ("lambada_openai", "LAMB"),
]

MMLU_GROUPS = [
    ("mmlu_humanities", "Humanities"),
    ("mmlu_social_sciences", "SocSci"),
    ("mmlu_stem", "STEM"),
    ("mmlu_other", "Other"),
]


def _load_json(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _hydrate_val_histories(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every record carries val_history from its per-run summary.json if omitted."""
    hydrated = []
    for rec in records:
        rec_copy = dict(rec)
        if "val_history" not in rec_copy:
            run_sum = RESULTS_DIR / rec_copy["run_name"] / "summary.json"
            if run_sum.exists():
                rec_copy["val_history"] = _load_json(run_sum).get("val_history", [])
        hydrated.append(rec_copy)
    return hydrated


def _summarize_table(title: str, records: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Optimizer':20s} {'LR':>6} | {'Val':>8} {'PPL':>7} {'dMuon(mn)':>10} {'dNM(mn)':>9} | "
        f"{'TokSave':>8} {'WallSave':>8} {'ms/st':>7} {'MFU%':>6} | "
        f"{'ZS9':>6} {'8T':>6} {'MMLU0':>6} {'MMLU5':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in records:
        d_m = r.get("delta_val_vs_muon")
        d_nm = r.get("delta_val_vs_normuon")
        ts_m = r.get("tok_save_vs_muon_pct")
        ws_m = r.get("wall_save_vs_muon_pct")
        zs9 = r["zeroshot9"]["macro_avg_primary"] * 100.0
        t8 = r["zs9_8task_no_boolq_primary"] * 100.0
        m0 = r["mmlu0"]["mmlu_acc"] * 100.0
        m5 = r["mmlu5"]["mmlu_acc"] * 100.0
        print(
            f"{r['optimizer']:20s} {r['lr']:6.3f} | {r['final_val_loss']:8.5f} {r['final_val_ppl']:7.3f} "
            f"{(f'{d_m*1000:+.2f}' if d_m is not None else 'n/a'):>10} "
            f"{(f'{d_nm*1000:+.2f}' if d_nm is not None else 'n/a'):>9} | "
            f"{(f'{ts_m:+.2f}%' if ts_m is not None else 'n/a'):>8} "
            f"{(f'{ws_m:+.2f}%' if ws_m is not None else 'n/a'):>8} "
            f"{r['steady_ms_per_step']:7.2f} {r['mfu_pct_exact_causal']:6.2f} | "
            f"{zs9:6.2f} {t8:6.2f} {m0:6.2f} {m5:6.2f}"
        )


def _plot_curves(
    sweep_recs: list[dict[str, Any]],
    main_recs: list[dict[str, Any]],
    horizon_recs: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)

    # Panel 1: 350M 1B Sweep LR sensitivity (wd=0.05 solid, wd=0.03 markers)
    for fam, (label, color, ls, lw) in FAMILY_STYLE.items():
        pts = sorted(
            [r for r in sweep_recs if r["optimizer"] == fam and abs(float(r["wd"]) - 0.05) < 1e-6],
            key=lambda x: float(x["lr"]),
        )
        if pts:
            ax1.plot(
                [p["lr"] for p in pts],
                [p["final_val_loss"] for p in pts],
                color=color,
                linestyle=ls,
                linewidth=lw,
                marker="o",
                markersize=5.0,
                label=f"{label} (wd=0.05)",
            )
        pts03 = [r for r in sweep_recs if r["optimizer"] == fam and abs(float(r["wd"]) - 0.03) < 1e-6]
        if pts03:
            ax1.scatter(
                [p["lr"] for p in pts03],
                [p["final_val_loss"] for p in pts03],
                color=color,
                marker="x",
                s=55,
                linewidths=1.8,
                label=f"{label} (wd=0.03)",
            )
    ax1.set_title("350M 1B Sweep: Val Loss vs LR", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Peak Learning Rate", fontsize=10)
    ax1.set_ylabel("Validation Loss @ 1.00B Tok (nats)", fontsize=10)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.2, ncol=1, frameon=True)

    # Panel 2: 350M x 10B Validation Curves (matched lr=0.012 + 1B-selected lr=0.018 overshoot)
    for rec in horizon_recs:
        vh = [p for p in rec.get("val_history", []) if int(p["step"]) >= 3050]
        if not vh:
            continue
        label, color, ls, lw = FAMILY_STYLE[rec["optimizer"]]
        ax2.plot(
            [p["tokens"] / 1e9 for p in vh],
            [p["val_loss"] for p in vh],
            color=color,
            linestyle=ls,
            linewidth=lw,
            marker="o",
            markersize=2.5,
            label=f"{label} (lr={rec['lr']:.3f})",
        )
    # Plot faint dotted curves for uncontrolled lr=0.018 selective baseline to show horizon shift
    for rec in main_recs:
        if rec["optimizer"] == "bp_sagion_selective" and float(rec["lr"]) > 0.015:
            vh = [p for p in rec.get("val_history", []) if int(p["step"]) >= 3050]
            if vh:
                ax2.plot(
                    [p["tokens"] / 1e9 for p in vh],
                    [p["val_loss"] for p in vh],
                    color="#D9480F",
                    linestyle=":",
                    linewidth=1.6,
                    alpha=0.65,
                    label=f"BP-SAGION Selective (1B-lr={rec['lr']:.3f} overshoot)",
                )
    ax2.set_title("350M on 10B FineWeb-Edu (Matched lr=0.012)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Tokens Seen (Billions)", fontsize=10)
    ax2.set_ylabel("Validation Cross-Entropy Loss (nats)", fontsize=10)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True)

    # Panel 3: Delta Validation Loss vs Muon-PE5 (lr=0.012) in mnats
    muon_rec = next((r for r in horizon_recs if r["optimizer"] == "muon_pe5"), None)
    if muon_rec and muon_rec.get("val_history"):
        m_vh = {int(p["step"]): float(p["val_loss"]) for p in muon_rec["val_history"]}
        ax3.axhline(0.0, color="#4C566A", linestyle="--", linewidth=1.3, label="Muon-PE5 lr=0.012 (0 mnats)")
        for rec in horizon_recs:
            if rec["optimizer"] == "muon_pe5":
                continue
            vh = [p for p in rec.get("val_history", []) if int(p["step"]) >= 1525 and int(p["step"]) in m_vh]
            if not vh:
                continue
            label, color, ls, lw = FAMILY_STYLE[rec["optimizer"]]
            xs = [p["tokens"] / 1e9 for p in vh]
            ds = [(float(p["val_loss"]) - m_vh[int(p["step"])]) * 1000.0 for p in vh]
            ax3.plot(xs, ds, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=2.8, label=f"{label} ({ds[-1]:+.2f} mnats)")
        for rec in main_recs:
            if rec["optimizer"] == "bp_sagion_selective" and float(rec["lr"]) > 0.015:
                vh = [p for p in rec.get("val_history", []) if int(p["step"]) >= 1525 and int(p["step"]) in m_vh]
                if vh:
                    xs = [p["tokens"] / 1e9 for p in vh]
                    ds = [(float(p["val_loss"]) - m_vh[int(p["step"])]) * 1000.0 for p in vh]
                    ax3.plot(xs, ds, color="#D9480F", linestyle=":", linewidth=1.5, alpha=0.65, label=f"Selective 1B-lr=0.018 ({ds[-1]:+.2f} mnats)")
    ax3.set_title("10B Validation Gain vs. Muon-PE5 (mnats)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Tokens Seen (Billions)", fontsize=10)
    ax3.set_ylabel("Delta Val Loss vs. Muon-PE5 (mnats)", fontsize=10)
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="best", fontsize=7.8, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _plot_benchmarks(horizon_recs: list[dict[str, Any]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.2), dpi=160)
    order = [f for f in ("muon_pe5", "normuon_pe5", "bp_sagion_uniform", "bp_sagion_selective") if any(r["optimizer"] == f for r in horizon_recs)]
    by_fam = {r["optimizer"]: r for r in horizon_recs}

    # Panel 1: Summary metrics at matched lr=0.012
    metrics = [
        ("ZS9 Primary", lambda r: r["zeroshot9"]["macro_avg_primary"] * 100.0),
        ("ZS9 8T (No BoolQ)", lambda r: r["zs9_8task_no_boolq_primary"] * 100.0),
        ("MMLU 0-shot", lambda r: r["mmlu0"]["mmlu_acc"] * 100.0),
        ("MMLU 5-shot", lambda r: r["mmlu5"]["mmlu_acc"] * 100.0),
    ]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(order), 1)
    for idx, fam in enumerate(order):
        r = by_fam[fam]
        label, color, _, _ = FAMILY_STYLE[fam]
        vals = [fn(r) for _, fn in metrics]
        bars = ax1.bar(x + (idx - 0.5 * (len(order) - 1)) * width, vals, width, label=label, color=color, alpha=0.92)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=9.5)
    ax1.set_ylabel("Accuracy (%)", fontsize=10)
    ax1.set_ylim(18, 56)
    ax1.set_title("350M x 10B Downstream Eval Summary (Matched lr=0.012)", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel 2: Per-task ZS9 + MMLU5 groups
    task_items = [(k, lbl, "zs") for k, lbl in ZS9_ORDER] + [(k, lbl, "m5") for k, lbl in MMLU_GROUPS]
    x2 = np.arange(len(task_items))
    for idx, fam in enumerate(order):
        r = by_fam[fam]
        label, color, _, _ = FAMILY_STYLE[fam]
        vals = []
        for k, _, kind in task_items:
            if kind == "zs":
                vals.append(r["zeroshot9"]["tasks"][k]["primary"] * 100.0)
            else:
                vals.append(r["mmlu5"]["groups"][k] * 100.0)
        ax2.bar(x2 + (idx - 0.5 * (len(order) - 1)) * width, vals, width, label=label, color=color, alpha=0.92)
    ax2.axvline(len(ZS9_ORDER) - 0.5, color="#333333", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([t[1] for t in task_items], rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Primary Metric / Accuracy (%)", fontsize=10)
    ax2.set_ylim(15, 86)
    ax2.set_title("Per-Task ZeroShot9 & MMLU 5-Shot Groups (Matched lr=0.012)", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Stage 3C 350M results and plots.")
    parser.add_argument("--allow-partial", action="store_true", help="Allow summarizing from stage3c_horizon_status.json while arms run.")
    args = parser.parse_args()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sweep_data = _load_json(RESULTS_DIR / "stage3c_sweep_summary.json")
    main_data = _load_json(RESULTS_DIR / "stage3c_main_summary.json")

    horizon_path = RESULTS_DIR / "stage3c_horizon_summary.json"
    status_path = RESULTS_DIR / "stage3c_horizon_status.json"
    if horizon_path.exists():
        horizon_data = _load_json(horizon_path)
    elif args.allow_partial and status_path.exists():
        horizon_data = _load_json(status_path)
    else:
        raise FileNotFoundError(f"Missing {horizon_path}; pass --allow-partial to inspect in-progress status.")

    sweep_recs = list(sweep_data["records"])
    main_recs = _hydrate_val_histories(list(main_data["records"]))
    horizon_recs = _hydrate_val_histories(list(horizon_data["records"]))
    attach_relative_savings(horizon_recs)

    print("=== 350M 1B SWEEP LEADERBOARD (19 ARMS) ===")
    for i, r in enumerate(sorted(sweep_recs, key=lambda x: x["final_val_loss"]), 1):
        print(
            f"{i:2d}. {r['optimizer']:20s} lr={r['lr']:5.3f} wd={r['wd']:4.2f} -> "
            f"val={r['final_val_loss']:.5f} ppl={r['final_val_ppl']:.3f} "
            f"ms={r['steady_ms_per_step']:.2f} MFU={r['mfu_pct_exact_causal']:.2f}%"
        )

    _summarize_table("350M x 10B UNCONTROLLED (1B-SWEEP SELECTED LRs)", main_recs)
    _summarize_table("350M x 10B HORIZON-CONTROLLED (MATCHED lr=0.012, wd=0.05)", horizon_recs)

    curves_png = PLOTS_DIR / "stage3c_350m_curves.png"
    bench_png = PLOTS_DIR / "stage3c_350m_benchmarks.png"
    _plot_curves(sweep_recs, main_recs, horizon_recs, curves_png)
    _plot_benchmarks(horizon_recs, bench_png)

    analysis = {
        "sweep_winners_1b": sweep_data.get("selected_hyperparams", {}),
        "main_uncontrolled_10b": [
            {k: v for k, v in r.items() if k != "val_history"} for r in main_recs
        ],
        "horizon_controlled_10b": [
            {k: v for k, v in r.items() if k != "val_history"} for r in horizon_recs
        ],
        "horizon_status": horizon_data.get("status", "complete"),
    }
    out_json = RESULTS_DIR / "stage3c_analysis.json"
    with open(out_json, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\nSaved {out_json}, {curves_png}, {bench_png}")


if __name__ == "__main__":
    main()
