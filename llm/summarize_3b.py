"""Analyze 125M x 3B-token comparison (Muon-PE5 vs. SAGION vs. SAGION+) and generate summary + plots."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("/home/tasma/sagion/llm/results")
PLOTS_DIR = Path("/home/tasma/sagion/llm/plots")


def _interp_crossing(val_history: list[dict[str, Any]], target_loss: float) -> dict[str, float] | None:
    """First crossing of target_loss in (step, tokens, wall_sec) via linear interpolation."""
    for i in range(1, len(val_history)):
        p0, p1 = val_history[i - 1], val_history[i]
        y0, y1 = float(p0["val_loss"]), float(p1["val_loss"])
        if y0 > target_loss >= y1 and (y0 - y1) > 0:
            frac = (y0 - target_loss) / (y0 - y1)
            step = float(p0["step"]) + frac * (float(p1["step"]) - float(p0["step"]))
            tok = float(p0["tokens"]) + frac * (float(p1["tokens"]) - float(p0["tokens"]))
            wall = float(p0["wall_sec"]) + frac * (float(p1["wall_sec"]) - float(p0["wall_sec"]))
            return {"step": step, "tokens": tok, "wall_sec": wall}
    return None


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    run_names = [
        ("Muon-PE5 (lr=0.025, wd=0.05)", "main_3b_muon_pe5"),
        ("BP-SAGION Uniform (c=0.90, p=0.25)", "main_3b_bp_sagion_uniform"),
        ("BP-SAGION Selective + MLP NorMuon", "main_3b_bp_sagion_selective"),
    ]
    sums = {name: json.load(open(RESULTS_DIR / rn / "summary.json")) for name, rn in run_names}
    logs = {}
    for name, rn in run_names:
        with open(RESULTS_DIR / rn / "train_log.jsonl") as f:
            logs[name] = [json.loads(line) for line in f]

    base_name = run_names[0][0]
    base_s = sums[base_name]
    base_vh = base_s["val_history"]
    base_final = float(base_s["final_val_loss"])
    base_best = float(base_s["best_val_loss"])
    base_tok = float(base_s["total_tokens"])
    base_wall = float(base_s["total_train_wall_sec"])

    # Build 1B refs for scaling table
    refs_1b = {}
    for label, rn in [
        ("Muon-PE5", "sweep_m3_pe5_lr025_wd05"),
        ("BP-SAGION Uniform", "r5_d3_bandpass_lr015"),
        ("BP-SAGION Selective", "r4_d4b_lr015"),
    ]:
        s = json.load(open(RESULTS_DIR / rn / "summary.json"))
        refs_1b[label] = {
            "final_val_loss": float(s["final_val_loss"]),
            "final_val_ppl": float(s["final_val_ppl"]),
            "steady_ms_per_step": float(s["steady_ms_per_step"]),
            "wall_sec": float(s["total_train_wall_sec"]),
            "mfu_pct": float(s["mfu_pct_exact_causal"]),
            "val_history": s["val_history"],
        }

    # Trajectory table across common eval steps
    print("=== 0B -> 3B VALIDATION TRAJECTORY ===")
    hdr = f"{'step':>6} {'tok(B)':>7} | {'Muon-PE5':>10} | {'SAGION':>10} {'d(SAG)':>9} | {'SAGION+':>10} {'d(SAG+)':>9}"
    print(hdr)
    print("-" * len(hdr))
    traj_rows = []
    for idx in range(len(base_vh)):
        st = int(base_vh[idx]["step"])
        tok_b = float(base_vh[idx]["tokens"]) / 1e9
        v_b = float(base_vh[idx]["val_loss"])
        v_u = float(sums[run_names[1][0]]["val_history"][idx]["val_loss"])
        v_s = float(sums[run_names[2][0]]["val_history"][idx]["val_loss"])
        print(f"{st:6d} {tok_b:7.3f} | {v_b:10.5f} | {v_u:10.5f} {v_u - v_b:+9.5f} | {v_s:10.5f} {v_s - v_b:+9.5f}")
        traj_rows.append({
            "step": st,
            "tokens": int(base_vh[idx]["tokens"]),
            "muon_pe5": v_b,
            "bp_uniform": v_u,
            "bp_selective": v_s,
            "delta_uniform": v_u - v_b,
            "delta_selective": v_s - v_b,
        })

    # Compute metrics, efficiency crossings, and dynamics
    report: dict[str, Any] = {"runs": {}, "trajectory": traj_rows, "scaling_1b_to_3b": {}}
    print("\n=== FINAL 3B SUMMARY & ISO-LOSS COMPUTE SAVINGS ===")
    for name, rn in run_names:
        s = sums[name]
        lg = logs[name]
        mid = next(x for x in lg if x["step"] >= 5760)
        end = lg[-1]
        cross_final = _interp_crossing(s["val_history"], base_final)
        cross_best = _interp_crossing(s["val_history"], base_best)
        tok_save_pct = (1.0 - cross_final["tokens"] / base_tok) * 100.0 if cross_final else 0.0
        wall_save_pct = (1.0 - cross_final["wall_sec"] / base_wall) * 100.0 if cross_final else 0.0
        entry = {
            "run_name": rn,
            "final_val_loss": float(s["final_val_loss"]),
            "final_val_ppl": float(s["final_val_ppl"]),
            "best_val_loss": float(s["best_val_loss"]),
            "delta_vs_muon": float(s["final_val_loss"]) - base_final,
            "steady_ms_per_step": float(s["steady_ms_per_step"]),
            "median_logged_step_ms": float(s["median_logged_step_ms"]),
            "steady_tokens_per_sec": float(s["steady_tokens_per_sec"]),
            "mfu_pct_exact_causal": float(s["mfu_pct_exact_causal"]),
            "total_train_wall_sec": float(s["total_train_wall_sec"]),
            "compile_sec": float(s["compile_sec"]),
            "mid_dynamics": {
                "step": mid["step"],
                "c_t": mid["c_t_mean"],
                "rho_bar": mid["rho_bar_mean"],
                "polar_frac": mid["polar_frac_mean"],
                "denom_min": mid["denom_min"],
                "mu0_mean": mid["mu0_mean"],
                "upd_rms": mid["upd_rms_mean"],
                "w_rms": mid["w_rms_mean"],
                "grad_norm": mid["grad_norm"],
            },
            "end_dynamics": {
                "step": end["step"],
                "c_t": end["c_t_mean"],
                "rho_bar": end["rho_bar_mean"],
                "polar_frac": end["polar_frac_mean"],
                "denom_min": end["denom_min"],
                "mu0_mean": end["mu0_mean"],
                "upd_rms": end["upd_rms_mean"],
                "w_rms": end["w_rms_mean"],
                "grad_norm": end["grad_norm"],
            },
            "match_muon_final": cross_final,
            "match_muon_best": cross_best,
            "token_savings_vs_muon_pct": tok_save_pct,
            "wall_savings_vs_muon_pct": wall_save_pct,
        }
        report["runs"][name] = entry
        print(
            f"{name:34s}: val={entry['final_val_loss']:.5f} ({entry['delta_vs_muon']:+.5f}), "
            f"ppl={entry['final_val_ppl']:.3f}, ms={entry['steady_ms_per_step']:.2f}, "
            f"wall={entry['total_train_wall_sec']:.1f}s, MFU={entry['mfu_pct_exact_causal']:.2f}% | "
            f"iso-Muon tok_save={tok_save_pct:.2f}%, wall_save={wall_save_pct:.2f}%"
        )

    # 1B crossing comparison
    b1_final = refs_1b["Muon-PE5"]["final_val_loss"]
    b1_tok = float(refs_1b["Muon-PE5"]["val_history"][-1]["tokens"])
    b1_wall = refs_1b["Muon-PE5"]["wall_sec"]
    for label, r3_name in [("BP-SAGION Uniform", run_names[1][0]), ("BP-SAGION Selective", run_names[2][0])]:
        c1 = _interp_crossing(refs_1b[label]["val_history"], b1_final)
        d1 = refs_1b[label]["final_val_loss"] - b1_final
        d3 = report["runs"][r3_name]["delta_vs_muon"]
        report["scaling_1b_to_3b"][label] = {
            "delta_1b": d1,
            "delta_3b": d3,
            "delta_gain_ratio": d3 / d1,
            "tok_save_1b_pct": (1.0 - c1["tokens"] / b1_tok) * 100.0 if c1 else 0.0,
            "wall_save_1b_pct": (1.0 - c1["wall_sec"] / b1_wall) * 100.0 if c1 else 0.0,
            "tok_save_3b_pct": report["runs"][r3_name]["token_savings_vs_muon_pct"],
            "wall_save_3b_pct": report["runs"][r3_name]["wall_savings_vs_muon_pct"],
        }
        print(
            f"[Scaling 1B->3B] {label:20s}: delta_1B={d1:+.5f} -> delta_3B={d3:+.5f} ({d3/d1:.2f}x) | "
            f"tok_save: {report['scaling_1b_to_3b'][label]['tok_save_1b_pct']:.1f}% -> "
            f"{report['scaling_1b_to_3b'][label]['tok_save_3b_pct']:.1f}%"
        )

    with open(RESULTS_DIR / "main_3b_analysis.json", "w") as f:
        json.dump(report, f, indent=2)

    # Generate 2-panel comparison figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    styles = [
        (run_names[0][0], "#4C566A", "--", 2.1, "Muon-PE5 (lr=0.025)"),
        (run_names[1][0], "#2E86AB", "-", 2.2, "SAGION (c=0.90, p=0.25)"),
        (run_names[2][0], "#D9480F", "-", 2.6, "SAGION+ (Role-Selective + MLP NorMuon)"),
    ]

    # Panel 1: 0.25B -> 3.0B validation loss trajectory (log/linear zoom from step 954 onward)
    for name, color, ls, lw, lbl in styles:
        vh = [p for p in sums[name]["val_history"] if p["step"] >= 954]
        xs = [p["tokens"] / 1e9 for p in vh]
        ys = [p["val_loss"] for p in vh]
        ax1.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.0, label=lbl)

    # Annotate crossing horizontal line from Muon final
    ax1.axhline(base_final, color="#4C566A", linestyle=":", linewidth=1.2, alpha=0.8)
    for name, color, lbl_short, xy_t in [
        (run_names[1][0], "#2E86AB", "SAGION", (2.36, 2.905)),
        (run_names[2][0], "#D9480F", "SAGION+", (1.38, 2.752)),
    ]:
        cr = report["runs"][name]["match_muon_final"]
        if cr:
            xt = cr["tokens"] / 1e9
            ax1.scatter([xt], [base_final], color=color, zorder=5, s=45)
            save = report["runs"][name]["token_savings_vs_muon_pct"]
            ax1.annotate(
                f"{lbl_short} matches Muon\n@{xt:.2f}B (-{save:.1f}% tok)",
                xy=(xt, base_final),
                xytext=xy_t,
                arrowprops=dict(arrowstyle="->", color=color, lw=1.1),
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )
    ax1.set_title("125M Llama on FineWeb-Edu (3.004B Tokens, 32x TPU v4)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Tokens Seen (Billions)", fontsize=10)
    ax1.set_ylabel("Validation Cross-Entropy Loss (nats)", fontsize=10)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 2: Gap vs Muon-PE5 across 0.25B -> 3.0B tokens
    xs_all = [r["tokens"] / 1e9 for r in traj_rows if r["step"] >= 954]
    d_uni = [r["delta_uniform"] * 1000.0 for r in traj_rows if r["step"] >= 954]
    d_sel = [r["delta_selective"] * 1000.0 for r in traj_rows if r["step"] >= 954]
    ax2.axhline(0.0, color="#4C566A", linestyle="--", linewidth=1.3, label="Muon-PE5 Baseline (0 mnats)")
    ax2.plot(xs_all, d_uni, color="#2E86AB", linewidth=2.2, marker="s", markersize=3.2, label="SAGION vs. Muon")
    ax2.plot(xs_all, d_sel, color="#D9480F", linewidth=2.6, marker="o", markersize=3.5, label="SAGION+ vs. Muon")
    ax2.annotate(
        f"{d_uni[-1]:.2f} mnats\n({sums[run_names[1][0]]['final_val_loss']:.5f})",
        xy=(xs_all[-1], d_uni[-1]),
        xytext=(2.38, -14.0),
        arrowprops=dict(arrowstyle="->", color="#2E86AB", lw=1.1),
        fontsize=8.5,
        color="#2E86AB",
        fontweight="bold",
    )
    ax2.annotate(
        f"{d_sel[-1]:.2f} mnats\n({sums[run_names[2][0]]['final_val_loss']:.5f})",
        xy=(xs_all[-1], d_sel[-1]),
        xytext=(2.36, -46.5),
        arrowprops=dict(arrowstyle="->", color="#D9480F", lw=1.1),
        fontsize=8.5,
        color="#D9480F",
        fontweight="bold",
    )
    ax2.set_ylim(-68, 5)
    ax2.set_title("Validation Gain Over Muon-PE5 (mnats, Lower Is Better)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Tokens Seen (Billions)", fontsize=10)
    ax2.set_ylabel("Delta Validation Loss vs. Muon-PE5 (mnats)", fontsize=10)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.02, 0.94), fontsize=8.5, frameon=True)

    plt.tight_layout()
    out_png = PLOTS_DIR / "main_3b_val_curves.png"
    plt.savefig(out_png)
    plt.close(fig)
    print(f"\nSaved {RESULTS_DIR / 'main_3b_analysis.json'} and {out_png}")


if __name__ == "__main__":
    main()
