#!/usr/bin/env python3
"""Generate publication-grade 300 DPI PNG figures for the SAGION paper directly from saved JSON/JSONL logs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

REPO_ROOT = Path("/home/tasma/sagion")
LLM_RESULTS = REPO_ROOT / "llm" / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"

# Colorblind-friendly Okabe-Ito / high-contrast academic palette
COLORS = {
    "muon_pe5": "#4C566A",      # Neutral slate gray
    "normuon_pe5": "#0072B2",   # Blue
    "sagitta_lmo": "#009E73",   # Bluish green
    "top_tilt": "#CC79A7",      # Reddish purple
    "sagion": "#E69F00",        # Amber / Orange
    "sagion_plus": "#D55E00",   # Vermilion / Burnt orange
}

OPT_STYLE = {
    "muon_pe5": ("Muon-PE5", "#4C566A", "--", 2.0),
    "normuon_pe5": ("NorMuon-PE5", "#0072B2", "-.", 2.1),
    "bp_sagion_uniform": ("SAGION", "#009E73", "-", 2.3),
    "bp_sagion_selective": ("SAGION+", "#D55E00", "-", 2.6),
}


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "-",
    })


def _load_json(path: Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Figure 1: Exact Spectral Transfer Curves & Sagitta Unit Ball Geometry
# ---------------------------------------------------------------------------
def make_fig1_spectral_transfer() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Exact singular-value transfer curves (lambda=0.08, delta=0.05, p=0.25)
    lam = 0.08
    delta = 0.05
    p = 0.25
    sigma = np.logspace(-3, 0.4, 800)

    coeff = [-p, 0.0, (lam ** 2) * (1.0 - p), (lam ** 2) * delta]
    roots = np.roots(coeff)
    sigma_star = float(np.real(roots[(np.abs(np.imag(roots)) < 1e-9) & (np.real(roots) > 0)][0]))

    def g_bp(s: np.ndarray | float) -> np.ndarray | float:
        return (s / np.sqrt(s ** 2 + lam ** 2)) * ((s + delta) ** (-p))

    g_peak = float(g_bp(sigma_star))
    t_peak = float((sigma_star + delta) ** (-p))

    y_muon = np.ones_like(sigma)
    y_sagitta = sigma / np.sqrt(sigma ** 2 + lam ** 2)
    y_tilt = ((sigma + delta) ** (-p)) / t_peak
    y_sagion = g_bp(sigma) / g_peak

    ax1.axvspan(1e-3, lam, color="#4C566A", alpha=0.07)
    ax1.axvspan(lam, 0.35, color="#009E73", alpha=0.07)
    ax1.axvspan(0.35, 10 ** 0.4, color="#D55E00", alpha=0.06)

    ax1.plot(sigma, y_muon, color=COLORS["muon_pe5"], ls="--", lw=2.0, label=r"Muon ($s(\sigma)\equiv 1$)")
    ax1.plot(sigma, y_sagitta, color=COLORS["sagitta_lmo"], ls="-.", lw=2.1,
             label=r"Sagitta-LMO ($\sigma/\sqrt{\sigma^2+\lambda^2}$)")
    ax1.plot(sigma, y_tilt, color=COLORS["top_tilt"], ls=":", lw=2.3,
             label=r"Top-Tilt Only ($(\sigma+\delta)^{-p}$, norm.)")
    ax1.plot(sigma, y_sagion, color=COLORS["sagion_plus"], ls="-", lw=2.6,
             label=r"SAGION Band-Pass ($g_{\lambda,\delta,p}(\sigma)$)")

    ax1.scatter([sigma_star], [1.0], color=COLORS["sagion_plus"], s=48, zorder=6)
    ax1.annotate(
        rf"Passband peak $\sigma_*={sigma_star:.3f}$",
        xy=(sigma_star, 1.0),
        xytext=(sigma_star * 1.45, 1.15),
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["sagion_plus"],
        arrowprops=dict(arrowstyle="->", color=COLORS["sagion_plus"], lw=1.1),
    )

    ax1.text(0.0085, 1.13, "Stochastic Tail\n(Zeroed by SAGION)", fontsize=7.8, ha="center", color="#333333")
    ax1.text(0.165, 0.14, "Signal Passband", fontsize=7.8, ha="center", color="#006B4E", fontweight="bold")
    ax1.text(1.15, 0.14, "Sharp Outliers\n" + r"(Attenuated $\propto \sigma^{-p}$)", fontsize=7.8, ha="center", color="#A04000")

    ax1.set_xscale("log")
    ax1.set_xlim(1e-3, 10 ** 0.4)
    ax1.set_ylim(-0.04, 1.48)
    ax1.set_xlabel(r"Normalized Singular Value $\sigma$ (log scale)")
    ax1.set_ylabel(r"Normalized Spectral Transfer $s(\sigma)$")
    ax1.set_title(r"A. Spectral Transfer Curves ($\lambda=0.08,\,\delta=0.05,\,p=0.25$)")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.22), fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel B: 2D Singular-Value Unit Balls via smooth polar contour psi(r*cos(theta), r*sin(theta)) = kappa
    theta = np.linspace(0, 2 * np.pi, 1440)
    sq_x = np.array([-1, 1, 1, -1, -1])
    sq_y = np.array([-1, -1, 1, 1, -1])
    ax2.plot(sq_x, sq_y, color=COLORS["muon_pe5"], ls="--", lw=1.9, label=r"Muon $\mathcal{B}_{S_\infty}(1)$ (corners $(1,1)$)")
    ax2.plot(np.cos(theta), np.sin(theta), color="#0072B2", ls=":", lw=1.9, label=r"Norm. SGD $\mathcal{B}_{S_2}(1)$")

    def plot_sagitta_ball(kappa: float, color: str, ls: str, lw: float, label: str) -> None:
        # For each polar angle theta, solve phi(r|cos|) + phi(r|sin|) = kappa by vectorized bisection on [0, min(1/|cos|, 1/|sin|)]
        ac = np.abs(np.cos(theta))
        as_ = np.abs(np.sin(theta))
        r_hi = np.minimum(1.0 / np.maximum(ac, 1e-12), 1.0 / np.maximum(as_, 1e-12))
        r_lo = np.zeros_like(theta)
        for _ in range(45):
            r_mid = 0.5 * (r_lo + r_hi)
            s1 = np.minimum(1.0, r_mid * ac)
            s2 = np.minimum(1.0, r_mid * as_)
            psi = (1.0 - np.sqrt(np.maximum(0.0, 1.0 - s1 ** 2))) + (1.0 - np.sqrt(np.maximum(0.0, 1.0 - s2 ** 2)))
            r_lo = np.where(psi <= kappa, r_mid, r_lo)
            r_hi = np.where(psi > kappa, r_mid, r_hi)
        r_b = 0.5 * (r_lo + r_hi)
        xs = r_b * np.cos(theta)
        ys = r_b * np.sin(theta)
        ax2.plot(xs, ys, color=color, ls=ls, lw=lw, label=label)

    plot_sagitta_ball(0.45, "#009E73", "-.", 2.0, r"Sagitta $\mathcal{B}_\kappa$ ($\kappa=0.45$, tight)")
    plot_sagitta_ball(1.00, "#E69F00", "-", 2.3, r"Sagitta $\mathcal{B}_\kappa$ ($\kappa=1.00$)")
    plot_sagitta_ball(1.50, "#D55E00", "-", 2.3, r"Sagitta $\mathcal{B}_\kappa$ ($\kappa=1.50$)")

    ax2.scatter([1.0], [1.0], color=COLORS["muon_pe5"], s=42, zorder=6)
    ax2.annotate("Full-rank noise\ncorner (1, 1)", xy=(1.0, 1.0), xytext=(0.38, 1.13),
                 fontsize=7.8, color="#333333",
                 arrowprops=dict(arrowstyle="->", color="#4C566A", lw=1.0))

    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-1.25, 1.25)
    ax2.set_ylim(-1.25, 1.38)
    ax2.set_xlabel(r"Singular Value $s_1$")
    ax2.set_ylabel(r"Singular Value $s_2$")
    ax2.set_title(r"B. 2D Singular-Value Unit Balls ($r=2$)")
    ax2.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92, ncol=1)

    fig.tight_layout()
    out = OUT_DIR / "fig1_spectral_transfer.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Transformer Curvature & EoS Cosine Diagnostics (125M Checkpoints)
# ---------------------------------------------------------------------------
def make_fig2_curvature_diagnostics() -> Path:
    diag = _load_json(LLM_RESULTS / "diag_step1" / "summary.json")
    s3840 = diag["step_03840.npz"]
    hvp = s3840["hvp_band_curvature"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.7))

    bands_labels = [b["band"] for b in hvp["L5.wv"]]
    x = np.arange(len(bands_labels))
    specs = [
        ("L5.wv", "Attn V (L5)", "#D55E00", "o-"),
        ("L5.wo", "Attn O (L5)", "#E69F00", "s-"),
        ("L5.wq", "Attn Q (L5)", "#0072B2", "^--"),
        ("L5.w_down", "MLP Down (L5)", "#009E73", "D-."),
        ("L5.w_gate", "MLP Gate (L5)", "#CC79A7", "v:"),
    ]
    for key, lbl, col, fmt in specs:
        vals = [max(float(b["curv_per_mode"]), 1e-7) for b in hvp[key]]
        ax1.plot(x, vals, fmt, color=col, lw=2.0, markersize=5.2, label=lbl)

    wv_top = hvp["L5.wv"][0]["curv_per_mode"]
    wv_b1 = hvp["L5.wv"][1]["curv_per_mode"]
    wo_top = hvp["L5.wo"][0]["curv_per_mode"]
    wo_mid = hvp["L5.wo"][2]["curv_per_mode"]
    ax1.annotate(
        f"Top 0:4 / 4:16\n= {wv_top/wv_b1:.0f}x (V)\nTop / Mid\n= {wo_top/wo_mid:.0f}x (O)",
        xy=(0, wv_top),
        xytext=(1.35, 0.055),
        fontsize=7.8,
        fontweight="bold",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec="#D55E00", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.1),
    )

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(bands_labels, rotation=20, ha="right")
    ax1.set_xlabel("Singular-Value Spectral Band")
    ax1.set_ylabel("Hessian Curvature per Mode (log)")
    ax1.set_title("A. Spectral Curvature Concentration (125M, L5)")
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True)

    roles = [("wq", "Q"), ("wk", "K"), ("wv", "V"), ("wo", "O"), ("w_gate", "Gate"), ("w_up", "Up"), ("w_down", "Down")]
    ckpts = [("step_01920.npz", "0.50B Tok", "#0072B2"),
             ("step_02880.npz", "0.75B Tok", "#009E73"),
             ("step_03840.npz", "1.00B Tok", "#D55E00")]
    xr = np.arange(len(roles))
    w = 0.25
    for idx, (ck, clbl, col) in enumerate(ckpts):
        chvp = diag[ck]["hvp_band_curvature"]
        vals = [chvp[f"L5.{rk}"][0]["curv_per_mode"] for rk, _ in roles]
        ax2.bar(xr + (idx - 1) * w, vals, width=w, color=col, alpha=0.9, label=clbl)

    v_s3 = diag["step_03840.npz"]["hvp_band_curvature"]["L5.wv"][0]["curv_per_mode"]
    g_s3 = diag["step_03840.npz"]["hvp_band_curvature"]["L5.w_gate"][0]["curv_per_mode"]
    v_s1 = diag["step_01920.npz"]["hvp_band_curvature"]["L5.wv"][0]["curv_per_mode"]
    g_s1 = diag["step_01920.npz"]["hvp_band_curvature"]["L5.w_gate"][0]["curv_per_mode"]
    ax2.annotate(
        f"V vs. Gate top curvature:\n{v_s1/g_s1:.0f}x (0.5B) -> {v_s3/g_s3:.0f}x (1.0B)",
        xy=(2.25, v_s3),
        xytext=(3.1, 0.095),
        fontsize=7.6,
        fontweight="bold",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F5F8FF", ec="#0072B2", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
    )
    ax2.axvline(3.5, color="#4C566A", ls=":", lw=1.2)
    ax2.text(1.5, 0.26, "Attention", ha="center", fontsize=8.5, fontweight="bold", color="#333333")
    ax2.text(5.0, 0.26, "MLP", ha="center", fontsize=8.5, fontweight="bold", color="#333333")

    ax2.set_yscale("log")
    ax2.set_ylim(2e-4, 0.45)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([lbl for _, lbl in roles])
    ax2.set_xlabel("Layer 5 Weight Matrix Role")
    ax2.set_ylabel("Top-Band (0:4) Curvature (log)")
    ax2.set_title("B. Attention vs. MLP Top Curvature Gap")
    ax2.legend(loc="lower right", fontsize=7.4, frameon=True)

    log_1b = _load_jsonl(LLM_RESULTS / "sweep_s5_sagion_c85_matched" / "train_log.jsonl")
    log_3b = _load_jsonl(LLM_RESULTS / "stage3b_bp_sagion_uniform_s42" / "train_log.jsonl")

    t1 = [r["tokens"] / 1e9 for r in log_1b]
    rho1 = [r["rho_bar_mean"] for r in log_1b]
    t3 = [r["tokens"] / 1e9 for r in log_3b if r["tokens"] <= 1.05e9]
    rho3 = [r["rho_bar_mean"] for r in log_3b if r["tokens"] <= 1.05e9]

    ax3.axhline(0.0, color="#222222", ls="--", lw=1.2)
    ax3.axhspan(-0.40, 0.0, color="#D55E00", alpha=0.06)
    ax3.plot(t1, rho1, color=COLORS["sagitta_lmo"], lw=2.0, label=r"1B Run (Sagitta-LMO, $\mathrm{lr}=0.025$)")
    ax3.plot(t3, rho3, color=COLORS["sagion_plus"], lw=2.0, ls="-.", label=r"3B Run (SAGION, $\mathrm{lr}=0.015$, first 1B)")

    gv = s3840["grad_var_and_anisotropy"]
    cos_v = gv["attn"]["wv"]["mean_cos_M_Gval"]
    cos_m = gv["mlp"]["w_gate"]["mean_cos_M_Gval"]
    ax3.scatter([1.0, 1.0], [cos_v, cos_m], color=["#D55E00", "#0072B2"], s=45, zorder=6)
    ax3.annotate(rf"$\cos(M, G_{{val}})$ @ 1B:" + f"\nAttn V: {cos_v:.3f}\nMLP Gate: {cos_m:.3f}",
                 xy=(1.0, cos_v), xytext=(0.45, -0.34),
                 fontsize=7.5, color="#333333",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#4C566A", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color="#4C566A", lw=1.0))

    ax3.set_xlim(0.0, 1.04)
    ax3.set_ylim(-0.38, 0.28)
    ax3.set_xlabel("Training Tokens (Billions)")
    ax3.set_ylabel(r"Signed Momentum Cosine $\bar{\rho}_t$")
    ax3.set_title("C. EoS Curvature Bounce & Cosine Inversion")
    ax3.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "fig2_curvature_diagnostics.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: 125M x 1B Causal Ablation Waterfall & Knockouts
# ---------------------------------------------------------------------------
def make_fig3_125m_ablations() -> Path:
    ps = _load_json(LLM_RESULTS / "post_sweep_master.json")
    sa = _load_json(LLM_RESULTS / "stepA_summary.json")
    by_name = {r["run_name"]: r for r in ps["leaderboard"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))

    prog_items = [
        ("Muon-PE5\n(lr=0.025)", by_name["sweep_m3_pe5_lr025_wd05"]["delta_vs_muon_pe5"] * 1000.0, "#4C566A"),
        ("Sagitta-LMO\n(c=0.85)", by_name["sweep_s5_sagion_c85_matched"]["delta_vs_muon_pe5"] * 1000.0, "#009E73"),
        ("Top-Tilt Only\n(p=0.25)", by_name["exp_d1a_tilt_m025"]["delta_vs_muon_pe5"] * 1000.0, "#CC79A7"),
        ("SAGION\n(lr=0.025)", by_name["exp_d3_bandpass_fans"]["delta_vs_muon_pe5"] * 1000.0, "#E69F00"),
        ("SAGION\n(lr=0.015)", by_name["r5_d3_bandpass_lr015"]["delta_vs_muon_pe5"] * 1000.0, "#0072B2"),
        ("SAGION+\n(lr=0.015)", by_name["r4_d4b_lr015"]["delta_vs_muon_pe5"] * 1000.0, "#D55E00"),
    ]
    x1 = np.arange(len(prog_items))
    vals1 = [v for _, v, _ in prog_items]
    cols1 = [c for _, _, c in prog_items]
    bars1 = ax1.bar(x1, vals1, width=0.62, color=cols1, edgecolor="#222222", linewidth=0.6, alpha=0.92)
    ax1.axhline(0.0, color="#222222", lw=1.0)
    add_sum = vals1[1] + vals1[2]
    ax1.axhline(add_sum, color="#555555", ls=":", lw=1.3, label=f"Additive sum ({add_sum:.2f} mn)")

    for b, v in zip(bars1, vals1):
        y_txt = v - 0.85 if v < 0 else 0.45
        va = "top" if v < 0 else "bottom"
        ax1.text(b.get_x() + b.get_width() / 2.0, y_txt, f"{v:+.2f}", ha="center", va=va, fontsize=8.2, fontweight="bold")

    ax1.annotate(
        "2.5x synergy @ lr=0.025\n(3.5x @ tuned lr=0.015)",
        xy=(3, vals1[3]),
        xytext=(1.6, -16.8),
        fontsize=7.8,
        fontweight="bold",
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8E7", ec="#E69F00", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#E69F00", lw=1.1),
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for lbl, _, _ in prog_items], fontsize=8.2)
    ax1.set_ylim(-25.8, 2.5)
    ax1.set_ylabel(r"$\Delta$ Validation Loss vs. Muon-PE5 (mnats)")
    ax1.set_title("A. Causal Band-Pass Progression (125M x 1B)")
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    loss_d4b_025 = by_name["exp_d4b_layer_selective"]["final_val_loss"]
    knockouts = [
        ("Drop MLP Row-Norm\n(vs. SAGION+ @ 0.025)", (by_name["r3_sel_bandpass_no_normuon"]["final_val_loss"] - loss_d4b_025) * 1000.0, "#0072B2"),
        ("Single-Polar B_fans\n(vs. SAGION @ 0.015)", (sa["sp_uniform"]["final_val_loss"] - sa["ref_uniform"]["val_loss"]) * 1000.0, "#009E73"),
        ("Single-Polar B_fans\n(vs. SAGION+ @ 0.015)", (sa["sp_selective"]["final_val_loss"] - sa["ref_selective"]["val_loss"]) * 1000.0, "#E69F00"),
        ("Drop FANS Tail Trim\n(vs. SAGION+ @ 0.025)", (by_name["r2_a1_sel_tilt_no_fans"]["final_val_loss"] - loss_d4b_025) * 1000.0, "#D55E00"),
        ("Fast S0 Gram Approx\n(vs. SAGION+ @ 0.025)", (by_name["r3_fast_s0_d4b_k6"]["final_val_loss"] - loss_d4b_025) * 1000.0, "#CC79A7"),
        ("Role LR Only on Muon\n(vs. SAGION+ @ 0.025)", (by_name["r2_c1_muon_sel_lr"]["final_val_loss"] - loss_d4b_025) * 1000.0, "#4C566A"),
    ]
    y2 = np.arange(len(knockouts))
    vals2 = [v for _, v, _ in knockouts]
    cols2 = [c for _, _, c in knockouts]
    bars2 = ax2.barh(y2, vals2, height=0.58, color=cols2, edgecolor="#222222", linewidth=0.6, alpha=0.92)
    for b, v in zip(bars2, vals2):
        ax2.text(v + 0.35, b.get_y() + b.get_height() / 2.0, f"+{v:.2f} mn", va="center", ha="left", fontsize=8.2, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for lbl, _, _ in knockouts], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 24.5)
    ax2.set_xlabel(r"Validation Loss Degradation vs. Intact Model (mnats, lower is better)")
    ax2.set_title("B. Component Knockouts & Single-Polar Trade-Off")

    fig.tight_layout()
    out = OUT_DIR / "fig3_125m_ablations.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: 125M x 3B Multi-Seed (3 Seeds) Validation Trajectories
# ---------------------------------------------------------------------------
def make_fig4_125m_3b_trajectories() -> Path:
    s3b = _load_json(LLM_RESULTS / "stage3b_summary.json")
    seeds = [42, 1337, 2026]
    order = ["muon_pe5", "normuon_pe5", "bp_sagion_uniform", "bp_sagion_selective"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), constrained_layout=True)

    curves: dict[str, list[dict[str, np.ndarray]]] = {o: [] for o in order}
    for opt in order:
        for sd in seeds:
            rs = _load_json(LLM_RESULTS / f"stage3b_{opt}_s{sd}" / "summary.json")
            vh = [v for v in rs["val_history"] if int(v["step"]) >= 954]
            curves[opt].append({
                "tokens_b": np.array([v["tokens"] / 1e9 for v in vh], dtype=np.float64),
                "wall_min": np.array([v["wall_sec"] / 60.0 for v in vh], dtype=np.float64),
                "loss": np.array([v["val_loss"] for v in vh], dtype=np.float64),
            })

    # Panel A: Val Loss vs Tokens (3-seed mean +/- std)
    for opt in order:
        lbl, col, ls, lw = OPT_STYLE[opt]
        toks = curves[opt][0]["tokens_b"]
        arr = np.stack([c["loss"] for c in curves[opt]], axis=0)
        mu = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        ax1.plot(toks, mu, color=col, ls=ls, lw=lw, label=f"{lbl} ({mu[-1]:.4f})")
        ax1.fill_between(toks, mu - sd, mu + sd, color=col, alpha=0.15)

    ax1_in = inset_axes(ax1, width="46%", height="42%", loc="upper right", borderpad=1.2)
    for opt in order:
        _, col, ls, lw = OPT_STYLE[opt]
        toks = curves[opt][0]["tokens_b"]
        arr = np.stack([c["loss"] for c in curves[opt]], axis=0)
        mu = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        mask = toks >= 2.0
        ax1_in.plot(toks[mask], mu[mask], color=col, ls=ls, lw=lw * 0.9)
        ax1_in.fill_between(toks[mask], mu[mask] - sd[mask], mu[mask] + sd[mask], color=col, alpha=0.16)
    ax1_in.set_xlim(2.0, 3.03)
    ax1_in.set_ylim(2.700, 2.815)
    ax1_in.tick_params(labelsize=7.0)
    ax1_in.set_title("Zoom: 2.0B – 3.0B", fontsize=7.5, pad=2)
    ax1_in.grid(True, alpha=0.25)

    u_ts = s3b["summary_by_optimizer"]["bp_sagion_uniform"]["tok_save_vs_muon_pct"]["mean"]
    s_ts = s3b["summary_by_optimizer"]["bp_sagion_selective"]["tok_save_vs_muon_pct"]["mean"]
    ax1.text(
        0.04, 0.05,
        f"Iso-Muon Token Savings:\n  SAGION: +{u_ts:.2f}%\n  SAGION+: +{s_ts:.2f}%",
        transform=ax1.transAxes, fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFDF7", ec="#D55E00", alpha=0.94),
    )
    ax1.set_xlim(0.24, 3.05)
    ax1.set_ylim(2.68, 3.37)
    ax1.set_xlabel("Tokens Seen (Billions)")
    ax1.set_ylabel("Validation Cross-Entropy Loss (nats)")
    ax1.set_title("A. 125M x 3B Val Loss vs. Tokens (3 Seeds Mean +/- Std)")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.22), fontsize=7.7, frameon=True)

    # Panel B: Val Loss vs TPU v4-64 Wall-Clock Minutes
    for opt in order:
        lbl, col, ls, lw = OPT_STYLE[opt]
        w_start = max(c["wall_min"][0] for c in curves[opt])
        w_end = min(c["wall_min"][-1] for c in curves[opt])
        w_grid = np.linspace(w_start, w_end, 120)
        interp_losses = np.stack([np.interp(w_grid, c["wall_min"], c["loss"]) for c in curves[opt]], axis=0)
        mu = interp_losses.mean(axis=0)
        sd = interp_losses.std(axis=0, ddof=1)
        ax2.plot(w_grid, mu, color=col, ls=ls, lw=lw, label=lbl)
        ax2.fill_between(w_grid, mu - sd, mu + sd, color=col, alpha=0.15)

    ax2_in = inset_axes(ax2, width="46%", height="42%", loc="upper right", borderpad=1.2)
    for opt in order:
        _, col, ls, lw = OPT_STYLE[opt]
        w_start = max(c["wall_min"][0] for c in curves[opt])
        w_end = min(c["wall_min"][-1] for c in curves[opt])
        w_grid = np.linspace(max(w_start, 12.5), w_end, 80)
        interp_losses = np.stack([np.interp(w_grid, c["wall_min"], c["loss"]) for c in curves[opt]], axis=0)
        mu = interp_losses.mean(axis=0)
        sd = interp_losses.std(axis=0, ddof=1)
        ax2_in.plot(w_grid, mu, color=col, ls=ls, lw=lw * 0.9)
        ax2_in.fill_between(w_grid, mu[mask] if False else mu - sd, mu + sd, color=col, alpha=0.16)
    ax2_in.set_xlim(12.5, 19.0)
    ax2_in.set_ylim(2.700, 2.815)
    ax2_in.tick_params(labelsize=7.0)
    ax2_in.set_title("Zoom: 12.5 – 19.0 min", fontsize=7.5, pad=2)
    ax2_in.grid(True, alpha=0.25)

    u_wm = s3b["summary_by_optimizer"]["bp_sagion_uniform"]["wall_save_vs_muon_pct"]["mean"]
    s_wm = s3b["summary_by_optimizer"]["bp_sagion_selective"]["wall_save_vs_muon_pct"]["mean"]
    u_wn = s3b["summary_by_optimizer"]["bp_sagion_uniform"]["wall_save_vs_normuon_pct"]["mean"]
    s_wn = s3b["summary_by_optimizer"]["bp_sagion_selective"]["wall_save_vs_normuon_pct"]["mean"]
    ax2.text(
        0.04, 0.05,
        f"TPU v4-64 Wall-Clock Savings:\n"
        f"  SAGION: +{u_wm:.2f}% vs Muon (+{u_wn:.2f}% vs NorMuon)\n"
        f"  SAGION+: +{s_wm:.2f}% vs Muon (+{s_wn:.2f}% vs NorMuon)",
        transform=ax2.transAxes, fontsize=7.7, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFDF7", ec="#009E73", alpha=0.94),
    )

    ax2.set_xlim(1.5, 19.1)
    ax2.set_ylim(2.68, 3.37)
    ax2.set_xlabel("TPU v4-64 Training Wall-Clock Time (minutes)")
    ax2.set_ylabel("Validation Cross-Entropy Loss (nats)")
    ax2.set_title("B. 125M x 3B Val Loss vs. Wall-Clock Time")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.25), fontsize=7.7, frameon=True)

    out = OUT_DIR / "fig4_125m_3b_trajectories.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 5: 350M x 10B Validation Trajectory, Gap Curve & Downstream Summary
# ---------------------------------------------------------------------------
def make_fig5_350m_10b_scaling() -> Path:
    s3c = _load_json(LLM_RESULTS / "stage3c_analysis.json")
    h_recs = s3c["horizon_controlled_10b"]
    by_opt = {r["optimizer"]: r for r in h_recs}
    order = ["muon_pe5", "normuon_pe5", "bp_sagion_uniform", "bp_sagion_selective"]

    histories: dict[str, list[dict[str, Any]]] = {}
    for opt in order:
        run_sum = _load_json(LLM_RESULTS / by_opt[opt]["run_name"] / "summary.json")
        # Exclude redundant final step 38148 if step 38125 is already 9.994B, OR keep all evenly spaced eval steps + final
        vh = [v for v in run_sum["val_history"] if int(v["step"]) >= 1525 and int(v["step"]) != 38125]
        histories[opt] = vh

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: 350M x 10B Validation Loss (0.40B -> 10.00B)
    for opt in order:
        lbl, col, ls, lw = OPT_STYLE[opt]
        vh = histories[opt]
        xs = [v["tokens"] / 1e9 for v in vh]
        ys = [v["val_loss"] for v in vh]
        ax1.plot(xs, ys, color=col, ls=ls, lw=lw, label=f"{lbl} ({ys[-1]:.5f})")

    # Tight tail zoom (8.5B -> 10.0B) showing clear separation
    ax1_in = inset_axes(ax1, width="50%", height="45%", loc="upper right", borderpad=1.0)
    for opt in order:
        _, col, ls, lw = OPT_STYLE[opt]
        vh = [v for v in histories[opt] if v["tokens"] >= 8.5e9]
        ax1_in.plot([v["tokens"] / 1e9 for v in vh], [v["val_loss"] for v in vh], color=col, ls=ls, lw=lw * 0.95)
    ax1_in.set_xlim(8.5, 10.05)
    ax1_in.set_ylim(2.425, 2.456)
    ax1_in.tick_params(labelsize=6.8)
    ax1_in.set_title("Zoom: 8.5B – 10.0B", fontsize=7.5, pad=2)
    ax1_in.grid(True, alpha=0.25)

    ax1.set_xlim(0.3, 10.15)
    ax1.set_xlabel("Tokens Seen (Billions)")
    ax1.set_ylabel("Validation Loss (nats)")
    ax1.set_title("A. 350M x 10B Val Loss (Zero Retuning of (c, p))")
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True)

    # Panel B: Gap Curve Delta L(t) vs Muon-PE5 (mnats)
    m_map = {int(v["step"]): float(v["val_loss"]) for v in histories["muon_pe5"]}
    ax2.axhline(0.0, color=COLORS["muon_pe5"], ls="--", lw=1.6, label="Muon-PE5 (0.00 mn)")
    for opt in ["normuon_pe5", "bp_sagion_uniform", "bp_sagion_selective"]:
        lbl, col, ls, lw = OPT_STYLE[opt]
        vh = histories[opt]
        xs = [v["tokens"] / 1e9 for v in vh if int(v["step"]) in m_map]
        ds = [(float(v["val_loss"]) - m_map[int(v["step"])]) * 1000.0 for v in vh if int(v["step"]) in m_map]
        tok_s = by_opt[opt]["tok_save_vs_muon_pct"]
        ax2.plot(xs, ds, color=col, ls=ls, lw=lw, marker="o", markersize=2.8,
                 label=f"{lbl} ({ds[-1]:+.2f} mn, +{tok_s:.2f}% tok)")

    ax2.set_xlim(0.3, 10.15)
    ax2.set_ylim(-9.6, 0.5)
    ax2.set_xlabel("Tokens Seen (Billions)")
    ax2.set_ylabel(r"$\Delta L(t)$ vs. Muon-PE5 (mnats)")
    ax2.set_title(r"B. Validation Gap $\Delta L(t)$ Across 10B Scale")
    ax2.legend(loc="lower right", fontsize=7.3, frameon=True)

    # Panel C: Downstream Summary
    metrics = [
        ("ZeroShot9", lambda r: r["zeroshot9"]["macro_avg_primary"] * 100.0),
        ("8T (no BoolQ)", lambda r: r["zs9_8task_no_boolq_primary"] * 100.0),
        ("MMLU 5-shot", lambda r: r["mmlu5"]["mmlu_acc"] * 100.0),
        ("MMLU-STEM", lambda r: r["mmlu5"]["groups"]["mmlu_stem"] * 100.0),
    ]
    xm = np.arange(len(metrics))
    bw = 0.20
    for idx, opt in enumerate(order):
        r = by_opt[opt]
        lbl, col, _, _ = OPT_STYLE[opt]
        vals = [fn(r) for _, fn in metrics]
        bars = ax3.bar(xm + (idx - 1.5) * bw, vals, width=bw, color=col, alpha=0.92, label=lbl)
        for b, v in zip(bars, vals):
            ax3.text(b.get_x() + b.get_width() / 2.0, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax3.set_xticks(xm)
    ax3.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax3.set_ylim(20.0, 56.5)
    ax3.set_ylabel("Accuracy / Primary Metric (%)")
    ax3.set_title("C. 350M x 10B Downstream Capability")
    ax3.legend(loc="upper right", fontsize=7.5, frameon=True)

    out = OUT_DIR / "fig5_350m_10b_scaling.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 6: Detailed Downstream Task Breakdowns (125M x 3B & 350M x 10B)
# ---------------------------------------------------------------------------
def make_fig6_downstream_bars() -> Path:
    s3b = _load_json(LLM_RESULTS / "stage3b_summary.json")
    gr = _load_json(LLM_RESULTS / "stage3b_gate_report.json")
    s3c = _load_json(LLM_RESULTS / "stage3c_analysis.json")

    order = ["muon_pe5", "normuon_pe5", "bp_sagion_uniform", "bp_sagion_selective"]
    fig = plt.figure(figsize=(13.6, 8.4), constrained_layout=True)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[4.2, 1.15], height_ratios=[1.0, 1.0])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1_ppl = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])

    # Panel A (left): 125M x 3B (3-seed mean +/- std) across 8 calibrated tasks + 8T Mean
    tasks_125m = [
        ("arc_easy", "ARC-E"),
        ("arc_challenge", "ARC-C"),
        ("hellaswag", "HellaSwag"),
        ("piqa", "PIQA"),
        ("winogrande", "WinoG"),
        ("openbookqa", "OBQA"),
        ("sciq", "SciQ"),
        ("lambada_openai", "LAMBADA"),
    ]
    x1 = np.arange(len(tasks_125m) + 1)
    bw = 0.19
    for idx, opt in enumerate(order):
        lbl, col, _, _ = OPT_STYLE[opt]
        d = s3b["summary_by_optimizer"][opt]
        means = [d["tasks"][tk]["primary"]["mean"] * 100.0 for tk, _ in tasks_125m]
        stds = [d["tasks"][tk]["primary"]["std"] * 100.0 for tk, _ in tasks_125m]
        means.append(gr["non_boolq_8task"][opt]["primary_mean"] * 100.0)
        stds.append(gr["non_boolq_8task"][opt]["primary_std"] * 100.0)
        ax1.bar(x1 + (idx - 1.5) * bw, means, width=bw, yerr=stds, capsize=2.0,
                color=col, alpha=0.92, error_kw=dict(elinewidth=0.9, ecolor="#222222"), label=lbl)

    ax1.axvline(len(tasks_125m) - 0.5, color="#333333", ls=":", lw=1.2)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([t[1] for t in tasks_125m] + ["8T Mean"], fontsize=8.4)
    ax1.set_ylim(20.0, 77.0)
    ax1.set_ylabel("Primary Metric (%, Mean +/- Std)")
    ax1.set_title("A. 125M x 3B Zero-Shot Benchmarks (3 Paired Seeds)")
    ax1.legend(loc="upper left", fontsize=7.8, ncol=2, frameon=True)

    # Panel A (right): Separate subplot for LAMBADA Perplexity (zero overlap!)
    lp_means = [gr["lambada_perplexity"][o]["mean"] for o in order]
    lp_stds = [gr["lambada_perplexity"][o]["std"] for o in order]
    lp_cols = [OPT_STYLE[o][1] for o in order]
    lx = np.arange(len(order))
    lbars = ax1_ppl.bar(lx, lp_means, yerr=lp_stds, capsize=2.5, width=0.58,
                        color=lp_cols, alpha=0.92, error_kw=dict(elinewidth=0.9, ecolor="#222222"))
    for b, m, s in zip(lbars, lp_means, lp_stds):
        ax1_ppl.text(b.get_x() + b.get_width() / 2.0, m + s + 1.5, f"{m:.1f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1_ppl.set_xticks(lx)
    ax1_ppl.set_xticklabels(["Muon", "NorM", "SAG", "SAG+"], fontsize=8.0)
    ax1_ppl.set_ylim(55, 105)
    ax1_ppl.set_ylabel("Perplexity (lower better)")
    ax1_ppl.set_title("125M LAMBADA PPL")

    # Panel B: 350M x 10B ZeroShot9 & MMLU 5-Shot Breakdown
    by_opt350 = {r["optimizer"]: r for r in s3c["horizon_controlled_10b"]}
    items_350 = [
        ("zs", "arc_easy", "ARC-E"),
        ("zs", "arc_challenge", "ARC-C"),
        ("zs", "hellaswag", "HellaSwag"),
        ("zs", "piqa", "PIQA"),
        ("zs", "winogrande", "WinoG"),
        ("zs", "openbookqa", "OBQA"),
        ("zs", "boolq", "BoolQ"),
        ("zs", "lambada_openai", "LAMBADA"),
        ("agg_zs9", "", "ZS9 Mean"),
        ("agg_8t", "", "8T Mean"),
        ("m5g", "mmlu_humanities", "MMLU-Hum"),
        ("m5g", "mmlu_social_sciences", "MMLU-Soc"),
        ("m5g", "mmlu_stem", "MMLU-STEM"),
        ("m5g", "mmlu_other", "MMLU-Other"),
        ("m5_all", "", "MMLU-5 All"),
    ]
    x2 = np.arange(len(items_350))
    for idx, opt in enumerate(order):
        r = by_opt350[opt]
        lbl, col, _, _ = OPT_STYLE[opt]
        vals = []
        for kind, key, _ in items_350:
            if kind == "zs":
                vals.append(r["zeroshot9"]["tasks"][key]["primary"] * 100.0)
            elif kind == "agg_zs9":
                vals.append(r["zeroshot9"]["macro_avg_primary"] * 100.0)
            elif kind == "agg_8t":
                vals.append(r["zs9_8task_no_boolq_primary"] * 100.0)
            elif kind == "m5g":
                vals.append(r["mmlu5"]["groups"][key] * 100.0)
            else:
                vals.append(r["mmlu5"]["mmlu_acc"] * 100.0)
        ax2.bar(x2 + (idx - 1.5) * bw, vals, width=bw, color=col, alpha=0.92, label=lbl)

    ax2.axvline(9.5, color="#333333", ls=":", lw=1.2)
    ax2.axhline(25.0, color="#555555", ls="--", lw=1.1, alpha=0.8)
    ax2.annotate(
        "MMLU 4-choice chance (25.0%)",
        xy=(11.0, 25.0),
        xytext=(11.4, 33.5),
        fontsize=8.0,
        color="#333333",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#666666", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([t[2] for t in items_350], rotation=24, ha="right", fontsize=8.3)
    ax2.set_ylim(18.0, 72.0)
    ax2.set_ylabel("Accuracy / Primary Metric (%)")
    ax2.set_title("B. 350M x 10B Zero-Shot Benchmarks & MMLU 5-Shot Breakdown")
    ax2.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True)

    out = OUT_DIR / "fig6_downstream_radar_or_bars.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        make_fig1_spectral_transfer(),
        make_fig2_curvature_diagnostics(),
        make_fig3_125m_ablations(),
        make_fig4_125m_3b_trajectories(),
        make_fig5_350m_10b_scaling(),
        make_fig6_downstream_bars(),
    ]
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
