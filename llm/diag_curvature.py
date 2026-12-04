"""Curvature, Spectral Band, Gradient-Variance, and Neuron-Anisotropy Diagnostics on 125M Llama Checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from analysis.polynomials import POLAR_EXPRESS_5_OFFICIAL
from llm.model import LlamaConfig, llama_forward_loss, make_splash_kernel
from llm.optimizers import muon_ns_jax, unpack_matrix_groups

REPO_ROOT = Path("/home/tasma/sagion")
DATA_DIR = REPO_ROOT / "data"
CKPT_DIR = REPO_ROOT / "checkpoints" / "diag_m3_ckpt"
OUT_DIR = REPO_ROOT / "llm" / "results" / "diag_step1"

ATTN_NAMES = ["wq", "wk", "wv", "wo"]
MLP_NAMES = ["w_gate", "w_up", "w_down"]


def load_checkpoint(ckpt_path: Path, n_layers: int = 12) -> dict[str, Any]:
    d = np.load(ckpt_path)
    step = int(d["step"][0])
    aux = {k[len("aux.") :]: jnp.asarray(d[k], dtype=jnp.float32) for k in d.files if k.startswith("aux.")}
    aux_m = {k[len("aux_m.") :]: jnp.asarray(d[k], dtype=jnp.float32) for k in d.files if k.startswith("aux_m.")}
    aux_v = {k[len("aux_v.") :]: jnp.asarray(d[k], dtype=jnp.float32) for k in d.files if k.startswith("aux_v.")}

    attn_shard = jnp.asarray(d["attn_shard"], dtype=jnp.float32)
    mlp_shard = jnp.asarray(d["mlp_shard"], dtype=jnp.float32)
    attn_m_shard = jnp.asarray(d["attn_st.m"], dtype=jnp.float32)
    mlp_m_shard = jnp.asarray(d["mlp_st.m"], dtype=jnp.float32)

    attn_mats, mlp_mats = unpack_matrix_groups(attn_shard, mlp_shard, n_layers=n_layers)
    attn_m, mlp_m = unpack_matrix_groups(attn_m_shard, mlp_m_shard, n_layers=n_layers)

    params = {"aux": aux, "attn_mats": attn_mats, "mlp_mats": mlp_mats}
    momentum = {"attn_mats": attn_m, "mlp_mats": mlp_m, "aux_m": aux_m, "aux_v": aux_v}
    return {"step": step, "params": params, "momentum": momentum}


def load_token_batches(bin_path: Path, n_batches: int, batch_size: int, seq_len: int, offset_tokens: int = 0) -> list[tuple[jax.Array, jax.Array]]:
    buf = np.memmap(bin_path, dtype=np.uint16, mode="r")
    tps = batch_size * seq_len
    batches = []
    for i in range(n_batches):
        s = offset_tokens + i * tps
        chunk = np.asarray(buf[s : s + tps + 1], dtype=np.int32)
        x = jnp.asarray(chunk[:-1].reshape(batch_size, seq_len))
        y = jnp.asarray(chunk[1:].reshape(batch_size, seq_len))
        batches.append((x, y))
    return batches


def _build_single_chip_fns(cfg: LlamaConfig, cfg_hvp: LlamaConfig):
    sk = make_splash_kernel(cfg) if cfg.use_splash_attn else None

    @jax.jit
    def eval_loss_fn(params, x, y):
        return llama_forward_loss(params, x, y, cfg, splash_kernel=sk)

    @jax.jit
    def val_and_grad_fn(params, x, y):
        return jax.value_and_grad(lambda p: llama_forward_loss(p, x, y, cfg, splash_kernel=sk))(params)

    @jax.jit
    def hvp_fn(params, tangent, x, y):
        grad_fn = jax.grad(lambda p: llama_forward_loss(p, x, y, cfg_hvp, splash_kernel=None))
        _, hv = jax.jvp(grad_fn, (params,), (tangent,))
        return hv

    @jax.jit
    def pe5_fn(G):
        return muon_ns_jax(G, schedule=POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01)

    return eval_loss_fn, val_and_grad_fn, hvp_fn, pe5_fn


def analyze_gradient_variance_and_anisotropy(
    params: dict[str, Any],
    momentum: dict[str, Any],
    train_batches: list[tuple[jax.Array, jax.Array]],
    val_batches: list[tuple[jax.Array, jax.Array]],
    val_and_grad_fn,
    pe5_fn,
) -> dict[str, Any]:
    """Compute batch gradient variance, SNR across SVD bands of M_t, and row/col anisotropy across all 84 matrices."""
    # Accumulate train and val grads
    n_tr = len(train_batches)
    n_va = len(val_batches)

    tr_attn_list = []
    tr_mlp_list = []
    for x, y in train_batches:
        _, g = val_and_grad_fn(params, x, y)
        tr_attn_list.append(np.asarray(jax.device_get(g["attn_mats"]), dtype=np.float32))
        tr_mlp_list.append(np.asarray(jax.device_get(g["mlp_mats"]), dtype=np.float32))
    tr_attn = np.stack(tr_attn_list, axis=0)  # [B_tr, L, 4, 768, 768]
    tr_mlp = np.stack(tr_mlp_list, axis=0)    # [B_tr, L, 3, 2048, 768]

    va_attn_sum = np.zeros_like(tr_attn[0])
    va_mlp_sum = np.zeros_like(tr_mlp[0])
    for x, y in val_batches:
        _, g = val_and_grad_fn(params, x, y)
        va_attn_sum += np.asarray(jax.device_get(g["attn_mats"]), dtype=np.float32)
        va_mlp_sum += np.asarray(jax.device_get(g["mlp_mats"]), dtype=np.float32)
    g_val_attn = va_attn_sum / n_va
    g_val_mlp = va_mlp_sum / n_va

    g_tr_mean_attn = np.mean(tr_attn, axis=0)
    g_tr_mean_mlp = np.mean(tr_mlp, axis=0)

    w_attn = np.asarray(jax.device_get(params["attn_mats"]), dtype=np.float32)
    w_mlp = np.asarray(jax.device_get(params["mlp_mats"]), dtype=np.float32)
    m_attn = np.asarray(jax.device_get(momentum["attn_mats"]), dtype=np.float32)
    m_mlp = np.asarray(jax.device_get(momentum["mlp_mats"]), dtype=np.float32)

    bands = [(0, 4), (4, 16), (16, 64), (64, 192), (192, 384), (384, 768)]

    def _inspect_matrix_family(
        w_arr, m_arr, g_tr_arr, g_tr_mean_arr, g_va_arr, names
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        n_layers = w_arr.shape[0]
        for idx, name in enumerate(names):
            layer_stats = []
            # Analyze layers [0, 5, 11] for full SVD + SNR, and all layers for norms/anisotropy
            for l_idx in range(n_layers):
                W = w_arr[l_idx, idx]
                M = m_arr[l_idx, idx]
                G_va = g_va_arr[l_idx, idx]
                G_tr_mean = g_tr_mean_arr[l_idx, idx]
                G_tr_batches = g_tr_arr[:, l_idx, idx]  # [B_tr, m, n]

                # Compute PE5 orthogonalized M
                O_t = np.asarray(jax.device_get(-pe5_fn(jnp.asarray(M))), dtype=np.float32)

                # Row & col norms of M, G_tr_mean, O_t, and per-entry batch std
                var_elem = np.var(G_tr_batches, axis=0)
                std_elem = np.sqrt(var_elem + 1e-20)

                def _cv(vec):
                    return float(np.std(vec) / (np.mean(vec) + 1e-12))

                def _max_med(vec):
                    return float(np.max(vec) / (np.median(vec) + 1e-12))

                row_norm_O = np.sqrt(np.mean(O_t ** 2, axis=1))
                col_norm_O = np.sqrt(np.mean(O_t ** 2, axis=0))
                row_norm_M = np.sqrt(np.mean(M ** 2, axis=1))
                col_norm_M = np.sqrt(np.mean(M ** 2, axis=0))
                row_std_G = np.sqrt(np.mean(var_elem, axis=1))
                col_std_G = np.sqrt(np.mean(var_elem, axis=0))

                # Cosines
                cos_m_gval = float(np.sum(M * G_va) / (np.linalg.norm(M) * np.linalg.norm(G_va) + 1e-12))
                cos_o_gval = float(np.sum(O_t * G_va) / (np.linalg.norm(O_t) * np.linalg.norm(G_va) + 1e-12))
                cos_g_m_batches = [
                    float(np.sum(G_tr_batches[b] * M) / (np.linalg.norm(G_tr_batches[b]) * np.linalg.norm(M) + 1e-12))
                    for b in range(n_tr)
                ]

                rec = {
                    "layer": l_idx,
                    "w_frob": float(np.linalg.norm(W)),
                    "m_frob": float(np.linalg.norm(M)),
                    "g_val_frob": float(np.linalg.norm(G_va)),
                    "g_batch_noise_frob": float(np.sqrt(np.sum(var_elem))),
                    "cos_M_Gval": cos_m_gval,
                    "cos_O_Gval": cos_o_gval,
                    "cos_Gbatch_M_mean": float(np.mean(cos_g_m_batches)),
                    "O_row_rms_cv": _cv(row_norm_O),
                    "O_col_rms_cv": _cv(col_norm_O),
                    "O_row_max_med": _max_med(row_norm_O),
                    "O_col_max_med": _max_med(col_norm_O),
                    "M_row_rms_cv": _cv(row_norm_M),
                    "M_col_rms_cv": _cv(col_norm_M),
                    "G_row_std_cv": _cv(row_std_G),
                    "G_col_std_cv": _cv(col_std_G),
                }

                if l_idx in (0, 5, 11):
                    # SVD of M and W
                    U, sm, Vt = np.linalg.svd(M.astype(np.float64), full_matrices=False)
                    sw = np.linalg.svd(W.astype(np.float64), compute_uv=False)
                    # Project G_va and G_tr_batches - G_tr_mean onto (u_i, v_i)
                    # Note u_i^T A v_i = diag(U^T A Vt^T) = sum((U^T A) * Vt, axis=1)
                    UtGval = U.T @ G_va.astype(np.float64)
                    proj_val = np.sum(UtGval * Vt, axis=1)

                    noise_proj_sq = np.zeros_like(sm)
                    diffs = G_tr_batches - G_tr_mean[None, :, :]
                    for b in range(n_tr):
                        UtD = U.T @ diffs[b].astype(np.float64)
                        p = np.sum(UtD * Vt, axis=1)
                        noise_proj_sq += p * p
                    noise_proj_sq /= float(n_tr)

                    band_info = []
                    for b0, b1 in bands:
                        b1_c = min(b1, len(sm))
                        if b0 >= b1_c:
                            continue
                        sig_m_mean = float(np.mean(sm[b0:b1_c]))
                        gval_proj_mean = float(np.mean(proj_val[b0:b1_c]))
                        noise_rms = float(np.sqrt(np.mean(noise_proj_sq[b0:b1_c])))
                        snr = float(abs(gval_proj_mean) / (noise_rms + 1e-12))
                        band_info.append({
                            "band": f"{b0}:{b1_c}",
                            "M_sigma_mean": sig_m_mean,
                            "Gval_proj_mean": gval_proj_mean,
                            "G_noise_rms_per_mode": noise_rms,
                            "mode_SNR": snr,
                        })
                    rec["w_smax"] = float(sw[0])
                    rec["w_smin"] = float(sw[-1])
                    rec["w_stable_rank"] = float(np.sum(sw ** 2) / (sw[0] ** 2 + 1e-12))
                    rec["w_nuclear"] = float(np.sum(sw))
                    rec["m_smax"] = float(sm[0])
                    rec["m_smin"] = float(sm[-1])
                    rec["m_stable_rank"] = float(np.sum(sm ** 2) / (sm[0] ** 2 + 1e-12))
                    rec["svd_bands"] = band_info
                layer_stats.append(rec)

            # Aggregate summary across all 12 layers
            out[name] = {
                "mean_O_row_rms_cv": float(np.mean([r["O_row_rms_cv"] for r in layer_stats])),
                "mean_O_col_rms_cv": float(np.mean([r["O_col_rms_cv"] for r in layer_stats])),
                "mean_M_row_rms_cv": float(np.mean([r["M_row_rms_cv"] for r in layer_stats])),
                "mean_M_col_rms_cv": float(np.mean([r["M_col_rms_cv"] for r in layer_stats])),
                "mean_G_row_std_cv": float(np.mean([r["G_row_std_cv"] for r in layer_stats])),
                "mean_G_col_std_cv": float(np.mean([r["G_col_std_cv"] for r in layer_stats])),
                "mean_cos_M_Gval": float(np.mean([r["cos_M_Gval"] for r in layer_stats])),
                "mean_cos_O_Gval": float(np.mean([r["cos_O_Gval"] for r in layer_stats])),
                "mean_cos_Gbatch_M": float(np.mean([r["cos_Gbatch_M_mean"] for r in layer_stats])),
                "layers": layer_stats,
            }
        return out

    attn_info = _inspect_matrix_family(w_attn, m_attn, tr_attn, g_tr_mean_attn, g_val_attn, ATTN_NAMES)
    mlp_info = _inspect_matrix_family(w_mlp, m_mlp, tr_mlp, g_tr_mean_mlp, g_val_mlp, MLP_NAMES)
    return {
        "attn": attn_info,
        "mlp": mlp_info,
        "g_val_attn": g_val_attn,
        "g_val_mlp": g_val_mlp,
    }


def analyze_band_curvature_hvp(
    params: dict[str, Any],
    momentum: dict[str, Any],
    g_val_attn: np.ndarray,
    g_val_mlp: np.ndarray,
    val_batches: list[tuple[jax.Array, jax.Array]],
    hvp_fn,
) -> dict[str, Any]:
    """Compute exact held-out directional slope and Hessian curvature per singular band via jax.jvp(grad)."""
    bands = [(0, 4), (4, 16), (16, 64), (64, 192), (192, 384), (384, 768)]
    zero_aux = jax.tree_util.tree_map(jnp.zeros_like, params["aux"])
    zero_attn = jnp.zeros_like(params["attn_mats"])
    zero_mlp = jnp.zeros_like(params["mlp_mats"])

    m_attn = np.asarray(jax.device_get(momentum["attn_mats"]), dtype=np.float32)
    m_mlp = np.asarray(jax.device_get(momentum["mlp_mats"]), dtype=np.float32)

    # Probe all 7 matrix families at Layer 5, plus Q/O/W_gate/W_down at Layers 1 and 10
    probes = [
        ("attn", 5, 0, "L5.wq"),
        ("attn", 5, 1, "L5.wk"),
        ("attn", 5, 2, "L5.wv"),
        ("attn", 5, 3, "L5.wo"),
        ("mlp", 5, 0, "L5.w_gate"),
        ("mlp", 5, 1, "L5.w_up"),
        ("mlp", 5, 2, "L5.w_down"),
        ("attn", 1, 0, "L1.wq"),
        ("attn", 1, 3, "L1.wo"),
        ("mlp", 1, 0, "L1.w_gate"),
        ("mlp", 1, 2, "L1.w_down"),
        ("attn", 10, 0, "L10.wq"),
        ("attn", 10, 3, "L10.wo"),
        ("mlp", 10, 0, "L10.w_gate"),
        ("mlp", 10, 2, "L10.w_down"),
    ]

    results: dict[str, Any] = {}
    n_va = len(val_batches)

    for group, l_idx, idx, label in probes:
        M = (m_attn if group == "attn" else m_mlp)[l_idx, idx]
        G_va = (g_val_attn if group == "attn" else g_val_mlp)[l_idx, idx]
        U, sm, Vt = np.linalg.svd(M.astype(np.float64), full_matrices=False)

        band_rows = []
        for b0, b1 in bands:
            b1_c = min(b1, len(sm))
            k_band = b1_c - b0
            # Descent direction in band b: Delta_b = - U[:, b0:b1_c] @ Vt[b0:b1_c, :]
            delta_b = (-(U[:, b0:b1_c] @ Vt[b0:b1_c, :])).astype(np.float32)

            # First-order slope: <G_va, Delta_b>, negative means loss decreases
            slope_sum = float(np.sum(G_va * delta_b))
            gain_per_mode = -slope_sum / float(k_band)

            if group == "attn":
                tan_attn = zero_attn.at[l_idx, idx].set(jnp.asarray(delta_b))
                tan = {"aux": zero_aux, "attn_mats": tan_attn, "mlp_mats": zero_mlp}
            else:
                tan_mlp = zero_mlp.at[l_idx, idx].set(jnp.asarray(delta_b))
                tan = {"aux": zero_aux, "attn_mats": zero_attn, "mlp_mats": tan_mlp}

            hv_sum = np.zeros_like(delta_b)
            for x, y in val_batches:
                hv = hvp_fn(params, tan, x, y)
                hv_mat = np.asarray(
                    jax.device_get((hv["attn_mats"] if group == "attn" else hv["mlp_mats"])[l_idx, idx]),
                    dtype=np.float32,
                )
                hv_sum += hv_mat
            hv_mean = hv_sum / float(n_va)

            curv_sum = float(np.sum(delta_b * hv_mean))
            curv_per_mode = curv_sum / float(k_band)
            opt_lr = gain_per_mode / max(curv_per_mode, 1e-12) if curv_per_mode > 0 else 0.0
            quad_gain = 0.5 * (slope_sum ** 2) / max(curv_sum, 1e-12) if curv_sum > 0 and slope_sum < 0 else 0.0

            band_rows.append({
                "band": f"{b0}:{b1_c}",
                "k_modes": k_band,
                "sigma_mean": float(np.mean(sm[b0:b1_c])),
                "gain_per_mode": gain_per_mode,
                "curv_per_mode": curv_per_mode,
                "opt_lr_unscaled": opt_lr,
                "quad_loss_drop": quad_gain,
            })
        results[label] = band_rows
        print(f"  [HVP] {label}: opt_lr across bands = {[round(r['opt_lr_unscaled'], 4) for r in band_rows]}", flush=True)

    return results


def evaluate_global_one_step_filters(
    params: dict[str, Any],
    momentum: dict[str, Any],
    eval_batches: list[tuple[jax.Array, jax.Array]],
    eval_loss_fn,
) -> dict[str, Any]:
    """Measure global 1-step loss change across spectral filters (all 84 matrices simultaneously) over a grid of step sizes."""
    base_losses = [float(jax.device_get(eval_loss_fn(params, x, y))) for x, y in eval_batches]
    base_loss = float(np.mean(base_losses))

    m_attn = np.asarray(jax.device_get(momentum["attn_mats"]), dtype=np.float32)
    m_mlp = np.asarray(jax.device_get(momentum["mlp_mats"]), dtype=np.float32)

    # Precompute SVDs of all 84 matrices once (~1.5s)
    svd_attn = [[np.linalg.svd(m_attn[l, i].astype(np.float64), full_matrices=False) for i in range(4)] for l in range(12)]
    svd_mlp = [[np.linalg.svd(m_mlp[l, i].astype(np.float64), full_matrices=False) for i in range(3)] for l in range(12)]

    # Build muP scales matching llm/optimizers.py
    s_up = math.sqrt(2048.0 / 768.0)
    s_dn = math.sqrt(768.0 / 2048.0)
    mlp_mup = [s_up, s_up, s_dn]

    def _build_filtered_delta(filter_fn) -> tuple[jnp.ndarray, jnp.ndarray]:
        da = np.zeros_like(m_attn)
        dm = np.zeros_like(m_mlp)
        for l in range(12):
            for i in range(4):
                U, s, Vt = svd_attn[l][i]
                fs = filter_fn(s)
                # RMS-match to flat polar (mean(fs^2) == 1)
                fs = fs / math.sqrt(max(float(np.mean(fs ** 2)), 1e-12))
                da[l, i] = -((U * fs[None, :]) @ Vt).astype(np.float32)
            for i in range(3):
                U, s, Vt = svd_mlp[l][i]
                fs = filter_fn(s)
                fs = fs / math.sqrt(max(float(np.mean(fs ** 2)), 1e-12))
                dm[l, i] = (-((U * fs[None, :]) @ Vt) * mlp_mup[i]).astype(np.float32)
        return jnp.asarray(da), jnp.asarray(dm)

    def _sagion_s(s, c_ratio):
        r = len(s)
        kap = c_ratio * r
        lo, hi = 1e-9, float(np.sqrt(np.sum(s ** 2))) * 2.0 + 1.0
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            val = float(np.sum(1.0 - mid / np.sqrt(mid * mid + s * s)))
            if val > kap:
                lo = mid
            else:
                hi = mid
        lam = math.sqrt(lo * hi)
        return s / np.sqrt(lam * lam + s * s)

    filters = {
        "muon_flat": lambda s: np.ones_like(s),
        "sagion_c85": lambda s: _sagion_s(s, 0.85),
        "sagion_c50": lambda s: _sagion_s(s, 0.50),
        "tilt_pow_m015_reg": lambda s: (s * s + (0.05 * s[0]) ** 2) ** (-0.075),
        "tilt_pow_m025_reg": lambda s: (s * s + (0.05 * s[0]) ** 2) ** (-0.125),  # ~ sigma^{-1/4}
        "tilt_pow_m035_reg": lambda s: (s * s + (0.05 * s[0]) ** 2) ** (-0.175),
        "tilt_pow_m050_reg": lambda s: (s * s + (0.05 * s[0]) ** 2) ** (-0.25),   # ~ sigma^{-1/2}
        "top_damp_c50_alpha50": lambda s: 0.5 + 0.5 * (s[0] * 0.15) / np.sqrt((s[0] * 0.15) ** 2 + s * s),
        "fans_ck_c50_pow50": lambda s: (_sagion_s(s, 0.50) * 0.0 + 1.0) * (1.0 - (_sagion_s(s, 0.50) ** 2)) ** 0.25,
        "bandpass_tail92_top_m025": lambda s: _sagion_s(s, 0.92) * ((s * s + (0.05 * s[0]) ** 2) ** (-0.125)),
        "bandpass_tail85_top_damp": lambda s: _sagion_s(s, 0.85) * (0.4 + 0.6 * (s[0] * 0.20) / np.sqrt((s[0] * 0.20) ** 2 + s * s)),
    }

    lr_grid = [0.0025, 0.005, 0.010, 0.015, 0.025, 0.035]
    out: dict[str, Any] = {"base_loss": base_loss, "curves": {}}
    for fname, ffn in filters.items():
        da, dm = _build_filtered_delta(ffn)
        curve = {}
        for lr in lr_grid:
            p_new = {
                "aux": params["aux"],
                "attn_mats": params["attn_mats"] + lr * da,
                "mlp_mats": params["mlp_mats"] + lr * dm,
            }
            l_new = float(np.mean([float(jax.device_get(eval_loss_fn(p_new, x, y))) for x, y in eval_batches]))
            curve[str(lr)] = l_new - base_loss
        best_lr = min(curve.items(), key=lambda kv: kv[1])
        out["curves"][fname] = {"delta_loss_by_lr": curve, "best_lr": float(best_lr[0]), "best_delta_loss": best_lr[1]}
        print(f"  [1-step] {fname:<28} best_lr={best_lr[0]} best_dL={best_lr[1]:+.6f} (at 0.025: {curve['0.025']:+.6f})", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", default=["step_01920.npz", "step_02880.npz", "step_03840.npz"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-var-batches", type=int, default=16)
    parser.add_argument("--n-hvp-batches", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(seq_len=2048, use_splash_attn=True)
    cfg_hvp = LlamaConfig(seq_len=2048, use_splash_attn=False)
    eval_loss_fn, val_and_grad_fn, hvp_fn, pe5_fn = _build_single_chip_fns(cfg, cfg_hvp)

    val_batches = load_token_batches(DATA_DIR / "val.bin", args.n_var_batches, args.batch_size, cfg.seq_len, offset_tokens=0)
    hvp_batches = load_token_batches(DATA_DIR / "val.bin", args.n_hvp_batches * 2, max(1, args.batch_size // 2), cfg.seq_len, offset_tokens=0)
    # Use a disjoint slice of shard_00 for train-batch variance diagnostics
    train_batches = load_token_batches(DATA_DIR / "train_1b" / "shard_00.bin", args.n_var_batches, args.batch_size, cfg.seq_len, offset_tokens=50_000_000)

    all_reports: dict[str, Any] = {}
    for cname in args.ckpts:
        cpath = CKPT_DIR / cname
        if not cpath.exists():
            print(f"[diag] Skipping missing checkpoint {cpath}", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"\n=== Diagnosing {cname} ===", flush=True)
        ckpt = load_checkpoint(cpath, n_layers=cfg.n_layers)
        step = ckpt["step"]
        params = ckpt["params"]
        momentum = ckpt["momentum"]

        # Verify val_loss across 64 batches (~524k val tokens)
        v_verify = load_token_batches(DATA_DIR / "val.bin", 64, args.batch_size, cfg.seq_len, offset_tokens=0)
        vloss = float(np.mean([float(jax.device_get(eval_loss_fn(params, x, y))) for x, y in v_verify]))
        print(f"  step={step} verified_val_loss(524k tok)={vloss:.5f}", flush=True)

        grad_var_info = analyze_gradient_variance_and_anisotropy(
            params, momentum, train_batches, val_batches, val_and_grad_fn, pe5_fn
        )
        g_va_a = grad_var_info.pop("g_val_attn")
        g_va_m = grad_var_info.pop("g_val_mlp")

        print("  Running HVP band curvature analysis...", flush=True)
        hvp_info = analyze_band_curvature_hvp(params, momentum, g_va_a, g_va_m, hvp_batches, hvp_fn)

        print("  Running global 1-step spectral filter probe...", flush=True)
        step_probe = evaluate_global_one_step_filters(params, momentum, val_batches[:8], eval_loss_fn)

        all_reports[cname] = {
            "step": step,
            "verified_val_loss_524k": vloss,
            "elapsed_sec": time.perf_counter() - t0,
            "grad_var_and_anisotropy": grad_var_info,
            "hvp_band_curvature": hvp_info,
            "one_step_spectral_filters": step_probe,
        }
        with open(OUT_DIR / f"diag_{cname.replace('.npz', '.json')}", "w") as f:
            json.dump(all_reports[cname], f, indent=2)

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(all_reports, f, indent=2)
    print(f"\nSaved curvature & anisotropy diagnostics to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
