"""Pillar 2 & 3: Realistic Pretraining Dynamics Simulations, Fair Baselines & Ablations."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from analysis.cluster_runner import RESULTS_DIR, run_32chip_shards
from analysis.optimizers import (
    exact_muon_svd_np,
    exact_sagion_svd_np,
    fans_v0_jax,
    fixed_ridge_polar_jax,
    fmuon_jax,
    muon_ns_jax,
)
from analysis.optimizers_jax_train import make_matrix_lmo_fn
from analysis.polynomials import (
    EXACT_QUINTIC,
    JORDAN_MUON_5,
    POLAR_EXPRESS_5_OFFICIAL,
    compute_minimax_schedule,
)
from analysis.spectra import make_matrix_from_spectrum, sample_noisy_matrix


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "n": int(arr.size),
    }


def _solve_sagion_from_svd(U: np.ndarray, sigma: np.ndarray, Vt: np.ndarray, kappa: float) -> dict[str, Any]:
    r = sigma.shape[0]
    kappa = min(float(kappa), float(r))
    nonzero = sigma > 1e-14 * max(1.0, float(sigma[0]))
    k0 = int(np.sum(nonzero))
    if k0 <= kappa + 1e-12:
        s_star = nonzero.astype(np.float64)
        return {"lmo": -((U * s_star[None, :]) @ Vt), "lambda_star": 0.0}
    s_nz = sigma[nonzero]
    lo = math.log(float(np.min(s_nz)) * 1e-8)
    hi = math.log(math.sqrt(float(np.sum(s_nz**2)) / max(kappa, 1e-12)) * 2.0 + float(sigma[0]) * 2.0)

    def g_gp(th: float) -> tuple[float, float]:
        lam = math.exp(th)
        c = lam / np.sqrt(lam * lam + s_nz * s_nz)
        return float(np.sum(1.0 - c) - kappa), float(-np.sum(c * (1.0 - c * c)))

    while g_gp(lo)[0] < 0.0:
        lo -= 5.0
    while g_gp(hi)[0] > 0.0:
        hi += 5.0
    th = 0.5 * (lo + hi)
    for _ in range(80):
        v, gp = g_gp(th)
        if abs(v) <= 1e-12 * max(1.0, kappa):
            break
        if v > 0.0:
            lo = max(lo, th)
        else:
            hi = min(hi, th)
        cand = th - v / gp if abs(gp) > 1e-30 else 0.5 * (lo + hi)
        th = cand if (lo < cand < hi) else 0.5 * (lo + hi)
    lam_star = math.exp(th)
    s_star = sigma / np.sqrt(lam_star * lam_star + sigma * sigma)
    return {"lmo": -((U * s_star[None, :]) @ Vt), "lambda_star": lam_star}


# ---------------------------------------------------------------------------
# Experiment A: Monte Carlo Spectral SNR & Optimal-Step Quadratic Gain
# ---------------------------------------------------------------------------
def run_mc_spectra_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    cases = cfg["cases"]
    rows: list[dict[str, Any]] = []

    sched_mm = tuple(compute_minimax_schedule(0.05, 5, 1.0, safety_factor=1.0 / 1.01, damping_end=False))
    jit_ns5 = jax.jit(lambda g: muon_ns_jax(g, (JORDAN_MUON_5,) * 5))
    jit_pe5 = jax.jit(lambda g: muon_ns_jax(g, POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01))
    jit_v0 = jax.jit(lambda g, lam, kap: fans_v0_jax(g, lam, kap, (EXACT_QUINTIC,) * 5, compute_dtype=jnp.bfloat16, state_dtype=jnp.bfloat16, norm_mode="frobenius", denom_mode="c_minus_c3")[0])
    jit_mm = jax.jit(lambda g, lam, kap, smax: fans_v0_jax(g, lam, kap, sched_mm, compute_dtype=jnp.bfloat16, state_dtype=jnp.float32, norm_mode="exact_op", denom_mode="c_xtx", exact_smax=smax)[0])
    jit_ridge = jax.jit(lambda g, tl: fixed_ridge_polar_jax(g, tilde_lam=tl))
    jit_fmuon = jax.jit(lambda g, om: fmuon_jax(g, omega=om, rho=1.0))

    for c in cases:
        seed = int(c["seed"])
        m, n = int(c["m"]), int(c["n"])
        r = min(m, n)
        spec_kind = c["spectrum"]
        noise_scale = float(c["noise_scale"])
        heavy_tailed = bool(c["heavy_tailed"])
        rng = np.random.default_rng(seed)

        if spec_kind == "spiked":
            k_sig = int(c.get("spike_rank", 16))
            sigma_sig = np.zeros(r)
            sigma_sig[:k_sig] = np.linspace(1.0, 0.5, k_sig)
        elif spec_kind == "two_scale_outlier":
            k_sig = int(c.get("spike_rank", 16))
            sigma_sig = np.zeros(r)
            sigma_sig[:k_sig] = np.arange(1, k_sig + 1) ** (-0.5)
        elif spec_kind == "power_law":
            gamma = float(c.get("gamma", 1.0))
            sigma_sig = np.arange(1, r + 1, dtype=np.float64) ** (-gamma)
            k_sig = 32
        else:
            raise ValueError(spec_kind)

        U = np.linalg.qr(rng.standard_normal((m, r)), mode="reduced")[0]
        V = np.linalg.qr(rng.standard_normal((n, r)), mode="reduced")[0]
        G_true = (U * sigma_sig[None, :]) @ V.T
        G_noisy = sample_noisy_matrix(rng, G_true, noise_scale, heavy_tailed=heavy_tailed, df=3.0)

        # Single SVD of G_noisy reused across exact Muon and all c_budget Exact SAGION calls
        U_n, s_n, Vt_n = np.linalg.svd(G_noisy, full_matrices=False)
        s_max_n = float(s_n[0])
        frob_n = float(np.linalg.norm(G_noisy))

        h_diag = 0.2 * np.exp(-np.linspace(0, 2, r))
        h_diag[:16] = 10.0 * (np.arange(1, 17) ** (-0.5))

        def eval_delta(Delta: np.ndarray) -> dict[str, float]:
            proj = U.T @ Delta @ V
            e_sig = float(np.sum(proj[:k_sig, :k_sig] ** 2))
            frob2 = float(np.sum(Delta * Delta))
            e_noise = max(frob2 - e_sig, 1e-18)
            snr = e_sig / e_noise
            align_true = float(np.sum(-Delta * G_true))
            h_curv = float(np.sum(h_diag[:, None] * (proj ** 2))) + 0.05 * max(frob2 - float(np.sum(proj ** 2)), 0.0)
            opt_quad_gain = (max(0.0, align_true) ** 2) / max(2.0 * h_curv, 1e-18)
            cos_true = align_true / max(math.sqrt(frob2) * float(np.linalg.norm(G_true)), 1e-18)
            return {
                "snr": snr,
                "e_sig": e_sig,
                "e_noise": e_noise,
                "frob_norm": math.sqrt(frob2),
                "cos_true": cos_true,
                "opt_quad_gain": opt_quad_gain,
            }

        G_j = jnp.asarray(G_noisy, dtype=jnp.float32)
        mask_m = (s_n > 1e-14 * max(1.0, s_max_n)).astype(np.float64)
        methods: dict[str, np.ndarray] = {
            "muon_svd": -((U_n * mask_m[None, :]) @ Vt_n),
            "muon_ns5": np.asarray(jax.device_get(jit_ns5(G_j)), dtype=np.float64),
            "muon_pe5": np.asarray(jax.device_get(jit_pe5(G_j)), dtype=np.float64),
            "norm_sgd": -G_noisy / max(frob_n, 1e-12),
        }
        for c_b in [0.1, 0.2, 0.3, 0.5]:
            kappa = c_b * r
            res_svd = _solve_sagion_from_svd(U_n, s_n, Vt_n, kappa)
            methods[f"sagion_svd_c{c_b}"] = res_svd["lmo"]
            beta = math.sqrt(kappa * (2.0 - kappa / r))
            lam_init = frob_n / beta
            methods[f"fans_v0_c{c_b}"] = np.asarray(
                jax.device_get(jit_v0(G_j, jnp.asarray(lam_init, dtype=jnp.float32), jnp.asarray(kappa, dtype=jnp.float32))),
                dtype=np.float64,
            )
            methods[f"fans_spec_mm5_c{c_b}"] = np.asarray(
                jax.device_get(jit_mm(G_j, jnp.asarray(max(res_svd["lambda_star"], 1e-8), dtype=jnp.float32), jnp.asarray(kappa, dtype=jnp.float32), jnp.asarray(s_max_n, dtype=jnp.float32))),
                dtype=np.float64,
            )

        for tl in [0.05, 0.15, 0.4]:
            methods[f"fixed_ridge_tl{tl}"] = np.asarray(jax.device_get(jit_ridge(G_j, tl)), dtype=np.float64)
        for om in [0.2, 0.5]:
            methods[f"fmuon_w{om}"] = np.asarray(jax.device_get(jit_fmuon(G_j, om)), dtype=np.float64)

        for mname, delta in methods.items():
            rows.append({**c, "method": mname, **eval_delta(delta)})

    return {"mode": "mc_spectra", "rows": rows}


# ---------------------------------------------------------------------------
# Experiment B: Task 1 — Ill-Conditioned Stochastic Matrix Quadratics
# ---------------------------------------------------------------------------
def run_quadratics_task(cfg: dict[str, Any]) -> dict[str, Any]:
    d = int(cfg["d"])
    steps = int(cfg.get("steps", 500))
    regime = cfg["regime"]
    opt_name = cfg["opt_name"]
    opt_cfg = cfg.get("opt_cfg", {})
    lr_grid = [float(x) for x in cfg["lr_grid"]]
    tune_seeds = [int(s) for s in cfg["tune_seeds"]]
    eval_seeds = [int(s) for s in cfg["eval_seeds"]]
    momentum_alpha = float(cfg.get("momentum_alpha", 0.1))

    is_adamw = opt_name == "adamw"
    if not is_adamw:
        init_ps, lmo_fn = make_matrix_lmo_fn(opt_name, opt_cfg)

    def build_problem(seed: int):
        rng = np.random.default_rng(seed)
        s_a = np.geomspace(1.0, 1.0 / 30.0, d)
        s_a[:12] = np.linspace(4.0, 1.5, 12)
        s_b = np.geomspace(1.0, 1.0 / 15.0, d)
        s_b[:8] = np.linspace(3.0, 1.2, 8)
        Ua = np.linalg.qr(rng.standard_normal((d, d)), mode="reduced")[0]
        Ub = np.linalg.qr(rng.standard_normal((d, d)), mode="reduced")[0]
        A = (Ua * s_a[None, :]) @ Ua.T
        B = (Ub * s_b[None, :]) @ Ub.T
        s_w = np.arange(1, d + 1, dtype=np.float64) ** (-0.7)
        s_w = s_w * (math.sqrt(d) / math.sqrt(float(np.sum(s_w**2))))
        W_star = make_matrix_from_spectrum(rng, d, d, s_w)
        scale_ab = math.sqrt(float(np.mean(s_a**2) * np.mean(s_b**2)))
        A = A / math.sqrt(scale_ab)
        B = B / math.sqrt(scale_ab)
        W0 = rng.standard_normal((d, d)) / math.sqrt(d)
        Q_rot = np.linalg.qr(rng.standard_normal((d, 4)), mode="reduced")[0]
        return (
            jnp.asarray(A, dtype=jnp.float32),
            jnp.asarray(B, dtype=jnp.float32),
            jnp.asarray(W_star, dtype=jnp.float32),
            jnp.asarray(W0, dtype=jnp.float32),
            jnp.asarray(Q_rot, dtype=jnp.float32),
        )

    @jax.jit
    def eval_run(A: jax.Array, B: jax.Array, W_star0: jax.Array, W0: jax.Array, Q_rot: jax.Array, lr: jax.Array, key: jax.Array):
        A2 = jnp.matmul(A.T, A)
        B2 = jnp.matmul(B.T, B)

        def loss_fn(W, W_tgt):
            R = jnp.matmul(A, jnp.matmul(W - W_tgt, B))
            return 0.5 * jnp.sum(R * R)

        if is_adamw:
            init_state = (W0, jnp.zeros_like(W0), jnp.zeros_like(W0), W_star0)
        else:
            init_state = (W0, jnp.zeros_like(W0), init_ps(W0), W_star0)

        def step_body(t, carry):
            if is_adamw:
                W, m_a, v_a, W_tgt = carry
            else:
                W, M, ps, W_tgt = carry

            if regime == "shifting_subspace":
                W_tgt = W_tgt + 0.004 * jnp.matmul(Q_rot, jnp.matmul(Q_rot.T, W_tgt))
                W_tgt = W_tgt * (jnp.linalg.norm(W_star0) / (jnp.linalg.norm(W_tgt) + 1e-8))

            G_clean = jnp.matmul(A2, jnp.matmul(W - W_tgt, B2))
            k_t = jax.random.fold_in(key, t)
            inv_sqrt_d = 1.0 / math.sqrt(float(d))

            if regime == "stationary_low_snr":
                z = jax.random.normal(k_t, (d, d), dtype=jnp.float32) * inv_sqrt_d
                G = G_clean + 0.35 * z
            elif regime == "annealing_snr":
                frac = t / float(steps)
                noise_lvl = 0.03 + 0.45 * (frac ** 1.5)
                z = jax.random.normal(k_t, (d, d), dtype=jnp.float32) * inv_sqrt_d
                G = G_clean + noise_lvl * z
            elif regime == "heavy_tailed":
                k1, k2 = jax.random.split(k_t)
                z_n = jax.random.normal(k1, (d, d), dtype=jnp.float32)
                g_c = jax.random.gamma(k2, 1.5, shape=(d, d), dtype=jnp.float32) * 2.0
                t_z = z_n / jnp.sqrt(jnp.maximum(g_c / 3.0, 1e-4))
                t_z = (t_z / math.sqrt(3.0)) * inv_sqrt_d
                G = G_clean + 0.35 * t_z
            elif regime == "shifting_subspace":
                z = jax.random.normal(k_t, (d, d), dtype=jnp.float32) * inv_sqrt_d
                G = G_clean + 0.20 * z
            else:
                raise ValueError(regime)

            if is_adamw:
                b1, b2 = 0.9, 0.999
                m_a = b1 * m_a + (1.0 - b1) * G
                v_a = b2 * v_a + (1.0 - b2) * (G * G)
                m_hat = m_a / (1.0 - b1 ** (t + 1))
                v_hat = v_a / (1.0 - b2 ** (t + 1))
                W = W - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
                return (W, m_a, v_a, W_tgt)
            else:
                M = (1.0 - momentum_alpha) * M + momentum_alpha * G
                delta, ps_new = lmo_fn(M, ps)
                W = W + lr * delta
                return (W, M, ps_new, W_tgt)

        final_carry = jax.lax.fori_loop(0, steps, step_body, init_state)
        W_f = final_carry[0]
        W_tgt_f = final_carry[-1]
        f_init = loss_fn(W0, W_star0)
        f_final = loss_fn(W_f, W_tgt_f)
        err_final = jnp.linalg.norm(W_f - W_tgt_f) / (jnp.linalg.norm(W_tgt_f) + 1e-12)
        return f_init, f_final, err_final

    prob_cache: dict[int, Any] = {}

    def run_single(seed: int, lr: float):
        if seed not in prob_cache:
            prob_cache[seed] = build_problem(seed)
        A, B, W_star0, W0, Q_rot = prob_cache[seed]
        fi, ff, ef = eval_run(A, B, W_star0, W0, Q_rot, jnp.asarray(lr, dtype=jnp.float32), jax.random.PRNGKey(seed + 9999))
        return float(jax.device_get(fi)), float(jax.device_get(ff)), float(jax.device_get(ef))

    lr_scores = []
    for lr in lr_grid:
        losses = []
        for s in tune_seeds:
            _, ff, _ = run_single(s, lr)
            losses.append(ff if np.isfinite(ff) else 1e9)
        lr_scores.append((float(np.mean(losses)), lr))
    lr_scores.sort(key=lambda x: x[0])
    best_lr = lr_scores[0][1]

    final_losses, final_errs, rel_losses = [], [], []
    for s in eval_seeds:
        fi, ff, ef = run_single(s, best_lr)
        final_losses.append(ff)
        final_errs.append(ef)
        rel_losses.append(ff / max(fi, 1e-12))

    return {
        "mode": "task1_quadratics",
        "d": d,
        "regime": regime,
        "opt_name": opt_name,
        "opt_cfg": opt_cfg,
        "best_lr": best_lr,
        "lr_tuning_curve": [{"lr": lr, "tune_loss": sc} for sc, lr in lr_scores],
        "final_losses": final_losses,
        "final_rel_errs": final_errs,
        "final_loss_stats": bootstrap_ci(final_losses),
        "rel_loss_stats": bootstrap_ci(rel_losses),
        "param_err_stats": bootstrap_ci(final_errs),
    }


# ---------------------------------------------------------------------------
# Experiment C: Task 2 — SwiGLU Residual MLP & Deep Linear muP Width Scaling
# ---------------------------------------------------------------------------
def run_mlp_task(cfg: dict[str, Any]) -> dict[str, Any]:
    d = int(cfg["d"])
    aspect = int(cfg.get("aspect", 4))
    arch = cfg.get("arch", "swiglu")
    steps = int(cfg.get("steps", 350))
    batch_size = int(cfg.get("batch_size", 64))
    label_noise = float(cfg.get("label_noise", 0.35))
    opt_name = cfg["opt_name"]
    opt_cfg = cfg.get("opt_cfg", {})
    lr_grid = [float(x) for x in cfg["lr_grid"]]
    tune_seeds = [int(s) for s in cfg["tune_seeds"]]
    eval_seeds = [int(s) for s in cfg["eval_seeds"]]
    momentum_alpha = float(cfg.get("momentum_alpha", 0.1))

    is_adamw = opt_name == "adamw"
    if not is_adamw:
        init_ps, lmo_fn = make_matrix_lmo_fn(opt_name, opt_cfg)

    hidden = aspect * d
    x_scale = jnp.asarray((np.arange(1, d + 1, dtype=np.float32)) ** (-0.5))
    x_scale = x_scale / jnp.sqrt(jnp.mean(x_scale ** 2))

    def init_params(key):
        ks = jax.random.split(key, 8)
        if arch == "swiglu":
            return {
                "g1": jax.random.normal(ks[0], (d, hidden), dtype=jnp.float32) / math.sqrt(d),
                "u1": jax.random.normal(ks[1], (d, hidden), dtype=jnp.float32) / math.sqrt(d),
                "d1": jax.random.normal(ks[2], (hidden, d), dtype=jnp.float32) / math.sqrt(hidden),
                "g2": jax.random.normal(ks[3], (d, hidden), dtype=jnp.float32) / math.sqrt(d),
                "u2": jax.random.normal(ks[4], (d, hidden), dtype=jnp.float32) / math.sqrt(d),
                "d2": jax.random.normal(ks[5], (hidden, d), dtype=jnp.float32) / math.sqrt(hidden),
            }
        return {
            "l1": jax.random.normal(ks[0], (d, hidden), dtype=jnp.float32) / math.sqrt(d),
            "l2": jax.random.normal(ks[1], (hidden, hidden), dtype=jnp.float32) / math.sqrt(hidden),
            "l3": jax.random.normal(ks[2], (hidden, d), dtype=jnp.float32) / math.sqrt(hidden),
        }

    def forward(params, X):
        h = X
        if arch == "swiglu":
            for b in ["1", "2"]:
                rms = jnp.sqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
                hn = (h / rms).astype(jnp.bfloat16)
                gate = jax.nn.silu(jnp.matmul(hn, params[f"g{b}"].astype(jnp.bfloat16), preferred_element_type=jnp.float32))
                up = jnp.matmul(hn, params[f"u{b}"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
                down = jnp.matmul((gate * up).astype(jnp.bfloat16), params[f"d{b}"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
                h = h + 0.5 * down
        else:
            h = jnp.matmul(h.astype(jnp.bfloat16), params["l1"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
            h = jnp.matmul(h.astype(jnp.bfloat16), params["l2"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
            h = jnp.matmul(h.astype(jnp.bfloat16), params["l3"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        return h

    @jax.jit
    def eval_run(key: jax.Array, lr_base: jax.Array):
        k_t, k_s, k_eval = jax.random.split(key, 3)
        teacher_params = init_params(k_t)
        student_params = init_params(k_s)

        X_val = jax.random.normal(k_eval, (512, d), dtype=jnp.float32) * x_scale[None, :]
        Y_val = forward(teacher_params, X_val)

        def batch_loss(params, X, Y_noisy):
            return 0.5 * jnp.mean((forward(params, X) - Y_noisy) ** 2)

        def clean_val_loss(params):
            return 0.5 * jnp.mean((forward(params, X_val) - Y_val) ** 2)

        if is_adamw:
            opt_state = (
                jax.tree_util.tree_map(jnp.zeros_like, student_params),
                jax.tree_util.tree_map(jnp.zeros_like, student_params),
            )
        else:
            opt_state = (
                jax.tree_util.tree_map(jnp.zeros_like, student_params),
                jax.tree_util.tree_map(init_ps, student_params),
            )

        def step_fn(t, carry):
            params, ost = carry
            kt = jax.random.fold_in(key, 10000 + t)
            kx, ky = jax.random.split(kt)
            X_b = jax.random.normal(kx, (batch_size, d), dtype=jnp.float32) * x_scale[None, :]
            Y_clean = forward(teacher_params, X_b)
            Y_noisy = Y_clean + label_noise * jax.random.normal(ky, Y_clean.shape, dtype=jnp.float32)
            _, grads = jax.value_and_grad(batch_loss)(params, X_b, Y_noisy)

            if is_adamw:
                m_a, v_a = ost
                b1, b2 = 0.9, 0.999
                m_a = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_a, grads)
                v_a = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_a, grads)

                def upd_adam(w, m, v):
                    mh = m / (1.0 - b1 ** (t + 1))
                    vh = v / (1.0 - b2 ** (t + 1))
                    eta_w = lr_base * (256.0 / float(w.shape[0]))
                    return w - eta_w * mh / (jnp.sqrt(vh) + 1e-8)

                return (jax.tree_util.tree_map(upd_adam, params, m_a, v_a), (m_a, v_a))
            else:
                M_st, ps_st = ost
                M_st = jax.tree_util.tree_map(lambda m, g: (1.0 - momentum_alpha) * m + momentum_alpha * g, M_st, grads)
                new_params, new_ps = {}, {}
                for name in params:
                    W = params[name]
                    delta, ps_new = lmo_fn(M_st[name], ps_st[name])
                    d_in, d_out = W.shape
                    eta_w = lr_base * math.sqrt(float(d_out) / float(d_in))
                    new_params[name] = W + eta_w * delta
                    new_ps[name] = ps_new
                return (new_params, (M_st, new_ps))

        val0 = clean_val_loss(student_params)
        final_params, _ = jax.lax.fori_loop(0, steps, step_fn, (student_params, opt_state))
        valf = clean_val_loss(final_params)
        return val0, valf

    def run_single(seed: int, lr_base: float):
        v0, vf = eval_run(jax.random.PRNGKey(seed), jnp.asarray(lr_base, dtype=jnp.float32))
        return float(jax.device_get(v0)), float(jax.device_get(vf))

    lr_scores = []
    for lr in lr_grid:
        vals = []
        for s in tune_seeds:
            _, vf = run_single(s, lr)
            vals.append(vf if np.isfinite(vf) else 1e9)
        lr_scores.append((float(np.mean(vals)), lr))
    lr_scores.sort(key=lambda x: x[0])
    best_lr = lr_scores[0][1]

    final_vals, rel_vals = [], []
    for s in eval_seeds:
        v0, vf = run_single(s, best_lr)
        final_vals.append(vf)
        rel_vals.append(vf / max(v0, 1e-12))

    return {
        "mode": "task2_mlp_mup",
        "d": d,
        "aspect": aspect,
        "arch": arch,
        "opt_name": opt_name,
        "opt_cfg": opt_cfg,
        "best_lr": best_lr,
        "lr_tuning_curve": [{"lr": lr, "tune_loss": sc} for sc, lr in lr_scores],
        "final_val_losses": final_vals,
        "final_val_stats": bootstrap_ci(final_vals),
        "rel_val_stats": bootstrap_ci(rel_vals),
    }


# ---------------------------------------------------------------------------
# Experiment D: Task 3 — Noisy Transformer Attention + FFN with Zipfian Tokens
# ---------------------------------------------------------------------------
def run_transformer_task(cfg: dict[str, Any]) -> dict[str, Any]:
    d = int(cfg["d"])
    n_heads = int(cfg.get("n_heads", 4))
    head_dim = d // n_heads
    seq_len = int(cfg.get("seq_len", 64))
    vocab_size = int(cfg.get("vocab_size", 1024))
    batch_size = int(cfg.get("batch_size", 32))
    steps = int(cfg.get("steps", 350))
    label_noise = float(cfg.get("label_noise", 0.40))
    opt_name = cfg["opt_name"]
    opt_cfg = cfg.get("opt_cfg", {})
    lr_grid = [float(x) for x in cfg["lr_grid"]]
    tune_seeds = [int(s) for s in cfg["tune_seeds"]]
    eval_seeds = [int(s) for s in cfg["eval_seeds"]]
    momentum_alpha = float(cfg.get("momentum_alpha", 0.1))

    is_adamw = opt_name == "adamw"
    if not is_adamw:
        init_ps, lmo_fn = make_matrix_lmo_fn(opt_name, opt_cfg)

    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    probs = ranks ** (-1.05)
    probs /= np.sum(probs)
    log_probs = jnp.asarray(np.log(probs), dtype=jnp.float32)

    def init_block(key):
        ks = jax.random.split(key, 8)
        ffn = 4 * d
        return {
            "wq": jax.random.normal(ks[0], (d, d), dtype=jnp.float32) / math.sqrt(d),
            "wk": jax.random.normal(ks[1], (d, d), dtype=jnp.float32) / math.sqrt(d),
            "wv": jax.random.normal(ks[2], (d, d), dtype=jnp.float32) / math.sqrt(d),
            "wo": jax.random.normal(ks[3], (d, d), dtype=jnp.float32) / math.sqrt(d),
            "wg": jax.random.normal(ks[4], (d, ffn), dtype=jnp.float32) / math.sqrt(d),
            "wu": jax.random.normal(ks[5], (d, ffn), dtype=jnp.float32) / math.sqrt(d),
            "wd": jax.random.normal(ks[6], (ffn, d), dtype=jnp.float32) / math.sqrt(ffn),
        }

    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))

    def forward_block(params, X):
        B, T, _ = X.shape
        rms1 = jnp.sqrt(jnp.mean(X * X, axis=-1, keepdims=True) + 1e-5)
        Xn = (X / rms1).astype(jnp.bfloat16)

        q = jnp.matmul(Xn, params["wq"].astype(jnp.bfloat16), preferred_element_type=jnp.float32).reshape(B, T, n_heads, head_dim)
        k = jnp.matmul(Xn, params["wk"].astype(jnp.bfloat16), preferred_element_type=jnp.float32).reshape(B, T, n_heads, head_dim)
        v = jnp.matmul(Xn, params["wv"].astype(jnp.bfloat16), preferred_element_type=jnp.float32).reshape(B, T, n_heads, head_dim)

        scores = jnp.einsum("bthd,bshd->bhts", q, k) / math.sqrt(head_dim)
        scores = jnp.where(causal_mask[None, None, :, :], scores, -1e9)
        attn = jax.nn.softmax(scores, axis=-1)
        out = jnp.einsum("bhts,bshd->bthd", attn, v).reshape(B, T, d)
        X1 = X + jnp.matmul(out.astype(jnp.bfloat16), params["wo"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)

        rms2 = jnp.sqrt(jnp.mean(X1 * X1, axis=-1, keepdims=True) + 1e-5)
        X1n = (X1 / rms2).astype(jnp.bfloat16)
        gate = jax.nn.silu(jnp.matmul(X1n, params["wg"].astype(jnp.bfloat16), preferred_element_type=jnp.float32))
        up = jnp.matmul(X1n, params["wu"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        down = jnp.matmul((gate * up).astype(jnp.bfloat16), params["wd"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        return X1 + down

    @jax.jit
    def eval_run(key: jax.Array, lr_base: jax.Array):
        k_emb, k_pos, k_t, k_s, k_eval = jax.random.split(key, 5)
        E = jax.random.normal(k_emb, (vocab_size, d), dtype=jnp.float32) / math.sqrt(d)
        E = E / (jnp.sqrt(jnp.mean(E * E, axis=-1, keepdims=True)) + 1e-6)
        pos = jax.random.normal(k_pos, (seq_len, d), dtype=jnp.float32) * 0.2

        teacher = init_block(k_t)
        student = init_block(k_s)

        tok_val = jax.random.categorical(k_eval, log_probs, shape=(64, seq_len))
        X_val = E[tok_val] + pos[None, :, :]
        Y_val = forward_block(teacher, X_val)

        def batch_loss(params, X, Y_noisy):
            return 0.5 * jnp.mean((forward_block(params, X) - Y_noisy) ** 2)

        def clean_val_loss(params):
            return 0.5 * jnp.mean((forward_block(params, X_val) - Y_val) ** 2)

        if is_adamw:
            opt_state = (
                jax.tree_util.tree_map(jnp.zeros_like, student),
                jax.tree_util.tree_map(jnp.zeros_like, student),
            )
        else:
            opt_state = (
                jax.tree_util.tree_map(jnp.zeros_like, student),
                jax.tree_util.tree_map(init_ps, student),
            )

        def step_fn(t, carry):
            params, ost = carry
            kt = jax.random.fold_in(key, 20000 + t)
            kx, ky = jax.random.split(kt)
            toks = jax.random.categorical(kx, log_probs, shape=(batch_size, seq_len))
            X_b = E[toks] + pos[None, :, :]
            Y_clean = forward_block(teacher, X_b)
            Y_noisy = Y_clean + label_noise * jax.random.normal(ky, Y_clean.shape, dtype=jnp.float32)
            _, grads = jax.value_and_grad(batch_loss)(params, X_b, Y_noisy)

            if is_adamw:
                m_a, v_a = ost
                b1, b2 = 0.9, 0.999
                m_a = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_a, grads)
                v_a = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_a, grads)

                def upd(w, m, v):
                    mh = m / (1.0 - b1 ** (t + 1))
                    vh = v / (1.0 - b2 ** (t + 1))
                    return w - lr_base * (256.0 / float(w.shape[0])) * mh / (jnp.sqrt(vh) + 1e-8)

                return (jax.tree_util.tree_map(upd, params, m_a, v_a), (m_a, v_a))
            else:
                M_st, ps_st = ost
                M_st = jax.tree_util.tree_map(lambda m, g: (1.0 - momentum_alpha) * m + momentum_alpha * g, M_st, grads)
                new_p, new_ps = {}, {}
                for name in params:
                    W = params[name]
                    delta, ps_n = lmo_fn(M_st[name], ps_st[name])
                    d_in, d_out = W.shape
                    eta_w = lr_base * math.sqrt(float(d_out) / float(d_in))
                    new_p[name] = W + eta_w * delta
                    new_ps[name] = ps_n
                return (new_p, (M_st, new_ps))

        v0 = clean_val_loss(student)
        fp, _ = jax.lax.fori_loop(0, steps, step_fn, (student, opt_state))
        vf = clean_val_loss(fp)
        return v0, vf

    def run_single(seed: int, lr_base: float):
        v0, vf = eval_run(jax.random.PRNGKey(seed), jnp.asarray(lr_base, dtype=jnp.float32))
        return float(jax.device_get(v0)), float(jax.device_get(vf))

    lr_scores = []
    for lr in lr_grid:
        vals = []
        for s in tune_seeds:
            _, vf = run_single(s, lr)
            vals.append(vf if np.isfinite(vf) else 1e9)
        lr_scores.append((float(np.mean(vals)), lr))
    lr_scores.sort(key=lambda x: x[0])
    best_lr = lr_scores[0][1]

    final_vals, rel_vals = [], []
    for s in eval_seeds:
        v0, vf = run_single(s, best_lr)
        final_vals.append(vf)
        rel_vals.append(vf / max(v0, 1e-12))

    return {
        "mode": "task3_transformer",
        "d": d,
        "opt_name": opt_name,
        "opt_cfg": opt_cfg,
        "best_lr": best_lr,
        "lr_tuning_curve": [{"lr": lr, "tune_loss": sc} for sc, lr in lr_scores],
        "final_val_losses": final_vals,
        "final_val_stats": bootstrap_ci(final_vals),
        "rel_val_stats": bootstrap_ci(rel_vals),
    }


def _lr_grid_for_opt(opt_name: str, opt_cfg: dict[str, Any], base_muon_grid: list[float]) -> list[float]:
    if opt_name == "adamw":
        return [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    if "c_budget" in opt_cfg:
        c = float(opt_cfg["c_budget"])
        scale = 1.0 / math.sqrt(c * (2.0 - c))
        return [round(lr * scale, 6) for lr in base_muon_grid]
    if opt_name == "fixed_ridge":
        return [round(lr * 2.0, 6) for lr in base_muon_grid]
    if opt_name == "norm_sgd":
        return [lr * 8.0 for lr in base_muon_grid]
    return list(base_muon_grid)


def run_all_pillar2_3() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Experiment A: Monte Carlo Spectra (384 trials across 32 TPU slots)
    mc_cases = []
    for spec in ["spiked", "two_scale_outlier", "power_law"]:
        for noise_scale in [0.1, 0.4, 1.0, 2.0]:
            for heavy_tailed in [False, True]:
                for s_i in range(16):
                    mc_cases.append(
                        {
                            "seed": 30000 + len(mc_cases),
                            "m": 512,
                            "n": 512,
                            "spectrum": spec,
                            "noise_scale": noise_scale,
                            "heavy_tailed": heavy_tailed,
                        }
                    )
    mc_shards = [{"mode": "mc_spectra", "cases": []} for _ in range(32)]
    for i, c in enumerate(mc_cases):
        mc_shards[i % 32]["cases"].append(c)
    print(f"Dispatching {len(mc_cases)} MC spectrum trials across 32 TPU slots...")
    t0 = time.perf_counter()
    mc_res = run_32chip_shards("analysis/pillar2_3_dynamics.py", mc_shards, job_tag="p23_mc", chips_per_slot=1, skip_existing=True)
    mc_rows = [r for res in mc_res for r in res["rows"]]
    print(f"MC spectra done in {time.perf_counter() - t0:.1f}s ({len(mc_rows)} method-rows)")

    def opt_suite(include_svd: bool = True) -> list[tuple[str, dict[str, Any]]]:
        suite: list[tuple[str, dict[str, Any]]] = []
        if include_svd:
            suite.extend([
                ("muon_svd", {}),
                ("sagion_svd", {"c_budget": 0.1}),
                ("sagion_svd", {"c_budget": 0.25}),
                ("sagion_svd", {"c_budget": 0.4}),
            ])
        suite.extend([
            ("muon_ns5", {}),
            ("muon_pe5", {}),
            ("sagion_fans_v0", {"c_budget": 0.1, "K": 5}),
            ("sagion_fans_v0", {"c_budget": 0.25, "K": 5}),
            ("sagion_fans_v0", {"c_budget": 0.4, "K": 5}),
            ("sagion_fans_mixed", {"c_budget": 0.25, "K": 5}),
            ("fixed_ridge", {"tilde_lam": 0.15, "norm_mode": "frobenius"}),
            ("fixed_ridge", {"tilde_lam": 0.30, "norm_mode": "frobenius"}),
            ("fmuon", {"omega": 0.25, "rho": 1.0}),
            ("norm_sgd", {}),
            ("adamw", {}),
        ])
        return suite

    # 2. Task 1: Quadratics (d=512, 4 regimes x 15 optimizers = 60 shards across 32 TPU slots)
    t1_shards = []
    base_q_grid = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0]
    for regime in ["stationary_low_snr", "annealing_snr", "heavy_tailed", "shifting_subspace"]:
        for opt_name, opt_cfg in opt_suite(include_svd=True):
            t1_shards.append(
                {
                    "mode": "task1_quadratics",
                    "d": 512,
                    "steps": 500,
                    "regime": regime,
                    "opt_name": opt_name,
                    "opt_cfg": opt_cfg,
                    "lr_grid": _lr_grid_for_opt(opt_name, opt_cfg, base_q_grid),
                    "tune_seeds": [1, 2, 3],
                    "eval_seeds": list(range(101, 117)),
                }
            )
    print(f"Dispatching {len(t1_shards)} Task 1 quadratic optimizer configs across 32 TPU slots...")
    t0 = time.perf_counter()
    # Note: keep Task 1 original shard ordering so skip_existing=True reuses the 42 finished shards cleanly!
    # Wait: opt_suite order changed -> keep Task 1 using original order for skip_existing!
    t1_shards_orig = []
    def opt_suite_orig(include_svd: bool = True) -> list[tuple[str, dict[str, Any]]]:
        s = [
            ("muon_ns5", {}),
            ("muon_pe5", {}),
            ("sagion_fans_v0", {"c_budget": 0.1, "K": 5}),
            ("sagion_fans_v0", {"c_budget": 0.25, "K": 5}),
            ("sagion_fans_v0", {"c_budget": 0.4, "K": 5}),
            ("sagion_fans_mixed", {"c_budget": 0.25, "K": 5}),
            ("fixed_ridge", {"tilde_lam": 0.15, "norm_mode": "frobenius"}),
            ("fixed_ridge", {"tilde_lam": 0.30, "norm_mode": "frobenius"}),
            ("fmuon", {"omega": 0.25, "rho": 1.0}),
            ("norm_sgd", {}),
            ("adamw", {}),
        ]
        if include_svd:
            s.extend([("muon_svd", {}), ("sagion_svd", {"c_budget": 0.1}), ("sagion_svd", {"c_budget": 0.25}), ("sagion_svd", {"c_budget": 0.4})])
        return s
    for regime in ["stationary_low_snr", "annealing_snr", "heavy_tailed", "shifting_subspace"]:
        for opt_name, opt_cfg in opt_suite_orig(include_svd=True):
            t1_shards_orig.append(
                {
                    "mode": "task1_quadratics",
                    "d": 512,
                    "steps": 500,
                    "regime": regime,
                    "opt_name": opt_name,
                    "opt_cfg": opt_cfg,
                    "lr_grid": _lr_grid_for_opt(opt_name, opt_cfg, base_q_grid),
                    "tune_seeds": [1, 2, 3],
                    "eval_seeds": list(range(101, 117)),
                }
            )
    t1_res = run_32chip_shards("analysis/pillar2_3_dynamics.py", t1_shards_orig, job_tag="p23_t1", chips_per_slot=1, skip_existing=True)
    print(f"Task 1 done in {time.perf_counter() - t0:.1f}s")

    # 3. Task 2: SwiGLU MLP + muP Width Scaling (SVD first for balanced 32-slot scheduling!)
    t2_shards = []
    base_mlp_grid = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    for d, aspect, arch in [
        (256, 4, "swiglu"),
        (512, 4, "swiglu"),
        (1024, 4, "swiglu"),
        (2048, 4, "swiglu"),
        (512, 1, "swiglu"),
        (512, 1, "deep_linear"),
    ]:
        inc_svd = (d <= 256)
        for opt_name, opt_cfg in opt_suite(include_svd=inc_svd):
            t2_shards.append(
                {
                    "mode": "task2_mlp_mup",
                    "d": d,
                    "aspect": aspect,
                    "arch": arch,
                    "steps": 350,
                    "batch_size": 64,
                    "label_noise": 0.35,
                    "opt_name": opt_name,
                    "opt_cfg": opt_cfg,
                    "lr_grid": _lr_grid_for_opt(opt_name, opt_cfg, base_mlp_grid),
                    "tune_seeds": [11, 12],
                    "eval_seeds": list(range(201, 213)),
                }
            )
    # Sort slowest-first (SVD and larger d first) so all 32 slots balance evenly
    t2_shards.sort(key=lambda x: (0 if "svd" in x["opt_name"] else 1, -x["d"], -x["aspect"]))
    print(f"Dispatching {len(t2_shards)} Task 2 SwiGLU/Linear muP shards across 32 TPU slots...")
    t0 = time.perf_counter()
    t2_res = run_32chip_shards("analysis/pillar2_3_dynamics.py", t2_shards, job_tag="p23_t2", chips_per_slot=1, skip_existing=True)
    print(f"Task 2 done in {time.perf_counter() - t0:.1f}s")

    # 4. Task 3: Transformer Attention + FFN with Zipfian Tokens
    t3_shards = []
    base_tf_grid = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    for d in [256, 512]:
        inc_svd = d <= 256
        for opt_name, opt_cfg in opt_suite(include_svd=inc_svd):
            t3_shards.append(
                {
                    "mode": "task3_transformer",
                    "d": d,
                    "steps": 350,
                    "batch_size": 32,
                    "label_noise": 0.40,
                    "opt_name": opt_name,
                    "opt_cfg": opt_cfg,
                    "lr_grid": _lr_grid_for_opt(opt_name, opt_cfg, base_tf_grid),
                    "tune_seeds": [21, 22],
                    "eval_seeds": list(range(301, 313)),
                }
            )
    t3_shards.sort(key=lambda x: (0 if "svd" in x["opt_name"] else 1, -x["d"]))
    print(f"Dispatching {len(t3_shards)} Task 3 Transformer Zipfian shards across 32 TPU slots...")
    t0 = time.perf_counter()
    t3_res = run_32chip_shards("analysis/pillar2_3_dynamics.py", t3_shards, job_tag="p23_t3", chips_per_slot=1, skip_existing=True)
    print(f"Task 3 done in {time.perf_counter() - t0:.1f}s")

    out_path = RESULTS_DIR / "pillar2_3_summary.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "mc_spectra": mc_rows,
                "task1_quadratics": t1_res,
                "task2_mlp_mup": t2_res,
                "task3_transformer": t3_res,
            },
            f,
            indent=2,
        )
    print(f"Saved Pillar 2 & 3 results to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()
    if args.run_all:
        run_all_pillar2_3()
        return
    with open(args.config, "r") as f:
        cfg = json.load(f)
    mode = cfg["mode"]
    if mode == "mc_spectra":
        res = run_mc_spectra_shard(cfg)
    elif mode == "task1_quadratics":
        res = run_quadratics_task(cfg)
    elif mode == "task2_mlp_mup":
        res = run_mlp_task(cfg)
    elif mode == "task3_transformer":
        res = run_transformer_task(cfg)
    else:
        raise ValueError(mode)
    with open(args.output, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
