"""Stage 1B Iteration 2: FANS-v1, SNR-Adaptive Sagitta Budget, and Sagitta-Frobenius Hybrid on Tasks 1-3."""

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
from analysis.fans_v1 import fans_v1_jax
from analysis.optimizers import fixed_ridge_polar_jax, fmuon_jax, muon_ns_jax
from analysis.pillar2_3_dynamics import bootstrap_ci
from analysis.polynomials import JORDAN_MUON_5, POLAR_EXPRESS_5_OFFICIAL
from analysis.spectra import make_matrix_from_spectrum


def make_iter2_optimizer(opt_name: str, opt_cfg: dict[str, Any]):
    """
    Returns (init_ps(W), step_lmo(G_t, M_prev, M_cur, ps, t)) for matrix parameter W.
    """
    if opt_name in ("muon_ns5", "muon_pe5", "fmuon", "fixed_ridge", "norm_sgd"):
        def init_ps(W):
            return {"lam": jnp.asarray(1.0, dtype=jnp.float32), "rho": jnp.asarray(0.5, dtype=jnp.float32)}

        if opt_name == "muon_ns5":
            fn = lambda M: muon_ns_jax(M, (JORDAN_MUON_5,) * 5)
        elif opt_name == "muon_pe5":
            fn = lambda M: muon_ns_jax(M, POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01)
        elif opt_name == "fmuon":
            om = float(opt_cfg.get("omega", 0.25))
            fn = lambda M: fmuon_jax(M, omega=om, rho=1.0, schedule=POLAR_EXPRESS_5_OFFICIAL)
        elif opt_name == "fixed_ridge":
            tl = float(opt_cfg.get("tilde_lam", 0.15))
            fn = lambda M: fixed_ridge_polar_jax(M, tilde_lam=tl, schedule=POLAR_EXPRESS_5_OFFICIAL)
        else:
            def fn(M):
                mf = jnp.linalg.norm(M.astype(jnp.float32))
                return jnp.where(mf > 1e-12, -M.astype(jnp.float32) / mf, jnp.zeros_like(M, dtype=jnp.float32))

        def step_lmo(G_t, M_prev, M_cur, ps, t):
            return fn(M_cur), ps

        return init_ps, step_lmo

    if opt_name == "fans_v1":
        c_budget = float(opt_cfg["c_budget"])
        K = int(opt_cfg.get("K", 4))
        omega = float(opt_cfg.get("omega", 0.0))

        def init_ps(W):
            r = min(W.shape)
            kap = c_budget * r
            beta = math.sqrt(kap * (2.0 - kap / r))
            return {"lam": jnp.asarray(1.0 / beta, dtype=jnp.float32), "rho": jnp.asarray(0.5, dtype=jnp.float32)}

        def step_lmo(G_t, M_prev, M_cur, ps, t):
            r = min(M_cur.shape)
            kap = c_budget * r
            m_frob = jnp.linalg.norm(M_cur.astype(jnp.float32))
            lam_t = ps["lam"] * jnp.maximum(m_frob, 1e-12)
            lmo, lam_next, _ = fans_v1_jax(M_cur, lam_t, kappa=kap, K=K)
            new_tilde = jnp.where(m_frob > 1e-12, lam_next / jnp.maximum(m_frob, 1e-12), ps["lam"])
            if omega > 0.0:
                beta = math.sqrt(kap * (2.0 - kap / r))
                g_dir = jnp.where(m_frob > 1e-12, -M_cur.astype(jnp.float32) / jnp.maximum(m_frob, 1e-12), jnp.zeros_like(M_cur, dtype=jnp.float32))
                lmo = (1.0 - omega) * lmo + omega * beta * g_dir
            return lmo, {"lam": new_tilde, "rho": ps["rho"]}

        return init_ps, step_lmo

    if opt_name in ("sagion_adapt", "sagion_adapt_rms", "sagion_f_adapt"):
        c_min = float(opt_cfg.get("c_min", 0.12))
        c_max = float(opt_cfg.get("c_max", 0.85))
        K = int(opt_cfg.get("K", 4))
        omega = float(opt_cfg.get("omega", 0.20 if opt_name == "sagion_f_adapt" else 0.0))
        rms_match = (opt_name == "sagion_adapt_rms") or bool(opt_cfg.get("rms_match", False))
        rho_lo = float(opt_cfg.get("rho_lo", 0.12))
        rho_hi = float(opt_cfg.get("rho_hi", 0.78))

        def init_ps(W):
            r = min(W.shape)
            kap0 = 0.5 * (c_min + c_max) * r
            beta0 = math.sqrt(kap0 * (2.0 - kap0 / r))
            return {"lam": jnp.asarray(1.0 / beta0, dtype=jnp.float32), "rho": jnp.asarray(0.5, dtype=jnp.float32)}

        def step_lmo(G_t, M_prev, M_cur, ps, t):
            r = min(M_cur.shape)
            # Pre-update unbiased momentum-gradient correlation
            g_f = jnp.linalg.norm(G_t.astype(jnp.float32))
            mp_f = jnp.linalg.norm(M_prev.astype(jnp.float32))
            dot_gm = jnp.sum(G_t.astype(jnp.float32) * M_prev.astype(jnp.float32))
            rho_inst = jnp.where(t > 0, jnp.clip(dot_gm / jnp.maximum(g_f * mp_f, 1e-12), 0.0, 1.0), 0.5)
            rho_bar = 0.90 * ps["rho"] + 0.10 * rho_inst

            # Map rho_bar -> dynamic spectral budget ratio c_t in [c_min, c_max]
            frac = jnp.clip((rho_bar - rho_lo) / (rho_hi - rho_lo), 0.0, 1.0)
            c_t = c_min + (c_max - c_min) * (frac * frac)
            kap_t = c_t * float(r)

            m_frob = jnp.linalg.norm(M_cur.astype(jnp.float32))
            lam_t = ps["lam"] * jnp.maximum(m_frob, 1e-12)
            lmo, lam_next, _ = fans_v1_jax(M_cur, lam_t, kappa=kap_t, K=K)
            new_tilde = jnp.where(m_frob > 1e-12, lam_next / jnp.maximum(m_frob, 1e-12), ps["lam"])

            if omega > 0.0:
                beta_t = jnp.sqrt(kap_t * (2.0 - c_t))
                g_dir = jnp.where(m_frob > 1e-12, -M_cur.astype(jnp.float32) / jnp.maximum(m_frob, 1e-12), jnp.zeros_like(M_cur, dtype=jnp.float32))
                lmo = (1.0 - omega) * lmo + omega * beta_t * g_dir

            if rms_match:
                lmo = lmo / jnp.sqrt(jnp.maximum(c_t * (2.0 - c_t), 0.05))

            return lmo, {"lam": new_tilde, "rho": rho_bar}

        return init_ps, step_lmo

    raise ValueError(f"Unknown iter2 optimizer: {opt_name}")


def run_quadratics_iter2(cfg: dict[str, Any], make_opt_fn: Any = None) -> dict[str, Any]:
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
        init_ps, step_lmo = (make_opt_fn or make_iter2_optimizer)(opt_name, opt_cfg)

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
        return tuple(jnp.asarray(x, dtype=jnp.float32) for x in (A, B, W_star, W0, Q_rot))

    @jax.jit
    def eval_run(A, B, W_star0, W0, Q_rot, lr, key):
        A2 = jnp.matmul(A.T, A)
        B2 = jnp.matmul(B.T, B)

        def loss_fn(W, W_tgt):
            R = jnp.matmul(A, jnp.matmul(W - W_tgt, B))
            return 0.5 * jnp.sum(R * R)

        init_state = (W0, jnp.zeros_like(W0), jnp.zeros_like(W0), W_star0) if is_adamw else (W0, jnp.zeros_like(W0), init_ps(W0), W_star0)

        def step_body(t, carry):
            if is_adamw:
                W, m_a, v_a, W_tgt = carry
            else:
                W, M_prev, ps, W_tgt = carry
            if regime == "shifting_subspace":
                W_tgt = W_tgt + 0.004 * jnp.matmul(Q_rot, jnp.matmul(Q_rot.T, W_tgt))
                W_tgt = W_tgt * (jnp.linalg.norm(W_star0) / (jnp.linalg.norm(W_tgt) + 1e-8))
            G_clean = jnp.matmul(A2, jnp.matmul(W - W_tgt, B2))
            k_t = jax.random.fold_in(key, t)
            inv_sqrt_d = 1.0 / math.sqrt(float(d))
            if regime == "stationary_low_snr":
                G = G_clean + 0.35 * (jax.random.normal(k_t, (d, d), dtype=jnp.float32) * inv_sqrt_d)
            elif regime == "annealing_snr":
                noise_lvl = 0.03 + 0.45 * ((t / float(steps)) ** 1.5)
                G = G_clean + noise_lvl * (jax.random.normal(k_t, (d, d), dtype=jnp.float32) * inv_sqrt_d)
            elif regime == "heavy_tailed":
                k1, k2 = jax.random.split(k_t)
                z_n = jax.random.normal(k1, (d, d), dtype=jnp.float32)
                g_c = jax.random.gamma(k2, 1.5, shape=(d, d), dtype=jnp.float32) * 2.0
                G = G_clean + 0.35 * ((z_n / jnp.sqrt(jnp.maximum(g_c / 3.0, 1e-4)) / math.sqrt(3.0)) * inv_sqrt_d)
            elif regime == "shifting_subspace":
                G = G_clean + 0.20 * (jax.random.normal(k_t, (d, d), dtype=jnp.float32) * inv_sqrt_d)
            else:
                raise ValueError(regime)

            if is_adamw:
                b1, b2 = 0.9, 0.999
                m_a = b1 * m_a + (1.0 - b1) * G
                v_a = b2 * v_a + (1.0 - b2) * (G * G)
                W = W - lr * (m_a / (1.0 - b1 ** (t + 1))) / (jnp.sqrt(v_a / (1.0 - b2 ** (t + 1))) + 1e-8)
                return (W, m_a, v_a, W_tgt)
            M_cur = (1.0 - momentum_alpha) * M_prev + momentum_alpha * G
            delta, ps_new = step_lmo(G, M_prev, M_cur, ps, t)
            return (W + lr * delta, M_cur, ps_new, W_tgt)

        fc = jax.lax.fori_loop(0, steps, step_body, init_state)
        fi = loss_fn(W0, W_star0)
        ff = loss_fn(fc[0], fc[-1])
        return fi, ff

    prob_cache: dict[int, Any] = {}
    def run_single(seed: int, lr: float):
        if seed not in prob_cache:
            prob_cache[seed] = build_problem(seed)
        A, B, Ws, W0, Qr = prob_cache[seed]
        fi, ff = eval_run(A, B, Ws, W0, Qr, jnp.asarray(lr, dtype=jnp.float32), jax.random.PRNGKey(seed + 9999))
        fi_v = float(jax.device_get(fi))
        ff_v = float(jax.device_get(ff))
        return fi_v, (ff_v if np.isfinite(ff_v) else 1e9)

    lr_scores = sorted([(float(np.mean([run_single(s, lr)[1] for s in tune_seeds])), lr) for lr in lr_grid], key=lambda x: x[0])
    best_lr = lr_scores[0][1]
    final_losses = [run_single(s, best_lr)[1] for s in eval_seeds]
    return {
        "mode": "task1_quadratics", "d": d, "regime": regime, "opt_name": opt_name, "opt_cfg": opt_cfg,
        "best_lr": best_lr, "lr_tuning_curve": [{"lr": lr, "tune_loss": sc} for sc, lr in lr_scores],
        "final_losses": final_losses, "final_loss_stats": bootstrap_ci(final_losses),
    }


def run_mlp_iter2(cfg: dict[str, Any], make_opt_fn: Any = None) -> dict[str, Any]:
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
        init_ps, step_lmo = (make_opt_fn or make_iter2_optimizer)(opt_name, opt_cfg)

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
            for k in ["l1", "l2", "l3"]:
                h = jnp.matmul(h.astype(jnp.bfloat16), params[k].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        return h

    @jax.jit
    def eval_run(key, lr_base):
        k_t, k_s, k_eval = jax.random.split(key, 3)
        teacher = init_params(k_t)
        student = init_params(k_s)
        X_val = jax.random.normal(k_eval, (512, d), dtype=jnp.float32) * x_scale[None, :]
        Y_val = forward(teacher, X_val)

        def batch_loss(params, X, Y_noisy):
            return 0.5 * jnp.mean((forward(params, X) - Y_noisy) ** 2)

        opt_state = (jax.tree_util.tree_map(jnp.zeros_like, student), jax.tree_util.tree_map(jnp.zeros_like, student)) if is_adamw else (jax.tree_util.tree_map(jnp.zeros_like, student), jax.tree_util.tree_map(init_ps, student))

        def step_fn(t, carry):
            params, ost = carry
            kx, ky = jax.random.split(jax.random.fold_in(key, 10000 + t))
            X_b = jax.random.normal(kx, (batch_size, d), dtype=jnp.float32) * x_scale[None, :]
            Y_clean = forward(teacher, X_b)
            Y_noisy = Y_clean + label_noise * jax.random.normal(ky, Y_clean.shape, dtype=jnp.float32)
            _, grads = jax.value_and_grad(batch_loss)(params, X_b, Y_noisy)

            if is_adamw:
                m_a, v_a = ost
                b1, b2 = 0.9, 0.999
                m_a = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_a, grads)
                v_a = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_a, grads)
                def upd(w, m, v):
                    return w - lr_base * (256.0 / float(w.shape[0])) * (m / (1.0 - b1 ** (t + 1))) / (jnp.sqrt(v / (1.0 - b2 ** (t + 1))) + 1e-8)
                return (jax.tree_util.tree_map(upd, params, m_a, v_a), (m_a, v_a))
            M_prev, ps_st = ost
            M_cur = jax.tree_util.tree_map(lambda m, g: (1.0 - momentum_alpha) * m + momentum_alpha * g, M_prev, grads)
            new_p, new_ps = {}, {}
            for name in params:
                W = params[name]
                delta, ps_n = step_lmo(grads[name], M_prev[name], M_cur[name], ps_st[name], t)
                d_in, d_out = W.shape
                new_p[name] = W + lr_base * math.sqrt(float(d_out) / float(d_in)) * delta
                new_ps[name] = ps_n
            return (new_p, (M_cur, new_ps))

        fp, _ = jax.lax.fori_loop(0, steps, step_fn, (student, opt_state))
        return 0.5 * jnp.mean((forward(fp, X_val) - Y_val) ** 2)

    def run_single(seed: int, lr_base: float):
        vf = eval_run(jax.random.PRNGKey(seed), jnp.asarray(lr_base, dtype=jnp.float32))
        v = float(jax.device_get(vf))
        return v if np.isfinite(v) else 1e9

    lr_scores = sorted([(float(np.mean([run_single(s, lr) for s in tune_seeds])), lr) for lr in lr_grid], key=lambda x: x[0])
    best_lr = lr_scores[0][1]
    final_vals = [run_single(s, best_lr) for s in eval_seeds]
    return {
        "mode": "task2_mlp_mup", "d": d, "aspect": aspect, "arch": arch, "opt_name": opt_name, "opt_cfg": opt_cfg,
        "best_lr": best_lr, "lr_tuning_curve": [{"lr": lr, "tune_loss": sc} for sc, lr in lr_scores],
        "final_val_losses": final_vals, "final_val_stats": bootstrap_ci(final_vals),
    }


def run_transformer_iter2(cfg: dict[str, Any], make_opt_fn: Any = None) -> dict[str, Any]:
    d = int(cfg["d"])
    n_heads = 4
    head_dim = d // n_heads
    seq_len = 64
    vocab_size = 1024
    batch_size = 32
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
        init_ps, step_lmo = (make_opt_fn or make_iter2_optimizer)(opt_name, opt_cfg)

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
        Xn = (X / jnp.sqrt(jnp.mean(X * X, axis=-1, keepdims=True) + 1e-5)).astype(jnp.bfloat16)
        q = jnp.matmul(Xn, params["wq"].astype(jnp.bfloat16), preferred_element_type=jnp.float32).reshape(B, T, n_heads, head_dim)
        k = jnp.matmul(Xn, params["wk"].astype(jnp.bfloat16), preferred_element_type=jnp.float32).reshape(B, T, n_heads, head_dim)
        v = jnp.matmul(Xn, params["wv"].astype(jnp.bfloat16), preferred_element_type=jnp.float32).reshape(B, T, n_heads, head_dim)
        scores = jnp.where(causal_mask[None, None, :, :], jnp.einsum("bthd,bshd->bhts", q, k) / math.sqrt(head_dim), -1e9)
        out = jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(scores, axis=-1), v).reshape(B, T, d)
        X1 = X + jnp.matmul(out.astype(jnp.bfloat16), params["wo"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        X1n = (X1 / jnp.sqrt(jnp.mean(X1 * X1, axis=-1, keepdims=True) + 1e-5)).astype(jnp.bfloat16)
        gate = jax.nn.silu(jnp.matmul(X1n, params["wg"].astype(jnp.bfloat16), preferred_element_type=jnp.float32))
        up = jnp.matmul(X1n, params["wu"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        return X1 + jnp.matmul((gate * up).astype(jnp.bfloat16), params["wd"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)

    @jax.jit
    def eval_run(key, lr_base):
        k_emb, k_pos, k_t, k_s, k_eval = jax.random.split(key, 5)
        E = jax.random.normal(k_emb, (vocab_size, d), dtype=jnp.float32) / math.sqrt(d)
        E = E / (jnp.sqrt(jnp.mean(E * E, axis=-1, keepdims=True)) + 1e-6)
        pos = jax.random.normal(k_pos, (seq_len, d), dtype=jnp.float32) * 0.2
        teacher = init_block(k_t)
        student = init_block(k_s)
        X_val = E[jax.random.categorical(k_eval, log_probs, shape=(64, seq_len))] + pos[None, :, :]
        Y_val = forward_block(teacher, X_val)

        def batch_loss(params, X, Y_noisy):
            return 0.5 * jnp.mean((forward_block(params, X) - Y_noisy) ** 2)

        opt_state = (jax.tree_util.tree_map(jnp.zeros_like, student), jax.tree_util.tree_map(jnp.zeros_like, student)) if is_adamw else (jax.tree_util.tree_map(jnp.zeros_like, student), jax.tree_util.tree_map(init_ps, student))

        def step_fn(t, carry):
            params, ost = carry
            kx, ky = jax.random.split(jax.random.fold_in(key, 20000 + t))
            X_b = E[jax.random.categorical(kx, log_probs, shape=(batch_size, seq_len))] + pos[None, :, :]
            Y_clean = forward_block(teacher, X_b)
            Y_noisy = Y_clean + label_noise * jax.random.normal(ky, Y_clean.shape, dtype=jnp.float32)
            _, grads = jax.value_and_grad(batch_loss)(params, X_b, Y_noisy)

            if is_adamw:
                m_a, v_a = ost
                b1, b2 = 0.9, 0.999
                m_a = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_a, grads)
                v_a = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_a, grads)
                def upd(w, m, v):
                    return w - lr_base * (256.0 / float(w.shape[0])) * (m / (1.0 - b1 ** (t + 1))) / (jnp.sqrt(v / (1.0 - b2 ** (t + 1))) + 1e-8)
                return (jax.tree_util.tree_map(upd, params, m_a, v_a), (m_a, v_a))
            M_prev, ps_st = ost
            M_cur = jax.tree_util.tree_map(lambda m, g: (1.0 - momentum_alpha) * m + momentum_alpha * g, M_prev, grads)
            new_p, new_ps = {}, {}
            for name in params:
                W = params[name]
                delta, ps_n = step_lmo(grads[name], M_prev[name], M_cur[name], ps_st[name], t)
                d_in, d_out = W.shape
                new_p[name] = W + lr_base * math.sqrt(float(d_out) / float(d_in)) * delta
                new_ps[name] = ps_n
            return (new_p, (M_cur, new_ps))

        fp, _ = jax.lax.fori_loop(0, steps, step_fn, (student, opt_state))
        return 0.5 * jnp.mean((forward_block(fp, X_val) - Y_val) ** 2)

    def run_single(seed: int, lr_base: float):
        vf = eval_run(jax.random.PRNGKey(seed), jnp.asarray(lr_base, dtype=jnp.float32))
        v = float(jax.device_get(vf))
        return v if np.isfinite(v) else 1e9

    lr_scores = sorted([(float(np.mean([run_single(s, lr) for s in tune_seeds])), lr) for lr in lr_grid], key=lambda x: x[0])
    best_lr = lr_scores[0][1]
    final_vals = [run_single(s, best_lr) for s in eval_seeds]
    return {
        "mode": "task3_transformer", "d": d, "opt_name": opt_name, "opt_cfg": opt_cfg,
        "best_lr": best_lr, "lr_tuning_curve": [{"lr": lr, "tune_loss": sc} for sc, lr in lr_scores],
        "final_val_losses": final_vals, "final_val_stats": bootstrap_ci(final_vals),
    }


def _fine_lr_grid(opt_name: str, opt_cfg: dict[str, Any], base_grid: list[float]) -> list[float]:
    if opt_name == "adamw":
        return [3e-4, 6e-4, 1e-3, 2e-3, 3.5e-3, 6e-3, 1e-2, 2e-2]
    if "c_budget" in opt_cfg:
        c = float(opt_cfg["c_budget"])
        scale = 1.0 / math.sqrt(c * (2.0 - c))
        return [round(lr * scale, 6) for lr in base_grid]
    if opt_name == "fixed_ridge":
        return [round(lr * 2.0, 6) for lr in base_grid]
    if opt_name == "sagion_adapt_rms":
        return list(base_grid)
    if opt_name in ("sagion_adapt", "sagion_f_adapt"):
        # Center around ~1.3x Muon LR for c~0.35
        return [round(lr * 1.4, 6) for lr in base_grid]
    return list(base_grid)


def run_all_iter2() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Fine ~1.75x LR grid for fair peak tuning of every method
    fine_base = [0.002, 0.0035, 0.006, 0.01, 0.018, 0.032, 0.056, 0.1, 0.18]

    opt_suite = [
        ("muon_ns5", {}),
        ("muon_pe5", {}),
        ("fmuon", {"omega": 0.25}),
        ("fixed_ridge", {"tilde_lam": 0.15}),
        ("fans_v1", {"c_budget": 0.15, "K": 4, "omega": 0.0}),
        ("fans_v1", {"c_budget": 0.35, "K": 4, "omega": 0.0}),
        ("fans_v1", {"c_budget": 0.65, "K": 4, "omega": 0.0}),
        ("fans_v1", {"c_budget": 0.35, "K": 4, "omega": 0.20}),
        ("sagion_adapt", {"c_min": 0.12, "c_max": 0.85, "K": 4}),
        ("sagion_adapt_rms", {"c_min": 0.12, "c_max": 0.85, "K": 4}),
        ("sagion_f_adapt", {"c_min": 0.12, "c_max": 0.85, "K": 4, "omega": 0.20}),
        ("adamw", {}),
    ]

    shards: list[dict[str, Any]] = []
    # Task 1: Quadratics (4 regimes)
    for regime in ["stationary_low_snr", "annealing_snr", "heavy_tailed", "shifting_subspace"]:
        for opt_name, opt_cfg in opt_suite:
            shards.append({
                "mode": "task1_quadratics", "d": 512, "steps": 500, "regime": regime,
                "opt_name": opt_name, "opt_cfg": opt_cfg,
                "lr_grid": _fine_lr_grid(opt_name, opt_cfg, fine_base),
                "tune_seeds": [1, 2], "eval_seeds": list(range(101, 117)),
            })

    # Task 2: SwiGLU + Deep Linear
    for d, aspect, arch in [(512, 1, "deep_linear"), (256, 4, "swiglu"), (512, 4, "swiglu"), (1024, 4, "swiglu"), (2048, 4, "swiglu")]:
        for opt_name, opt_cfg in opt_suite:
            shards.append({
                "mode": "task2_mlp_mup", "d": d, "aspect": aspect, "arch": arch,
                "steps": 350, "batch_size": 64, "label_noise": 0.35,
                "opt_name": opt_name, "opt_cfg": opt_cfg,
                "lr_grid": _fine_lr_grid(opt_name, opt_cfg, fine_base),
                "tune_seeds": [11, 12], "eval_seeds": list(range(201, 213)),
            })

    # Task 3: Transformer Zipfian
    for d in [256, 512]:
        for opt_name, opt_cfg in opt_suite:
            shards.append({
                "mode": "task3_transformer", "d": d, "steps": 350, "label_noise": 0.40,
                "opt_name": opt_name, "opt_cfg": opt_cfg,
                "lr_grid": _fine_lr_grid(opt_name, opt_cfg, fine_base),
                "tune_seeds": [21, 22], "eval_seeds": list(range(301, 313)),
            })

    # Sort heaviest d=2048 shards first for optimal 32-chip load balance
    shards.sort(key=lambda x: (-x["d"], x["mode"]))
    print(f"Dispatching {len(shards)} Stage 1B Iteration 2 shards across 32 TPU slots...")
    t0 = time.perf_counter()
    res_list = run_32chip_shards("analysis/stage1b_iter2.py", shards, job_tag="s1b_i2", chips_per_slot=1, skip_existing=True)
    print(f"Stage 1B Iteration 2 done in {time.perf_counter() - t0:.1f}s")

    out_path = RESULTS_DIR / "stage1b_iter2_summary.json"
    with open(out_path, "w") as f:
        json.dump({"rows": res_list}, f, indent=2)
    print(f"Saved Stage 1B Iteration 2 results to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()
    if args.run_all:
        run_all_iter2()
        return
    with open(args.config, "r") as f:
        cfg = json.load(f)
    mode = cfg["mode"]
    if mode == "task1_quadratics":
        res = run_quadratics_iter2(cfg)
    elif mode == "task2_mlp_mup":
        res = run_mlp_iter2(cfg)
    elif mode == "task3_transformer":
        res = run_transformer_iter2(cfg)
    else:
        raise ValueError(mode)
    with open(args.output, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
