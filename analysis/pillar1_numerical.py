"""Pillar 1: Numerical & Algorithmic Stress Test (Exact-SVD vs FANS on TPU bf16/mixed/fp32)."""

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
from analysis.optimizers import exact_sagion_svd_np, fans_v0_jax
from analysis.polynomials import (
    EXACT_QUINTIC,
    JORDAN_MUON_5,
    POLAR_EXPRESS_5_OFFICIAL,
    compute_minimax_schedule,
)
from analysis.spectra import generate_spectrum


def _make_schedule(poly_name: str, K: int, mu0_hint: float = 0.05) -> list[tuple[float, float, float]]:
    if poly_name == "exact_quintic":
        return [EXACT_QUINTIC] * K
    if poly_name == "jordan":
        return [JORDAN_MUON_5] * K
    if poly_name == "polar_express_official":
        assert K == 5
        return list(POLAR_EXPRESS_5_OFFICIAL)
    if poly_name == "minimax":
        return compute_minimax_schedule(mu0_hint, K, 1.0, safety_factor=1.0 / 1.01, damping_end=False)
    raise ValueError(poly_name)


def _dtype_from_name(name: str) -> jnp.dtype:
    return jnp.bfloat16 if name == "bf16" else jnp.float32


def _solve_sagion_from_svd(U: np.ndarray, sigma: np.ndarray, Vt: np.ndarray, kappa: float) -> dict[str, Any]:
    """Exact fp64 SAGION solution from precomputed SVD (avoids repeating O(mn^2) SVD)."""
    r = sigma.shape[0]
    kappa = min(float(kappa), float(r))
    if sigma.size == 0 or sigma[0] <= 1e-30:
        return {"X_star": np.zeros((U.shape[0], Vt.shape[1])), "lambda_star": 0.0}
    nonzero = sigma > 1e-15 * max(1.0, float(sigma[0]))
    k0 = int(np.sum(nonzero))
    if k0 <= kappa + 1e-12:
        s_star = nonzero.astype(np.float64)
        return {"X_star": (U * s_star[None, :]) @ Vt, "lambda_star": 0.0}

    s_nz = sigma[nonzero]
    lo_theta = math.log(float(np.min(s_nz)) * 1e-8)
    hi_theta = math.log(math.sqrt(float(np.sum(s_nz**2)) / max(kappa, 1e-12)) * 2.0 + float(sigma[0]) * 2.0)

    def g_and_gp(theta: float) -> tuple[float, float]:
        lam = math.exp(theta)
        c = lam / np.sqrt(lam * lam + s_nz * s_nz)
        return float(np.sum(1.0 - c) - kappa), float(-np.sum(c * (1.0 - c * c)))

    while g_and_gp(lo_theta)[0] < 0.0:
        lo_theta -= 5.0
    while g_and_gp(hi_theta)[0] > 0.0:
        hi_theta += 5.0

    theta = 0.5 * (lo_theta + hi_theta)
    for _ in range(100):
        val, gp = g_and_gp(theta)
        if abs(val) <= 1e-13 * max(1.0, kappa):
            break
        if val > 0.0:
            lo_theta = max(lo_theta, theta)
        else:
            hi_theta = min(hi_theta, theta)
        cand = theta - val / gp if abs(gp) > 1e-30 else 0.5 * (lo_theta + hi_theta)
        theta = cand if (lo_theta < cand < hi_theta) else 0.5 * (lo_theta + hi_theta)

    lam_star = math.exp(theta)
    s_star = sigma / np.sqrt(lam_star * lam_star + sigma * sigma)
    X_star = (U * s_star[None, :]) @ Vt
    return {"X_star": X_star, "lambda_star": lam_star}


def run_static_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run static matrix LMO stress tests on a single TPU chip for grouped cases."""
    cases = cfg["cases"]
    out_rows: list[dict[str, Any]] = []

    mat_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    jit_cache: dict[tuple[Any, ...], Any] = {}

    for c in cases:
        seed = int(c["seed"])
        m, n = int(c["m"]), int(c["n"])
        r = min(m, n)
        c_budget = float(c["c_budget"])
        kappa = c_budget * r if c_budget > 0 else float(c["kappa_abs"])
        spec_kind = c["spectrum"]
        K = int(c["K"])
        poly_name = c["poly"]
        comp_name = c["compute_dtype"]
        state_name = c["state_dtype"]
        norm_mode = c["norm_mode"]
        denom_mode = c["denom_mode"]
        lam_init_mode = c.get("lam_init_mode", "exact")
        scale_factor = float(c.get("scale_factor", 1.0))

        mkey = (seed, m, n, spec_kind, scale_factor, c.get("low_rank", 0))
        if mkey not in mat_cache:
            rng = np.random.default_rng(seed)
            if spec_kind == "zero":
                G_np = np.zeros((m, n), dtype=np.float32)
                U = np.zeros((m, r), dtype=np.float64)
                sigma = np.zeros(r, dtype=np.float64)
                Vt = np.zeros((r, n), dtype=np.float64)
            else:
                sigma = generate_spectrum(
                    spec_kind,
                    r,
                    rng,
                    gamma=float(c.get("gamma", 1.0)),
                    spike_rank=int(c.get("spike_rank", 16)),
                    noise_std=float(c.get("noise_std", 0.05)),
                    cond=float(c.get("cond", 100.0)),
                    low_rank=int(c.get("low_rank", max(1, int(0.5 * kappa)))),
                ) * scale_factor
                # Use TPU/QR or numpy QR ONCE per matrix key
                U, _ = np.linalg.qr(rng.standard_normal((m, r)), mode="reduced")
                V, _ = np.linalg.qr(rng.standard_normal((n, r)), mode="reduced")
                Vt = V.T
                G_np = ((U * sigma[None, :]) @ Vt).astype(np.float32)
            mat_cache[mkey] = (G_np, U, sigma, Vt)

        G_np, U, sigma, Vt = mat_cache[mkey]
        exact = _solve_sagion_from_svd(U, sigma, Vt, kappa)
        X_star = exact["X_star"]
        lam_star = float(exact["lambda_star"])
        x_star_norm = float(np.linalg.norm(X_star, ord="fro"))

        if lam_init_mode == "exact":
            lam0 = max(lam_star, 1e-12 * max(1.0, float(np.linalg.norm(G_np))))
        elif lam_init_mode == "beta_inv":
            beta_k = math.sqrt(kappa * (2.0 - kappa / r))
            lam0 = float(np.linalg.norm(G_np)) / beta_k
        elif lam_init_mode == "perturbed_1.5x":
            lam0 = max(lam_star * 1.5, 1e-12)
        else:
            raise ValueError(lam_init_mode)

        mu0_hint = float(c.get("mu0_hint", 0.05))
        sched = _make_schedule(poly_name, K, mu0_hint=mu0_hint)

        key = (m, n, K, poly_name, comp_name, state_name, norm_mode, denom_mode)
        if key not in jit_cache:
            c_dt = _dtype_from_name(comp_name)
            s_dt = _dtype_from_name(state_name)

            def _fn(G_j: jax.Array, lam_j: jax.Array, pv_j: jax.Array, kap_j: jax.Array, smax_j: jax.Array):
                return fans_v0_jax(
                    G_j,
                    lam_j,
                    kappa=kap_j,
                    schedule=sched,
                    compute_dtype=c_dt,
                    state_dtype=s_dt,
                    accum_dtype=jnp.float32,
                    denom_mode=denom_mode,
                    norm_mode=norm_mode,
                    power_v=pv_j,
                    power_steps=int(c.get("power_steps", 2)),
                    safety_scale=float(c.get("safety_scale", 1.02)),
                    exact_smax=smax_j,
                )

            jit_cache[key] = jax.jit(_fn)

        fn = jit_cache[key]
        G_j = jnp.asarray(G_np, dtype=jnp.float32)
        lam_j = jnp.asarray(lam0, dtype=jnp.float32)
        kap_j = jnp.asarray(kappa, dtype=jnp.float32)
        smax_j = jnp.asarray(float(sigma[0]) if sigma.size > 0 else 0.0, dtype=jnp.float32)
        pv_init = jnp.ones((r,), dtype=jnp.float32) / math.sqrt(r)
        lmo_j, lam_next_j, info_j = fn(G_j, lam_j, pv_init, kap_j, smax_j)
        lmo_np = np.asarray(jax.device_get(lmo_j), dtype=np.float64)
        lam_next = float(jax.device_get(lam_next_j))
        info = {k: float(np.asarray(jax.device_get(v))) if np.asarray(v).ndim == 0 else None for k, v in info_j.items()}

        X_hat = -lmo_np
        if x_star_norm > 1e-12:
            rel_frob_err = float(np.linalg.norm(X_hat - X_star, ord="fro") / x_star_norm)
        else:
            rel_frob_err = float(np.linalg.norm(X_hat - X_star, ord="fro"))

        # Fast feasibility via symmetric Gram eigenvalues of X_hat^T X_hat (or X_hat X_hat^T)
        gram = (X_hat.T @ X_hat) if m >= n else (X_hat @ X_hat.T)
        eigs = np.clip(np.linalg.eigvalsh(gram), 0.0, None)
        s_hat = np.sqrt(eigs)
        op_hat = float(np.max(s_hat)) if s_hat.size > 0 else 0.0
        psi_hat = float(np.sum(1.0 - np.sqrt(np.clip(1.0 - np.minimum(s_hat, 1.0) ** 2, 0.0, 1.0)))) if op_hat <= 1.0 + 1e-5 else float("inf")

        lam_ratio = (lam_next / lam_star) if lam_star > 1e-15 else float("nan")
        out_rows.append(
            {
                **c,
                "r": r,
                "kappa": kappa,
                "lam_star": lam_star,
                "lam0": lam0,
                "lam_next": lam_next,
                "lam_next_over_star": lam_ratio,
                "rel_frob_err": rel_frob_err,
                "op_hat": op_hat,
                "psi_hat": psi_hat,
                "mu0": info["mu0"],
                "alpha": info["alpha"],
                "tr_C": info["tr_C"],
                "resid": info["resid"],
                "denom": info["denom"],
                "raw_step": info["raw_step"],
                "clipped_step": info["clipped_step"],
                "polar_trace_frac": info["polar_trace_frac"],
                "has_nan": bool(np.isnan(X_hat).any() or np.isnan(lam_next)),
            }
        )
    return {"mode": "static", "rows": out_rows}


def run_online_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run 2,000+ step non-stationary EMA trajectory comparing online FANS against exact-SVD at checkpoints."""
    cases = cfg["cases"]
    out_rows: list[dict[str, Any]] = []

    for c in cases:
        seed = int(c["seed"])
        m, n = int(c["m"]), int(c["n"])
        r = min(m, n)
        c_budget = float(c["c_budget"])
        kappa = c_budget * r
        steps = int(c.get("steps", 2000))
        ema_alpha = float(c.get("ema_alpha", 0.05))
        K = int(c["K"])
        poly_name = c["poly"]
        comp_name = c["compute_dtype"]
        state_name = c["state_dtype"]
        norm_mode = c["norm_mode"]
        denom_mode = c["denom_mode"]
        scale_jump_step = int(c.get("scale_jump_step", 1000))
        scale_jump_mult = float(c.get("scale_jump_mult", 1.0))

        rng = np.random.default_rng(seed)
        c_dt = _dtype_from_name(comp_name)
        s_dt = _dtype_from_name(state_name)
        sched = _make_schedule(poly_name, K, mu0_hint=float(c.get("mu0_hint", 0.05)))

        @jax.jit
        def step_fn(M_j: jax.Array, lam_j: jax.Array, pv_j: jax.Array):
            return fans_v0_jax(
                M_j,
                lam_j,
                kappa=kappa,
                schedule=sched,
                compute_dtype=c_dt,
                state_dtype=s_dt,
                accum_dtype=jnp.float32,
                denom_mode=denom_mode,
                norm_mode=norm_mode,
                power_v=pv_j,
                power_steps=int(c.get("power_steps", 1)),
                safety_scale=float(c.get("safety_scale", 1.02)),
            )

        U_base, _ = np.linalg.qr(rng.standard_normal((m, r)), mode="reduced")
        V_base, _ = np.linalg.qr(rng.standard_normal((n, r)), mode="reduced")
        sigma_base = generate_spectrum("power_law", r, rng, gamma=float(c.get("gamma", 1.0)))

        M_np = np.zeros((m, n), dtype=np.float32)
        beta_k = math.sqrt(kappa * (2.0 - kappa / r))
        tilde_lam = 1.0 / beta_k
        pv_j = jnp.ones((r,), dtype=jnp.float32) / math.sqrt(r)

        rel_lmo_errs = []
        lam_rel_errs = []
        polar_fracs = []
        neg_denoms = 0
        nan_steps = 0
        eval_every = int(c.get("eval_every", 100))

        Q_rot_u, _ = np.linalg.qr(rng.standard_normal((m, 4)), mode="reduced")

        t0 = time.perf_counter()
        for t in range(steps):
            U_base = U_base + 0.015 * (Q_rot_u @ (Q_rot_u.T @ U_base))
            if t % 50 == 0:
                U_base, _ = np.linalg.qr(U_base, mode="reduced")

            cur_scale = 1.0
            if t >= scale_jump_step and scale_jump_mult != 1.0:
                cur_scale = scale_jump_mult
            elif c.get("oscillate_scale", False):
                cur_scale = 10.0 ** (3.0 * math.sin(2.0 * math.pi * t / 400.0))

            noise = rng.standard_normal((m, n)) * (float(c.get("noise_scale", 0.3)) / math.sqrt(max(m, n)))
            G_t = cur_scale * (((U_base * sigma_base[None, :]) @ V_base.T) + noise)
            if t == 0:
                M_np = G_t.astype(np.float32)
            else:
                M_np = ((1.0 - ema_alpha) * M_np + ema_alpha * G_t).astype(np.float32)

            m_frob = float(np.linalg.norm(M_np))
            lam_t = tilde_lam * max(m_frob, 1e-12)
            lmo_j, lam_next_j, info_j = step_fn(jnp.asarray(M_np), jnp.asarray(lam_t, dtype=jnp.float32), pv_j)
            pv_j = info_j["power_v"]
            lam_next = float(jax.device_get(lam_next_j))
            denom_val = float(jax.device_get(info_j["denom"]))
            p_frac = float(jax.device_get(info_j["polar_trace_frac"]))
            if denom_val <= 0.0:
                neg_denoms += 1
            if np.isnan(lam_next):
                nan_steps += 1
                break
            tilde_lam = lam_next / max(m_frob, 1e-12)

            if t % eval_every == 0 or t == steps - 1:
                lmo_np = np.asarray(jax.device_get(lmo_j), dtype=np.float64)
                exact = exact_sagion_svd_np(M_np, kappa)
                X_star = -exact["lmo"]
                X_hat = -lmo_np
                rel_err = float(np.linalg.norm(X_hat - X_star, ord="fro") / max(np.linalg.norm(X_star, ord="fro"), 1e-12))
                lam_star = float(exact["lambda_star"])
                lam_err = abs(lam_next / lam_star - 1.0) if lam_star > 1e-15 else 0.0
                if t >= 100:
                    rel_lmo_errs.append(rel_err)
                    lam_rel_errs.append(lam_err)
                    polar_fracs.append(p_frac)

        elapsed = time.perf_counter() - t0
        out_rows.append(
            {
                **c,
                "kappa": kappa,
                "elapsed_s": elapsed,
                "mean_rel_lmo_err": float(np.mean(rel_lmo_errs)) if rel_lmo_errs else float("nan"),
                "max_rel_lmo_err": float(np.max(rel_lmo_errs)) if rel_lmo_errs else float("nan"),
                "final_rel_lmo_err": float(rel_lmo_errs[-1]) if rel_lmo_errs else float("nan"),
                "mean_lam_rel_err": float(np.mean(lam_rel_errs)) if lam_rel_errs else float("nan"),
                "max_lam_rel_err": float(np.max(lam_rel_errs)) if lam_rel_errs else float("nan"),
                "final_lam_rel_err": float(lam_rel_errs[-1]) if lam_rel_errs else float("nan"),
                "mean_polar_frac": float(np.mean(polar_fracs)) if polar_fracs else float("nan"),
                "neg_denom_count": neg_denoms,
                "nan_steps": nan_steps,
            }
        )
    return {"mode": "online", "rows": out_rows}


def run_all_pillar1() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Group static cases by (shape, spectrum) so each shard caches QR/SVD across c_budget/K/variants!
    static_groups: list[list[dict[str, Any]]] = []
    shapes = [(512, 512), (1024, 1024), (2048, 2048), (4096, 1024), (8192, 2048)]
    spectra_main = ["power_law", "power_law_noisy", "spiked", "two_scale_outlier", "ill_cond_exp", "flat"]
    seed_base = 1000

    for s_idx, (m, n) in enumerate(shapes):
        for spec in spectra_main:
            if (m, n) == (8192, 2048) and spec not in ("power_law_noisy", "two_scale_outlier", "flat"):
                continue
            grp = []
            for c_budget in ([0.3] if (m, n) == (8192, 2048) else [0.1, 0.3, 0.5]):
                for K in [3, 4, 5]:
                    for variant in [
                        {"poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "bf16", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "v0_bf16_frob"},
                        {"poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "v0_mixed_frob"},
                        {"poly": "exact_quintic", "compute_dtype": "fp32", "state_dtype": "fp32", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "v0_fp32_frob"},
                        {"poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_xtx", "tag": "spec_quintic_mixed"},
                        {"poly": "minimax", "mu0_hint": 0.05, "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_xtx", "tag": "spec_minimax_mixed"},
                    ]:
                        grp.append(
                            {
                                "seed": seed_base + s_idx * 100 + abs(hash(spec)) % 97,
                                "m": m,
                                "n": n,
                                "c_budget": c_budget,
                                "spectrum": spec,
                                "K": K,
                                "lam_init_mode": "exact",
                                **variant,
                            }
                        )
            static_groups.append(grp)

    edge_cases = [
        {"seed": 5001, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "low_rank", "low_rank": 100, "K": 5, "poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "bf16", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "edge_lowrank_bf16"},
        {"seed": 5002, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "low_rank", "low_rank": 100, "K": 5, "poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_xtx", "tag": "edge_lowrank_spec"},
        {"seed": 5003, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "rank1", "K": 5, "poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "bf16", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "edge_rank1_bf16"},
        {"seed": 5004, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "rank1", "K": 5, "poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_xtx", "tag": "edge_rank1_spec"},
        {"seed": 5005, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "zero", "K": 5, "poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "bf16", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "edge_zero"},
        {"seed": 5006, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "power_law_noisy", "scale_factor": 1e-6, "K": 5, "poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "edge_scale_1e-6"},
        {"seed": 5007, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "power_law_noisy", "scale_factor": 1e4, "K": 5, "poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "edge_scale_1e4"},
        {"seed": 5008, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "flat", "K": 5, "poly": "jordan", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_minus_c3", "lam_init_mode": "perturbed_1.5x", "tag": "overshoot_jordan_c_minus_c3"},
        {"seed": 5009, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "flat", "K": 5, "poly": "jordan", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_xtx", "lam_init_mode": "perturbed_1.5x", "tag": "overshoot_jordan_c_xtx"},
        {"seed": 5010, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "flat", "K": 5, "poly": "polar_express_official", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_minus_c3", "lam_init_mode": "perturbed_1.5x", "tag": "overshoot_pe_c_minus_c3"},
        {"seed": 5011, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "flat", "K": 5, "poly": "polar_express_official", "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_xtx", "lam_init_mode": "perturbed_1.5x", "tag": "overshoot_pe_c_xtx"},
        {"seed": 5012, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "power_law_noisy", "K": 4, "poly": "exact_quintic", "compute_dtype": "bf16", "state_dtype": "bf16", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "lam_init_mode": "exact", "tag": "bias_v0_K4_exact_lam"},
        {"seed": 5013, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "power_law_noisy", "K": 4, "poly": "minimax", "mu0_hint": 0.05, "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "exact_op", "denom_mode": "c_xtx", "lam_init_mode": "exact", "tag": "bias_spec_minimax_K4"},
    ]
    static_groups.append(edge_cases)

    shards = [{"mode": "static", "cases": g} for g in static_groups]
    total_cases = sum(len(g) for g in static_groups)
    print(f"Dispatching {total_cases} Pillar 1 static tests across {len(shards)} matrix-grouped TPU shards...")
    t0 = time.perf_counter()
    static_results = run_32chip_shards("analysis/pillar1_numerical.py", shards, job_tag="p1_static", chips_per_slot=1, skip_existing=True)
    all_static_rows = [r for res in static_results for r in res["rows"]]
    print(f"Completed {len(all_static_rows)} static tests in {time.perf_counter() - t0:.1f}s")

    # 2. Online 2,000-step EMA trajectories
    online_cases: list[dict[str, Any]] = []
    online_variants = [
        {"poly": "exact_quintic", "K": 5, "compute_dtype": "bf16", "state_dtype": "bf16", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "v0_bf16_frob_K5"},
        {"poly": "exact_quintic", "K": 4, "compute_dtype": "bf16", "state_dtype": "bf16", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "v0_bf16_frob_K4"},
        {"poly": "exact_quintic", "K": 5, "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "frobenius", "denom_mode": "c_minus_c3", "tag": "v0_mixed_frob_K5"},
        {"poly": "exact_quintic", "K": 5, "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "power1", "denom_mode": "c_xtx", "power_steps": 1, "safety_scale": 1.02, "tag": "power1_quintic_mixed_K5"},
        {"poly": "minimax", "mu0_hint": 0.05, "K": 4, "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "power1", "denom_mode": "c_xtx", "power_steps": 1, "safety_scale": 1.02, "tag": "power1_minimax_mixed_K4"},
        {"poly": "minimax", "mu0_hint": 0.03, "K": 5, "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "power1", "denom_mode": "c_xtx", "power_steps": 1, "safety_scale": 1.02, "tag": "power1_minimax_mixed_K5"},
        {"poly": "polar_express_official", "K": 5, "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "power1", "denom_mode": "c_minus_c3", "power_steps": 1, "safety_scale": 1.02, "tag": "power1_pe_c_minus_c3_K5"},
        {"poly": "polar_express_official", "K": 5, "compute_dtype": "bf16", "state_dtype": "fp32", "norm_mode": "power1", "denom_mode": "c_xtx", "power_steps": 1, "safety_scale": 1.02, "tag": "power1_pe_c_xtx_K5"},
    ]
    for m, n in [(512, 512), (1024, 1024), (2048, 512)]:
        for c_budget in [0.15, 0.35]:
            for v in online_variants:
                online_cases.append(
                    {
                        "seed": 7000 + m + int(c_budget * 100),
                        "m": m,
                        "n": n,
                        "c_budget": c_budget,
                        "steps": 2000,
                        "ema_alpha": 0.05,
                        "eval_every": 200,
                        "oscillate_scale": True,
                        **v,
                    }
                )

    online_shards = [{"mode": "online", "cases": [c]} for c in online_cases]
    print(f"Dispatching {len(online_cases)} Pillar 1 2000-step online trajectories across 32 TPU slots...")
    t0 = time.perf_counter()
    online_results = run_32chip_shards("analysis/pillar1_numerical.py", online_shards, job_tag="p1_online", chips_per_slot=1)
    all_online_rows = [r for res in online_results for r in res["rows"]]
    print(f"Completed {len(all_online_rows)} online trajectories in {time.perf_counter() - t0:.1f}s")

    out_path = RESULTS_DIR / "pillar1_summary.json"
    with open(out_path, "w") as f:
        json.dump({"static": all_static_rows, "online": all_online_rows}, f, indent=2)
    print(f"Saved Pillar 1 results to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()

    if args.run_all:
        run_all_pillar1()
        return

    with open(args.config, "r") as f:
        cfg = json.load(f)
    if cfg["mode"] == "static":
        res = run_static_shard(cfg)
    elif cfg["mode"] == "online":
        res = run_online_shard(cfg)
    else:
        raise ValueError(cfg["mode"])

    with open(args.output, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
