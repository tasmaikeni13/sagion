"""JIT-friendly multi-optimizer step primitives for synthetic and TPU training dynamics benchmarks."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp

from analysis.optimizers import fans_v0_jax, fixed_ridge_polar_jax, fmuon_jax, muon_ns_jax
from analysis.polynomials import (
    EXACT_QUINTIC,
    JORDAN_MUON_5,
    POLAR_EXPRESS_5_OFFICIAL,
    compute_minimax_schedule,
)


def exact_sagion_svd_jax(G: jax.Array, kappa: float, newton_steps: int = 12) -> jax.Array:
    """Exact SVD Sagitta-LMO inside JAX via symmetric eigh(G^T G) + 12 safeguarded log-Newton steps."""
    m, n = G.shape
    transposed = m < n
    G_w = (G.T if transposed else G).astype(jnp.float32)
    frob = jnp.linalg.norm(G_w) + 1e-12
    Gn = G_w / frob
    Gram = jnp.matmul(Gn.T, Gn, precision=jax.lax.Precision.HIGHEST)
    evals, V = jnp.linalg.eigh(Gram)
    sigma2 = jnp.maximum(evals, 0.0)
    sigma = jnp.sqrt(sigma2)
    s_max = jnp.max(sigma)
    k0 = jnp.sum((sigma > 1e-5 * jnp.maximum(s_max, 1.0)).astype(jnp.float32))

    lo = jnp.log(jnp.maximum(s_max * 1e-6, 1e-12))
    hi = jnp.log(jnp.sqrt(jnp.sum(sigma2) / jnp.maximum(kappa, 1e-6)) * 2.0 + s_max * 2.0 + 1e-12)
    th = 0.5 * (lo + hi)

    def body(_, state):
        th_c, lo_c, hi_c = state
        lam = jnp.exp(th_c)
        c = lam / jnp.sqrt(lam * lam + sigma2 + 1e-24)
        g = jnp.sum(1.0 - c) - kappa
        gp = -jnp.sum(c * (1.0 - c * c))
        lo_n = jnp.where(g > 0.0, jnp.maximum(lo_c, th_c), lo_c)
        hi_n = jnp.where(g <= 0.0, jnp.minimum(hi_c, th_c), hi_c)
        cand = th_c - g / jnp.where(jnp.abs(gp) > 1e-18, gp, -1e-18)
        th_n = jnp.where((cand > lo_n) & (cand < hi_n), cand, 0.5 * (lo_n + hi_n))
        return (th_n, lo_n, hi_n)

    th_f, _, _ = jax.lax.fori_loop(0, newton_steps, body, (th, lo, hi))
    lam_star = jnp.exp(th_f)
    inv_sag = jax.lax.rsqrt(lam_star * lam_star + sigma2 + 1e-24)
    inv_muon = jnp.where(sigma > 1e-5 * jnp.maximum(s_max, 1.0), jax.lax.rsqrt(sigma2 + 1e-24), 0.0)
    inv_scale = jnp.where(k0 <= kappa, inv_muon, inv_sag)
    GV = jnp.matmul(Gn, V, precision=jax.lax.Precision.HIGHEST)
    X_out = jnp.matmul(GV * inv_scale[None, :], V.T, precision=jax.lax.Precision.HIGHEST)
    X_out = jnp.where(s_max > 1e-12, X_out, jnp.zeros_like(X_out))
    return -(X_out.T if transposed else X_out)


def exact_muon_svd_jax(G: jax.Array) -> jax.Array:
    m, n = G.shape
    transposed = m < n
    G_w = (G.T if transposed else G).astype(jnp.float32)
    frob = jnp.linalg.norm(G_w) + 1e-12
    Gn = G_w / frob
    Gram = jnp.matmul(Gn.T, Gn, precision=jax.lax.Precision.HIGHEST)
    evals, V = jnp.linalg.eigh(Gram)
    sigma2 = jnp.maximum(evals, 0.0)
    sigma = jnp.sqrt(sigma2)
    s_max = jnp.max(sigma)
    inv_muon = jnp.where(sigma > 1e-5 * jnp.maximum(s_max, 1.0), jax.lax.rsqrt(sigma2 + 1e-24), 0.0)
    GV = jnp.matmul(Gn, V, precision=jax.lax.Precision.HIGHEST)
    X_out = jnp.matmul(GV * inv_muon[None, :], V.T, precision=jax.lax.Precision.HIGHEST)
    X_out = jnp.where(s_max > 1e-12, X_out, jnp.zeros_like(X_out))
    return -(X_out.T if transposed else X_out)


def make_matrix_lmo_fn(opt_name: str, opt_cfg: dict[str, Any]):
    """
    Returns (init_param_state(W), apply_lmo(M, pstate)) for a 2D matrix parameter W.
    Momentum M is managed uniformly outside: M_t = (1 - alpha)*M_{t-1} + alpha*G_t.
    """
    if opt_name == "muon_ns5":
        sched = (JORDAN_MUON_5,) * 5

        def init_ps(W):
            return {"lam": jnp.asarray(1.0, dtype=jnp.float32), "pv": jnp.zeros((min(W.shape),), dtype=jnp.float32)}

        def lmo_fn(M, ps):
            return muon_ns_jax(M, schedule=sched, frob_safety=1.0), ps

        return init_ps, lmo_fn

    if opt_name == "muon_pe5":
        sched = POLAR_EXPRESS_5_OFFICIAL

        def init_ps(W):
            return {"lam": jnp.asarray(1.0, dtype=jnp.float32), "pv": jnp.zeros((min(W.shape),), dtype=jnp.float32)}

        def lmo_fn(M, ps):
            return muon_ns_jax(M, schedule=sched, frob_safety=1.01), ps

        return init_ps, lmo_fn

    if opt_name == "muon_svd":
        def init_ps(W):
            return {"lam": jnp.asarray(1.0, dtype=jnp.float32), "pv": jnp.zeros((min(W.shape),), dtype=jnp.float32)}

        def lmo_fn(M, ps):
            return exact_muon_svd_jax(M), ps

        return init_ps, lmo_fn

    if opt_name == "sagion_svd":
        c_budget = float(opt_cfg["c_budget"])

        def init_ps(W):
            return {"lam": jnp.asarray(1.0, dtype=jnp.float32), "pv": jnp.zeros((min(W.shape),), dtype=jnp.float32)}

        def lmo_fn(M, ps):
            r = min(M.shape)
            return exact_sagion_svd_jax(M, kappa=c_budget * r), ps

        return init_ps, lmo_fn

    if opt_name in ("sagion_fans_v0", "sagion_fans_mixed", "sagion_fans_power1_minimax", "sagion_fans_power1_quintic"):
        c_budget = float(opt_cfg["c_budget"])
        K = int(opt_cfg.get("K", 5))
        if opt_name == "sagion_fans_v0":
            comp_dt, state_dt, norm_mode, denom_mode = jnp.bfloat16, jnp.bfloat16, "frobenius", "c_minus_c3"
            sched = (EXACT_QUINTIC,) * K
        elif opt_name == "sagion_fans_mixed":
            comp_dt, state_dt, norm_mode, denom_mode = jnp.bfloat16, jnp.float32, "frobenius", "c_xtx"
            sched = (EXACT_QUINTIC,) * K
        elif opt_name == "sagion_fans_power1_quintic":
            comp_dt, state_dt, norm_mode, denom_mode = jnp.bfloat16, jnp.float32, "power1", "c_xtx"
            sched = (EXACT_QUINTIC,) * K
        else:
            comp_dt, state_dt, norm_mode, denom_mode = jnp.bfloat16, jnp.float32, "power1", "c_xtx"
            mu0_hint = float(opt_cfg.get("mu0_hint", 0.04))
            sched = tuple(compute_minimax_schedule(mu0_hint, K, 1.0, safety_factor=1.0 / 1.01, damping_end=False))

        def init_ps(W):
            r = min(W.shape)
            kappa = c_budget * r
            beta = math.sqrt(kappa * (2.0 - kappa / r))
            return {
                "lam": jnp.asarray(1.0 / beta, dtype=jnp.float32),  # stores tilde_lam
                "pv": jnp.ones((r,), dtype=jnp.float32) / math.sqrt(r),
            }

        def lmo_fn(M, ps):
            r = min(M.shape)
            kappa = c_budget * r
            m_frob = jnp.linalg.norm(M.astype(jnp.float32))
            lam_t = ps["lam"] * jnp.maximum(m_frob, 1e-12)
            lmo, lam_next, info = fans_v0_jax(
                M,
                lam_t,
                kappa=kappa,
                schedule=sched,
                compute_dtype=comp_dt,
                state_dtype=state_dt,
                accum_dtype=jnp.float32,
                denom_mode=denom_mode,
                norm_mode=norm_mode,
                power_v=ps["pv"],
                power_steps=int(opt_cfg.get("power_steps", 1)),
                safety_scale=float(opt_cfg.get("safety_scale", 1.02)),
            )
            new_tilde = jnp.where(m_frob > 1e-12, lam_next / jnp.maximum(m_frob, 1e-12), ps["lam"])
            return lmo, {"lam": new_tilde, "pv": info["power_v"]}

        return init_ps, lmo_fn

    if opt_name == "fixed_ridge":
        tilde_lam = float(opt_cfg["tilde_lam"])
        norm_mode = opt_cfg.get("norm_mode", "frobenius")

        def init_ps(W):
            return {"lam": jnp.asarray(tilde_lam, dtype=jnp.float32), "pv": jnp.zeros((min(W.shape),), dtype=jnp.float32)}

        def lmo_fn(M, ps):
            return fixed_ridge_polar_jax(M, tilde_lam=tilde_lam, schedule=POLAR_EXPRESS_5_OFFICIAL, norm_mode=norm_mode), ps

        return init_ps, lmo_fn

    if opt_name == "fmuon":
        omega = float(opt_cfg["omega"])
        rho = float(opt_cfg.get("rho", 1.0))

        def init_ps(W):
            return {"lam": jnp.asarray(1.0, dtype=jnp.float32), "pv": jnp.zeros((min(W.shape),), dtype=jnp.float32)}

        def lmo_fn(M, ps):
            return fmuon_jax(M, omega=omega, rho=rho, schedule=POLAR_EXPRESS_5_OFFICIAL), ps

        return init_ps, lmo_fn

    if opt_name == "norm_sgd":
        def init_ps(W):
            return {"lam": jnp.asarray(1.0, dtype=jnp.float32), "pv": jnp.zeros((min(W.shape),), dtype=jnp.float32)}

        def lmo_fn(M, ps):
            mf = jnp.linalg.norm(M.astype(jnp.float32))
            return jnp.where(mf > 1e-12, -M.astype(jnp.float32) / mf, jnp.zeros_like(M, dtype=jnp.float32)), ps

        return init_ps, lmo_fn

    raise ValueError(f"Unknown matrix optimizer: {opt_name}")


exact_sagitta_lmo_svd_jax = exact_sagion_svd_jax
