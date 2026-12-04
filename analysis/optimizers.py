"""Reference NumPy (fp64) and JAX (TPU bf16 / mixed / fp32) matrix LMO solvers and optimizers."""

from __future__ import annotations

import math
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from analysis.polynomials import (
    EXACT_QUINTIC,
    JORDAN_MUON_5,
    POLAR_EXPRESS_5_OFFICIAL,
)


def exact_sagion_svd_np(
    G: np.ndarray,
    kappa: float,
    tol: float = 1e-13,
) -> dict[str, Any]:
    """
    Exact fp64 SVD reference solver for the monotone Sagitta-LMO on B_kappa.
    Returns:
        lmo: -X_star (steepest descent unit ball minimizer)
        X_star: +X_star
        lambda_star: exact dual multiplier >= 0
        dual_norm: ||G||_kappa^*
        sigma: singular values of G
        s_star: mapped singular values of X_star
        rank_eff: effective nonzero singular value count
    """
    G64 = np.asarray(G, dtype=np.float64)
    m, n = G64.shape
    r = min(m, n)
    if kappa <= 0.0 or kappa > r + 1e-12:
        raise ValueError(f"kappa={kappa} must be in (0, {r}]")
    kappa = min(float(kappa), float(r))

    U, sigma, Vt = np.linalg.svd(G64, full_matrices=False)
    if sigma.size == 0 or sigma[0] <= 1e-30:
        return {
            "lmo": np.zeros_like(G64),
            "X_star": np.zeros_like(G64),
            "lambda_star": 0.0,
            "dual_norm": 0.0,
            "sigma": sigma,
            "s_star": np.zeros_like(sigma),
            "rank_eff": 0,
        }

    nonzero = sigma > 1e-15 * max(1.0, float(sigma[0]))
    k0 = int(np.sum(nonzero))

    if k0 <= kappa + 1e-12:
        s_star = nonzero.astype(np.float64)
        X_star = (U * s_star[None, :]) @ Vt
        return {
            "lmo": -X_star,
            "X_star": X_star,
            "lambda_star": 0.0,
            "dual_norm": float(np.sum(sigma)),
            "sigma": sigma,
            "s_star": s_star,
            "rank_eff": k0,
        }

    # Safeguarded log-Newton root-finder for Phi_G(e^theta) - kappa = 0
    # Upper bound: Phi_G(lam) <= sum sigma_i^2 / (2 lam^2) => lam <= sqrt(sum sigma_i^2 / (2 kappa))
    s_nz = sigma[nonzero]
    lo_theta = math.log(float(np.min(s_nz)) * 1e-8)
    hi_theta = math.log(math.sqrt(float(np.sum(s_nz**2)) / max(kappa, 1e-12)) * 2.0 + float(sigma[0]) * 2.0)

    def g_and_gp(theta: float) -> tuple[float, float]:
        lam = math.exp(theta)
        c = lam / np.sqrt(lam * lam + s_nz * s_nz)
        val = float(np.sum(1.0 - c) - kappa)
        gp = float(-np.sum(c * (1.0 - c * c)))
        return val, gp

    # Expand brackets if needed
    while g_and_gp(lo_theta)[0] < 0.0:
        lo_theta -= 5.0
    while g_and_gp(hi_theta)[0] > 0.0:
        hi_theta += 5.0

    theta = 0.5 * (lo_theta + hi_theta)
    for _ in range(100):
        val, gp = g_and_gp(theta)
        if abs(val) <= tol * max(1.0, kappa):
            break
        if val > 0.0:
            lo_theta = max(lo_theta, theta)
        else:
            hi_theta = min(hi_theta, theta)
        if abs(gp) > 1e-30:
            cand = theta - val / gp
            if lo_theta < cand < hi_theta:
                theta = cand
            else:
                theta = 0.5 * (lo_theta + hi_theta)
        else:
            theta = 0.5 * (lo_theta + hi_theta)

    lam_star = math.exp(theta)
    s_star = sigma / np.sqrt(lam_star * lam_star + sigma * sigma)
    X_star = (U * s_star[None, :]) @ Vt
    dual_norm = float(lam_star * kappa + np.sum(np.sqrt(lam_star * lam_star + sigma * sigma) - lam_star))
    return {
        "lmo": -X_star,
        "X_star": X_star,
        "lambda_star": lam_star,
        "dual_norm": dual_norm,
        "sigma": sigma,
        "s_star": s_star,
        "rank_eff": k0,
    }


def exact_muon_svd_np(G: np.ndarray, tol: float = 1e-14) -> np.ndarray:
    G64 = np.asarray(G, dtype=np.float64)
    U, sigma, Vt = np.linalg.svd(G64, full_matrices=False)
    if sigma.size == 0 or sigma[0] <= 1e-30:
        return np.zeros_like(G64)
    mask = (sigma > tol * max(1.0, float(sigma[0]))).astype(np.float64)
    return -((U * mask[None, :]) @ Vt)


def _ns_matmul(A: jax.Array, B: jax.Array, compute_dtype: jnp.dtype, accum_dtype: jnp.dtype) -> jax.Array:
    prec = jax.lax.Precision.HIGHEST if compute_dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    return jnp.matmul(
        A.astype(compute_dtype),
        B.astype(compute_dtype),
        precision=prec,
        preferred_element_type=accum_dtype,
    )


def muon_ns_jax(
    G: jax.Array,
    schedule: Sequence[tuple[float, float, float]] = (JORDAN_MUON_5,) * 5,
    eps: float = 1e-7,
    frob_safety: float = 1.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    accum_dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Matrix-free Newton-Schulz / Polar Express Muon LMO (-msign(G))."""
    m, n = G.shape
    transposed = m < n
    X = G.T if transposed else G
    frob = jnp.linalg.norm(X.astype(jnp.float32))
    denom = jnp.maximum(frob * frob_safety, eps)
    X = (X.astype(jnp.float32) / denom).astype(compute_dtype)

    for a, b, c in schedule:
        M = _ns_matmul(X.T, X, compute_dtype, accum_dtype)
        M2 = _ns_matmul(M, M, compute_dtype, accum_dtype)
        r = M.shape[0]
        I = jnp.eye(r, dtype=accum_dtype)
        P = (a * I + b * M.astype(accum_dtype) + c * M2.astype(accum_dtype)).astype(compute_dtype)
        X = _ns_matmul(X, P, compute_dtype, accum_dtype).astype(compute_dtype)

    X_out = X.astype(jnp.float32)
    # Zero out if input norm was zero
    X_out = jnp.where(frob > eps, X_out, jnp.zeros_like(X_out))
    return -(X_out.T if transposed else X_out)


def fans_v0_jax(
    G: jax.Array,
    lam: jax.Array,
    kappa: float,
    schedule: Sequence[tuple[float, float, float]] = (EXACT_QUINTIC,) * 5,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    state_dtype: jnp.dtype = jnp.bfloat16,
    accum_dtype: jnp.dtype = jnp.float32,
    denom_mode: str = "c_minus_c3",
    norm_mode: str = "frobenius",
    power_v: jax.Array | None = None,
    power_steps: int = 1,
    eps_num: float = 1e-6,
    newton_clip: float = 0.5,
    lam_floor_rel: float = 1e-8,
    safety_scale: float = 1.0,
    exact_smax: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """
    Factored Augmented Newton-Schulz (FANS) reference/diagnostic implementation supporting:
      - Baseline Algorithm 1 configuration (compute_dtype=bf16, state_dtype=bf16,
        norm_mode='frobenius', denom_mode='c_minus_c3')
      - Diagnostic variants (power-iteration / exact spectral normalization and non-negative tr(C X^T X) denominator)
    """
    m, n = G.shape
    transposed = m < n
    G_work = (G.T if transposed else G).astype(jnp.float32)
    m_w, r = G_work.shape

    g_frob = jnp.linalg.norm(G_work)
    lam_f32 = jnp.maximum(jnp.asarray(lam, dtype=jnp.float32), g_frob * lam_floor_rel)

    if norm_mode == "frobenius":
        alpha = jnp.sqrt(lam_f32 * lam_f32 + g_frob * g_frob + 1e-24)
        new_power_v = power_v if power_v is not None else jnp.zeros((r,), dtype=jnp.float32)
    elif norm_mode == "power1":
        # Persistent power iteration for spectral norm ||G||_op
        if power_v is None:
            v = jnp.ones((r,), dtype=jnp.float32) / math.sqrt(r)
        else:
            v = power_v.astype(jnp.float32)
        for _ in range(power_steps):
            u = jnp.matmul(G_work.astype(compute_dtype), v.astype(compute_dtype), preferred_element_type=jnp.float32)
            u_norm = jnp.linalg.norm(u) + 1e-12
            u = u / u_norm
            v_new = jnp.matmul(G_work.T.astype(compute_dtype), u.astype(compute_dtype), preferred_element_type=jnp.float32)
            v_norm = jnp.linalg.norm(v_new) + 1e-12
            v = v_new / v_norm
        # Rayleigh / norm estimate of sigma_1
        Gv = jnp.matmul(G_work.astype(compute_dtype), v.astype(compute_dtype), preferred_element_type=jnp.float32)
        sigma_est = jnp.linalg.norm(Gv)
        # Add small safety factor so sigma_est >= sigma_1
        alpha = jnp.sqrt(lam_f32 * lam_f32 + (safety_scale * sigma_est) ** 2 + 1e-24)
        new_power_v = v
    elif norm_mode == "exact_op":
        # Oracle spectral norm (for ablations isolating spectral normalization from power-iter noise)
        s_max = (
            jnp.asarray(exact_smax, dtype=jnp.float32)
            if exact_smax is not None
            else jnp.linalg.svd(G_work, full_matrices=False, compute_uv=False)[0]
        )
        alpha = jnp.sqrt(lam_f32 * lam_f32 + (safety_scale * s_max) ** 2 + 1e-24)
        new_power_v = power_v if power_v is not None else jnp.zeros((r,), dtype=jnp.float32)
    else:
        raise ValueError(f"Unknown norm_mode={norm_mode}")

    mu0 = lam_f32 / alpha
    X = (G_work / alpha).astype(compute_dtype)
    I_state = jnp.eye(r, dtype=state_dtype)

    # Step k = 0 (diagonal C_0 = mu0 * I_r)
    a0, b0, c0 = schedule[0]
    XtX = _ns_matmul(X.T, X, compute_dtype, accum_dtype).astype(state_dtype)
    M = (XtX + ((mu0 * mu0).astype(state_dtype)) * I_state).astype(state_dtype)
    M2 = _ns_matmul(M, M, state_dtype, accum_dtype).astype(state_dtype)
    P = (a0 * I_state + b0 * M + c0 * M2).astype(state_dtype)
    X = _ns_matmul(X, P.astype(compute_dtype), compute_dtype, accum_dtype).astype(compute_dtype)
    C = (mu0.astype(state_dtype) * P).astype(state_dtype)

    # Steps k = 1 .. K-1
    for a_k, b_k, c_k in schedule[1:]:
        XtX = _ns_matmul(X.T, X, compute_dtype, accum_dtype).astype(state_dtype)
        C2 = _ns_matmul(C, C, state_dtype, accum_dtype).astype(state_dtype)
        M = (XtX + C2).astype(state_dtype)
        M2 = _ns_matmul(M, M, state_dtype, accum_dtype).astype(state_dtype)
        P = (a_k * I_state + b_k * M + c_k * M2).astype(state_dtype)
        X = _ns_matmul(X, P.astype(compute_dtype), compute_dtype, accum_dtype).astype(compute_dtype)
        C = _ns_matmul(C, P, state_dtype, accum_dtype).astype(state_dtype)

    C_f32 = C.astype(jnp.float32)
    X_f32 = X.astype(jnp.float32)
    tr_C = jnp.trace(C_f32)
    resid = (float(r) - tr_C) - jnp.asarray(kappa, dtype=jnp.float32)

    if denom_mode == "c_minus_c3":
        C2_f32 = jnp.matmul(C_f32, C_f32)
        denom = tr_C - jnp.sum(C_f32 * C2_f32)
    elif denom_mode == "c_xtx":
        # Unconditionally non-negative form: tr(C_K X_K^T X_K)
        XtX_f32 = jnp.matmul(X_f32.T, X_f32)
        denom = jnp.sum(C_f32 * XtX_f32)
    else:
        raise ValueError(f"Unknown denom_mode={denom_mode}")

    # Log-Newton step
    raw_step = resid / (denom + eps_num)
    clipped_step = jnp.clip(raw_step, -newton_clip, newton_clip)
    lam_next = lam_f32 * jnp.exp(clipped_step)

    # Zero guard
    is_nonzero = g_frob > 1e-12
    X_out = jnp.where(is_nonzero, X_f32, jnp.zeros_like(X_f32))
    lam_next = jnp.where(is_nonzero, lam_next, lam_f32)

    lmo = -(X_out.T if transposed else X_out)
    # Diagnostics
    polar_residual = jnp.trace(jnp.matmul(X_f32.T, X_f32) + jnp.matmul(C_f32, C_f32)) / float(r)
    info = {
        "alpha": alpha,
        "mu0": mu0,
        "tr_C": tr_C,
        "resid": resid,
        "denom": denom,
        "raw_step": raw_step,
        "clipped_step": clipped_step,
        "polar_trace_frac": polar_residual,
        "power_v": new_power_v,
    }
    return lmo, lam_next, info


def fixed_ridge_polar_jax(
    G: jax.Array,
    tilde_lam: float,
    schedule: Sequence[tuple[float, float, float]] = POLAR_EXPRESS_5_OFFICIAL,
    norm_mode: str = "frobenius",
    compute_dtype: jnp.dtype = jnp.bfloat16,
    state_dtype: jnp.dtype = jnp.float32,
    accum_dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """
    Fixed-tilde_lambda Ridge Polar ablation: computes X-block of polar([G; lam * I_r])
    where lam = tilde_lam * ||G||_F (or tilde_lam * sigma_1) without adaptive kappa tracking.
    """
    m, n = G.shape
    transposed = m < n
    G_work = (G.T if transposed else G).astype(jnp.float32)
    r = G_work.shape[1]
    g_frob = jnp.linalg.norm(G_work)
    if norm_mode == "frobenius":
        lam = tilde_lam * g_frob
        alpha = jnp.sqrt(lam * lam + g_frob * g_frob + 1e-24)
    elif norm_mode == "exact_op":
        s_max = jnp.linalg.svd(G_work, full_matrices=False, compute_uv=False)[0]
        lam = tilde_lam * s_max
        alpha = jnp.sqrt(lam * lam + s_max * s_max + 1e-24)
    else:
        raise ValueError(norm_mode)

    mu0 = lam / alpha
    X = (G_work / alpha).astype(compute_dtype)
    I_state = jnp.eye(r, dtype=state_dtype)

    a0, b0, c0 = schedule[0]
    XtX = _ns_matmul(X.T, X, compute_dtype, accum_dtype).astype(state_dtype)
    M = (XtX + (mu0 * mu0).astype(state_dtype) * I_state).astype(state_dtype)
    M2 = _ns_matmul(M, M, state_dtype, accum_dtype).astype(state_dtype)
    P = (a0 * I_state + b0 * M + c0 * M2).astype(state_dtype)
    X = _ns_matmul(X, P.astype(compute_dtype), compute_dtype, accum_dtype).astype(compute_dtype)
    C = (mu0.astype(state_dtype) * P).astype(state_dtype)

    for a_k, b_k, c_k in schedule[1:]:
        XtX = _ns_matmul(X.T, X, compute_dtype, accum_dtype).astype(state_dtype)
        C2 = _ns_matmul(C, C, state_dtype, accum_dtype).astype(state_dtype)
        M = (XtX + C2).astype(state_dtype)
        M2 = _ns_matmul(M, M, state_dtype, accum_dtype).astype(state_dtype)
        P = (a_k * I_state + b_k * M + c_k * M2).astype(state_dtype)
        X = _ns_matmul(X, P.astype(compute_dtype), compute_dtype, accum_dtype).astype(compute_dtype)
        C = _ns_matmul(C, P, state_dtype, accum_dtype).astype(state_dtype)

    X_f32 = jnp.where(g_frob > 1e-12, X.astype(jnp.float32), jnp.zeros_like(X, dtype=jnp.float32))
    return -(X_f32.T if transposed else X_f32)


def fmuon_jax(
    G: jax.Array,
    omega: float,
    rho: float = 1.0,
    schedule: Sequence[tuple[float, float, float]] = POLAR_EXPRESS_5_OFFICIAL,
    frob_safety: float = 1.01,
) -> jax.Array:
    """F-Muon Minkowski-sum LMO: -(1 - omega) msign(G) - omega * rho * G / ||G||_F."""
    m_lmo = muon_ns_jax(G, schedule=schedule, frob_safety=frob_safety)
    g_f32 = G.astype(jnp.float32)
    frob = jnp.linalg.norm(g_f32)
    g_norm = jnp.where(frob > 1e-12, -g_f32 / frob, jnp.zeros_like(g_f32))
    return (1.0 - omega) * m_lmo + omega * rho * g_norm


exact_sagitta_lmo_svd_np = exact_sagion_svd_np
