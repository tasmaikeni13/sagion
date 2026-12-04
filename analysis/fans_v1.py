"""FANS (Factored Augmented Newton-Schulz) Oracle: Schatten-8 Certified Normalization, Adaptive Minimax Polynomials, and Fast TPU MXU."""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp

from analysis.polynomials import compute_minimax_schedule


# Two-tier minimax schedules per K:
# - Tight schedule for typical noisy/realistic spectra (mu0 >= thresh)
# - Wide schedule for extreme noiseless power-law spectra (mu0 < thresh)
FANS_V1_SCHEDULES_TIGHT: dict[int, tuple[tuple[float, float, float], ...]] = {
    3: tuple(compute_minimax_schedule(0.05, 3, 1.0, safety_factor=1.0 / 1.005, damping_end=False)),
    4: tuple(compute_minimax_schedule(0.025, 4, 1.0, safety_factor=1.0 / 1.005, damping_end=False)),
    5: tuple(compute_minimax_schedule(0.012, 5, 1.0, safety_factor=1.0 / 1.005, damping_end=False)),
}

FANS_V1_SCHEDULES_WIDE: dict[int, tuple[tuple[float, float, float], ...]] = {
    3: tuple(compute_minimax_schedule(0.015, 3, 1.0, safety_factor=1.0 / 1.005, damping_end=False)),
    4: tuple(compute_minimax_schedule(0.006, 4, 1.0, safety_factor=1.0 / 1.005, damping_end=False)),
    5: tuple(compute_minimax_schedule(0.002, 5, 1.0, safety_factor=1.0 / 1.005, damping_end=False)),
}

FANS_V1_MU0_THRESH: dict[int, float] = {3: 0.035, 4: 0.018, 5: 0.009}

# Public schedule aliases
FANS_SCHEDULES_TIGHT = FANS_V1_SCHEDULES_TIGHT
FANS_SCHEDULES_WIDE = FANS_V1_SCHEDULES_WIDE
FANS_MU0_THRESH = FANS_V1_MU0_THRESH
FANS_SCHEDULES = FANS_V1_SCHEDULES_TIGHT
FANS_V1_SCHEDULES = FANS_V1_SCHEDULES_TIGHT


def _fast_mxu_mm(A: jax.Array, B: jax.Array, use_highest_fp32: bool = False) -> jax.Array:
    if use_highest_fp32:
        return jnp.matmul(A.astype(jnp.float32), B.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
    return jnp.matmul(A.astype(jnp.bfloat16), B.astype(jnp.bfloat16), preferred_element_type=jnp.float32)


def fans_v1_jax(
    G: jax.Array,
    lam: jax.Array,
    kappa: float | jax.Array,
    schedule: Sequence[tuple[float, float, float]] | None = None,
    K: int = 4,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    state_dtype: jnp.dtype = jnp.float32,
    accum_dtype: jnp.dtype = jnp.float32,
    safety_s8: float = 1.015,
    eps_num: float = 1e-6,
    newton_clip: float = 0.5,
    lam_floor_rel: float = 1e-8,
    bias_correct_polar: bool = True,
    use_adaptive_poly: bool = True,
    use_highest_fp32: bool = False,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """
    FANS Oracle (Fast Native TPU MXU Edition):
      1. Scale-invariant Frobenius pre-normalization: G_n = G / ||G||_F, lam_n = lam / ||G||_F.
      2. Zero-extra-matmul Schatten-8 spectral upper bound from S_0 = G_n^T G_n, S_2 = S_0^2:
           ||G_n||_op^2 <= min(1, sqrt(||S_2||_F)) = ||G_n||_{S_8}^2.
         Setting alpha_n = sqrt(lam_n^2 + (safety_s8 * sigma_8)^2) strictly guarantees
         sigma_max(tilde_G) / alpha <= 1 with zero persistent state and zero NaNs.
      3. Algebraic Step k=0 shift: M_0 = alpha_n^-2 S_0 + mu_0^2 I_r,
         M_0^2 = alpha_n^-4 S_2 + 2 mu_0^2 alpha_n^-2 S_0 + mu_0^4 I_r (0 extra matmuls).
      4. Fast native TPU MXU matmuls (bf16 inputs -> fp32 accumulation) paired with fp32
         elementwise r x r state, 2-tier mu0-adaptive minimax polynomials, and unconditionally
         non-negative log-Newton denominator tr(C_K X_K^T X_K).
    """
    m, n = G.shape
    transposed = m < n
    G_work = (G.T if transposed else G).astype(jnp.float32)
    _, r = G_work.shape

    g_frob = jnp.linalg.norm(G_work)
    safe_frob = jnp.maximum(g_frob, 1e-24)
    G_n = G_work / safe_frob
    lam_n = jnp.maximum(jnp.asarray(lam, dtype=jnp.float32) / safe_frob, lam_floor_rel)

    S0 = _fast_mxu_mm(G_n.T, G_n, use_highest_fp32)
    S2 = _fast_mxu_mm(S0, S0, use_highest_fp32)

    s2_frob = jnp.linalg.norm(S2)
    sigma_8_sq = jnp.minimum(1.0, jnp.sqrt(jnp.maximum(s2_frob, 1e-30)))
    alpha_n = jnp.sqrt(lam_n * lam_n + (safety_s8 * safety_s8) * sigma_8_sq + 1e-24)

    mu0 = lam_n / alpha_n
    inv_a2 = 1.0 / (alpha_n * alpha_n)
    inv_a4 = inv_a2 * inv_a2
    mu0_2 = mu0 * mu0
    mu0_4 = mu0_2 * mu0_2

    if schedule is not None:
        sched_arr = jnp.asarray(schedule, dtype=jnp.float32)
    elif use_adaptive_poly:
        tight = jnp.asarray(FANS_V1_SCHEDULES_TIGHT[K], dtype=jnp.float32)
        wide = jnp.asarray(FANS_V1_SCHEDULES_WIDE[K], dtype=jnp.float32)
        sched_arr = jnp.where(mu0 < FANS_V1_MU0_THRESH[K], wide, tight)
    else:
        sched_arr = jnp.asarray(FANS_V1_SCHEDULES_TIGHT[K], dtype=jnp.float32)

    X = (G_n / alpha_n).astype(compute_dtype)
    I_r = jnp.eye(r, dtype=jnp.float32)

    # Step k = 0
    a0, b0, c0 = sched_arr[0, 0], sched_arr[0, 1], sched_arr[0, 2]
    M0 = inv_a2 * S0 + mu0_2 * I_r
    M0_sq = inv_a4 * S2 + (2.0 * mu0_2 * inv_a2) * S0 + mu0_4 * I_r
    P = a0 * I_r + b0 * M0 + c0 * M0_sq
    X = _fast_mxu_mm(X, P, use_highest_fp32).astype(compute_dtype)
    C = mu0 * P

    # Steps k = 1 .. K-1
    num_steps = sched_arr.shape[0]
    for k in range(1, num_steps):
        ak, bk, ck = sched_arr[k, 0], sched_arr[k, 1], sched_arr[k, 2]
        XtX = _fast_mxu_mm(X.T, X, use_highest_fp32)
        C2 = _fast_mxu_mm(C, C, use_highest_fp32)
        M = XtX + C2
        M2 = _fast_mxu_mm(M, M, use_highest_fp32)
        P = ak * I_r + bk * M + ck * M2
        X = _fast_mxu_mm(X, P, use_highest_fp32).astype(compute_dtype)
        C = _fast_mxu_mm(C, P, use_highest_fp32)

    X_f32 = X.astype(jnp.float32)
    XtX_f32 = _fast_mxu_mm(X_f32.T, X_f32, use_highest_fp32)
    C2_f32 = _fast_mxu_mm(C, C, use_highest_fp32)
    polar_frac = jnp.trace(XtX_f32 + C2_f32) / float(r)

    tr_C = jnp.trace(C)
    if bias_correct_polar:
        scale_fix = jnp.sqrt(jnp.clip(polar_frac, 0.25, 1.05))
        tr_C_eff = jnp.minimum(float(r), tr_C / scale_fix)
    else:
        tr_C_eff = tr_C

    kap_f = jnp.asarray(kappa, dtype=jnp.float32)
    resid = (float(r) - tr_C_eff) - kap_f
    denom = jnp.maximum(jnp.sum(C * XtX_f32), 0.0)
    raw_step = resid / (denom + eps_num)
    clipped_step = jnp.clip(raw_step, -newton_clip, newton_clip)
    lam_next = (lam_n * safe_frob) * jnp.exp(clipped_step)

    is_nonzero = g_frob > 1e-12
    X_out = jnp.where(is_nonzero, X_f32, jnp.zeros_like(X_f32))
    lam_next = jnp.where(is_nonzero, lam_next, jnp.asarray(lam, dtype=jnp.float32))

    lmo = -(X_out.T if transposed else X_out)
    info = {
        "alpha_n": alpha_n,
        "mu0": mu0,
        "sigma_8": jnp.sqrt(sigma_8_sq),
        "tr_C": tr_C,
        "tr_C_eff": tr_C_eff,
        "resid": resid,
        "denom": denom,
        "raw_step": raw_step,
        "clipped_step": clipped_step,
        "polar_trace_frac": polar_frac,
    }
    return lmo, lam_next, info


fans_jax = fans_v1_jax
