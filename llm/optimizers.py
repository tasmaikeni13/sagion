"""Distributed XLA-compiled SAGION, SAGION+, Sagitta-LMO (FANS), Muon, NorMuon, and Auxiliary AdamW.

Designed for 32-chip ZeRO-1 matrix-optimizer sharding via shard_map:
  - Attention matrices padded to a multiple of 32 across chips
  - MLP matrices padded to a multiple of 32 across chips
  - Zero redundant LMO computation across chips; identical reduce-scatter +
    all-gather communication footprint to standard DDP all-reduce.
  - Identical auxiliary AdamW optimizer on embeddings, LM head, and 1D RMSNorms.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Sequence

import jax
import jax.numpy as jnp

from analysis.optimizers import muon_ns_jax
from analysis.polynomials import (
    EXACT_QUINTIC,
    JORDAN_MUON_5,
    POLAR_EXPRESS_5_OFFICIAL,
    _optimal_single_step_quintic,
)


def make_bf16_safe_minimax_schedule(
    l0: float,
    K: int,
    u_pad: float = 1.03,
    sf_out: float = 1.0 / 1.01,
) -> tuple[tuple[float, float, float], ...]:
    """
    Domain-padded minimax odd-quintic schedule unconditionally stable under bf16 rounding.
    Fits each Remez step over [l_k, u_k * u_pad] so bf16 rounding near the right endpoint
    never pushes singular values past the quintic divergence cliff.
    """
    l, u = float(l0), 1.0
    sched: list[tuple[float, float, float]] = []
    for k in range(K):
        (a, b, c), p_min, p_max = _optimal_single_step_quintic(l, u * u_pad, cushion=0.0)
        if k < K - 1:
            a, b, c = a * sf_out, b * sf_out, c * sf_out
            p_min *= sf_out
            p_max *= sf_out
        sched.append((a, b, c))
        l = max(1e-12, p_min)
        u = p_max
    return tuple(sched)


# 3-tier mu0-adaptive minimax schedules for FANS on real-world LLM gradient spectra (r=768..2048),
# covering normal, spiked, and ultra-spiked spectra down to mu0 ~ 6e-4 safely in bf16.
_FANS_TIERS: dict[int, Any] = {}
for _K, (_l_tight, _l_wide, _l_ultra), (_th_hi, _th_lo) in [
    (3, (0.050, 0.020, 0.010), (0.035, 0.015)),
    (4, (0.025, 0.008, 0.003), (0.018, 0.006)),
    (5, (0.012, 0.0035, 0.0012), (0.009, 0.0025)),
    (6, (0.008, 0.0018, 0.0006), (0.005, 0.0012)),
]:
    _FANS_TIERS[_K] = (
        (_th_hi, _th_lo),
        (
            make_bf16_safe_minimax_schedule(_l_tight, _K),
            make_bf16_safe_minimax_schedule(_l_wide, _K),
            make_bf16_safe_minimax_schedule(_l_ultra, _K),
        ),
    )


def _make_inv_sqrt_schedule(l0: float, K: int) -> tuple[tuple[float, float, float], ...]:
    """Domain-padded minimax odd-quintic schedule for A^{-1/2} on [l0^2, 1]."""
    l, u = float(l0), 1.0
    sched: list[tuple[float, float, float]] = []
    for k in range(K):
        (a, b, c), p_min, p_max = _optimal_single_step_quintic(l, u * 1.01, cushion=0.0)
        if k < K - 1:
            sf = 1.0 / 1.005
            a, b, c = a * sf, b * sf, c * sf
            p_min *= sf
            p_max *= sf
        sched.append((a, b, c))
        l = max(1e-8, p_min)
        u = p_max
    return tuple(sched)


_INV_SQRT_DELTA = 0.05
_L0_INV_HALF = math.sqrt(0.5 * _INV_SQRT_DELTA / (1.0 + _INV_SQRT_DELTA))
_L0_INV_QUART = math.sqrt(_L0_INV_HALF)
_INV_SQRT_3_SCHED = _make_inv_sqrt_schedule(_L0_INV_HALF, 3)
_INV_SQRT_2_SCHED = _make_inv_sqrt_schedule(_L0_INV_QUART, 2)

# Fast S0-only spectral tilt schedules (delta_s0 = 0.06, d2 = 0.0036) -> 1.9e-5 max rel err, zero PE5 call
_S0_DELTA = 0.06
_S0_D2 = _S0_DELTA * _S0_DELTA
_S0_L1 = math.sqrt(0.5 * _S0_D2 / (1.0 + _S0_D2))
_S0_L2 = math.sqrt(_S0_L1)
_S0_L3 = math.sqrt(_S0_L2)
_S0_SCHED_1 = _make_inv_sqrt_schedule(_S0_L1, 4)
_S0_SCHED_2 = _make_inv_sqrt_schedule(_S0_L2, 3)
_S0_SCHED_3 = _make_inv_sqrt_schedule(_S0_L3, 2)


def _mxu_mm(A: jax.Array, B: jax.Array) -> jax.Array:
    return jnp.matmul(A.astype(jnp.bfloat16), B.astype(jnp.bfloat16), preferred_element_type=jnp.float32)


def _mat_inv_sqrt(A_scaled: jax.Array, sched: tuple[tuple[float, float, float], ...]) -> jax.Array:
    """Compute A_scaled^{-1/2} for symmetric PSD A_scaled with spectrum in [l0^2, 1]."""
    r = A_scaled.shape[0]
    I_r = jnp.eye(r, dtype=jnp.float32)
    Y = I_r
    for ak, bk, ck in sched:
        Mk = _mxu_mm(_mxu_mm(Y, A_scaled), Y)
        Mk = 0.5 * (Mk + Mk.T)
        Mk2 = _mxu_mm(Mk, Mk)
        P = ak * I_r + bk * Mk + ck * Mk2
        Y = _mxu_mm(Y, P)
        Y = 0.5 * (Y + Y.T)
    return Y


def _tilt_from_B(
    B_sym: jax.Array,
    delta: float = _INV_SQRT_DELTA,
    tilt_power: float | jax.Array = 0.25,
) -> jax.Array:
    """
    Shared matrix-free spectral tilt T ~ (sigma_hat + delta)^{-tilt_power} from symmetric PSD B_sym ~ V Sigma V^T.
    Normalizes B_sym by its certified Schatten-4 spectral upper bound (zero extra PE5 loops).
    """
    r = B_sym.shape[0]
    I_r = jnp.eye(r, dtype=jnp.float32)
    B = 0.5 * (B_sym + B_sym.T)
    b_frob = jnp.maximum(jnp.linalg.norm(B), 1e-24)
    B_n = B / b_frob
    B2 = _mxu_mm(B_n, B_n)
    s_bound = jnp.maximum(jnp.minimum(1.0, jnp.power(jnp.maximum(jnp.linalg.norm(B2), 1e-30), 0.25)) * 1.02, 1e-12)
    B_hat = 0.5 * (B_n + B_n.T) / s_bound
    A_s = (B_hat + delta * I_r) / (1.0 + delta)

    Y_half = _mat_inv_sqrt(A_s, _INV_SQRT_3_SCHED)  # ~ (B_hat + delta I)^{-1/2} * sqrt(1+delta)
    if isinstance(tilt_power, (int, float)) and abs(float(tilt_power) - 0.5) < 1e-6:
        return Y_half
    Y_n = math.sqrt(delta / (1.0 + delta)) * Y_half
    Z = _mat_inv_sqrt(Y_n, _INV_SQRT_2_SCHED)
    T_quart = _mxu_mm(Y_n, Z)  # ~ (B_hat + delta I)^{-1/4}
    T_quart = 0.5 * (T_quart + T_quart.T)
    if isinstance(tilt_power, (int, float)) and abs(float(tilt_power) - 0.25) < 1e-6:
        return T_quart
    # Smoothly interpolate between I, T_quart (p=0.25), and Y_half (p=0.50)
    T_quart_n = T_quart / jnp.maximum(jnp.sqrt(jnp.mean(T_quart ** 2)), 1e-12)
    Y_half_n = Y_half / jnp.maximum(jnp.sqrt(jnp.mean(Y_half ** 2)), 1e-12)
    tp = jnp.asarray(tilt_power, dtype=jnp.float32)
    w_lo = jnp.clip(tp / 0.25, 0.0, 1.0)
    w_hi = jnp.clip((tp - 0.25) / 0.25, 0.0, 1.0)
    return jnp.where(tp < 0.25, (1.0 - w_lo) * I_r + w_lo * T_quart_n, (1.0 - w_hi) * T_quart_n + w_hi * Y_half_n)


def _spectral_tilt_operator(
    M_in: jax.Array,
    P_ref: jax.Array,
    delta: float = _INV_SQRT_DELTA,
    tilt_power: float | jax.Array = 0.25,
) -> jax.Array:
    """Matrix-free symmetric spectral tilt from M_in and a reference polar factor P_ref."""
    m, n = M_in.shape
    transposed = m < n
    M_w = (M_in.T if transposed else M_in).astype(jnp.float32)
    P_w = (P_ref.T if transposed else P_ref).astype(jnp.float32)
    B = 0.5 * (_mxu_mm(P_w.T, M_w) + _mxu_mm(M_w.T, P_w))
    return _tilt_from_B(B, delta=delta, tilt_power=tilt_power)


def _spectral_tilt_from_s0(
    S0_hat: jax.Array,
    tilt_power: float | jax.Array = 0.25,
) -> jax.Array:
    """
    Fast r x r spectral tilt directly from FANS Step-0 Gram matrix S0_hat = S0 / sigma_8_sq (PSD, in [0, 1]).
    Computes (S0_hat + delta^2 I)^{-p/2} ~ (sigma_hat^2 + delta^2)^{-p/2} without any PE5 pass.
    """
    r = S0_hat.shape[0]
    I_r = jnp.eye(r, dtype=jnp.float32)
    S_sym = 0.5 * (S0_hat + S0_hat.T)
    A = (S_sym / 1.02 + _S0_D2 * I_r) / (1.0 + _S0_D2)
    Y = _mat_inv_sqrt(A, _S0_SCHED_1)  # ~ (s^2 + d^2)^{-1/2} * sqrt(1+d^2)
    Y_n = _S0_L1 * Y
    Z = _mat_inv_sqrt(Y_n, _S0_SCHED_2)
    T_half = 0.5 * (_mxu_mm(Y_n, Z) + _mxu_mm(Y_n, Z).T)  # ~ (s^2 + d^2)^{-1/4}
    if isinstance(tilt_power, (int, float)) and abs(float(tilt_power) - 0.5) < 1e-6:
        return T_half
    W_q = _mat_inv_sqrt(T_half, _S0_SCHED_3)
    T_quart = 0.5 * (_mxu_mm(T_half, W_q) + _mxu_mm(T_half, W_q).T)  # ~ (s^2 + d^2)^{-1/8}
    if isinstance(tilt_power, (int, float)) and abs(float(tilt_power) - 0.25) < 1e-6:
        return T_quart
    T_quart_n = T_quart / jnp.maximum(jnp.sqrt(jnp.mean(T_quart ** 2)), 1e-12)
    T_half_n = T_half / jnp.maximum(jnp.sqrt(jnp.mean(T_half ** 2)), 1e-12)
    tp = jnp.asarray(tilt_power, dtype=jnp.float32)
    w_lo = jnp.clip(tp / 0.25, 0.0, 1.0)
    w_hi = jnp.clip((tp - 0.25) / 0.25, 0.0, 1.0)
    return jnp.where(tp < 0.25, (1.0 - w_lo) * I_r + w_lo * T_quart_n, (1.0 - w_hi) * T_quart_n + w_hi * T_half_n)


def fans_jax(
    G: jax.Array,
    lam: jax.Array,
    kappa: jax.Array | float,
    K: int,
    safety_s8: float,
    use_adaptive_poly: bool,
    sched_override: Sequence[tuple[float, float, float]] | None,
    eps_num: float = 1e-6,
    newton_clip: float = 0.5,
    lam_floor_rel: float = 1e-8,
    high_prec_k0: bool = False,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Factored Augmented Newton-Schulz (FANS) oracle with Schatten-8 envelope and 3-tier minimax polynomials."""
    m, n = G.shape
    transposed = m < n
    G_work = (G.T if transposed else G).astype(jnp.float32)
    _, r = G_work.shape

    g_frob = jnp.linalg.norm(G_work)
    safe_frob = jnp.maximum(g_frob, 1e-24)
    G_n = G_work / safe_frob
    lam_n = jnp.maximum(jnp.asarray(lam, dtype=jnp.float32) / safe_frob, lam_floor_rel)

    mm_k0 = (lambda A, B: jnp.matmul(A.astype(jnp.float32), B.astype(jnp.float32), precision=jax.lax.Precision.HIGH)) if high_prec_k0 else _mxu_mm
    S0 = mm_k0(G_n.T, G_n)
    S2 = mm_k0(S0, S0)
    sigma_8_sq = jnp.minimum(1.0, jnp.sqrt(jnp.maximum(jnp.linalg.norm(S2), 1e-30)))
    alpha_n = jnp.sqrt(lam_n * lam_n + (safety_s8 * safety_s8) * sigma_8_sq + 1e-24)

    mu0 = lam_n / alpha_n
    inv_a2 = 1.0 / (alpha_n * alpha_n)
    inv_a4 = inv_a2 * inv_a2
    mu0_2 = mu0 * mu0
    mu0_4 = mu0_2 * mu0_2

    if sched_override is not None:
        sched_arr = jnp.asarray(sched_override, dtype=jnp.float32)
    else:
        (th_hi, th_lo), (s_tight, s_wide, s_ultra) = _FANS_TIERS[K]
        if use_adaptive_poly:
            sched_arr = jnp.where(
                mu0 >= th_hi,
                jnp.asarray(s_tight, dtype=jnp.float32),
                jnp.where(mu0 >= th_lo, jnp.asarray(s_wide, dtype=jnp.float32), jnp.asarray(s_ultra, dtype=jnp.float32)),
            )
        else:
            sched_arr = jnp.asarray(s_tight, dtype=jnp.float32)

    X0 = G_n / alpha_n
    I_r = jnp.eye(r, dtype=jnp.float32)

    # Step k = 0 reusing cached S0, S2 (high precision avoids bf16 ULP dip under s_ultra)
    a0, b0, c0 = sched_arr[0, 0], sched_arr[0, 1], sched_arr[0, 2]
    M0 = inv_a2 * S0 + mu0_2 * I_r
    M0_sq = inv_a4 * S2 + (2.0 * mu0_2 * inv_a2) * S0 + mu0_4 * I_r
    P = a0 * I_r + b0 * M0 + c0 * M0_sq
    X = mm_k0(X0 if high_prec_k0 else X0.astype(jnp.bfloat16), P).astype(jnp.bfloat16)
    C = mu0 * P

    # Steps k = 1 .. K - 1
    for k in range(1, sched_arr.shape[0]):
        ak, bk, ck = sched_arr[k, 0], sched_arr[k, 1], sched_arr[k, 2]
        XtX = _mxu_mm(X.T, X)
        C2 = _mxu_mm(C, C)
        M = XtX + C2
        M2 = _mxu_mm(M, M)
        P = ak * I_r + bk * M + ck * M2
        X = _mxu_mm(X, P).astype(jnp.bfloat16)
        C = _mxu_mm(C, P)

    X_f32 = X.astype(jnp.float32)
    XtX_f32 = _mxu_mm(X_f32.T, X_f32)
    C2_f32 = _mxu_mm(C, C)
    polar_frac = jnp.trace(XtX_f32 + C2_f32) / float(r)

    tr_C = jnp.trace(C)
    scale_fix = jnp.sqrt(jnp.clip(polar_frac, 0.25, 1.05))
    tr_C_eff = jnp.minimum(float(r), tr_C / scale_fix)

    resid = (float(r) - tr_C_eff) - jnp.asarray(kappa, dtype=jnp.float32)
    denom = jnp.maximum(jnp.sum(C * XtX_f32), 0.0)
    raw_step = resid / (denom + eps_num)
    clipped_step = jnp.clip(raw_step, -newton_clip, newton_clip)
    lam_next = (lam_n * safe_frob) * jnp.exp(clipped_step)

    is_nonzero = g_frob > 1e-12
    X_out = jnp.where(is_nonzero, X_f32, jnp.zeros_like(X_f32))
    lam_next = jnp.where(is_nonzero, lam_next, jnp.asarray(lam, dtype=jnp.float32))
    lmo = -(X_out.T if transposed else X_out)
    return lmo, lam_next, {
        "mu0": mu0,
        "denom": denom,
        "clipped_step": clipped_step,
        "polar_trace_frac": polar_frac,
        "C_K": C,
        "S0_hat": S0 / jnp.maximum(sigma_8_sq, 1e-30),
        "lam_used": jnp.where(is_nonzero, lam_n * safe_frob, 0.0),
    }


@dataclasses.dataclass(frozen=True)
class OptimizerConfig:
    """Configuration for SAGION, SAGION+, Sagitta-LMO, Muon, NorMuon, and Auxiliary AdamW."""

    opt_type: str = "muon"  # "muon", "normuon", "sagion", "sagion+", "sagitta_lmo"
    lr: float = 0.015
    wd: float = 0.02
    momentum_beta: float = 0.95
    use_nesterov: bool = True
    grad_clip: float = 1.0

    # Muon options
    muon_poly: str = "polar_express_5"  # "polar_express_5" or "jordan_5"

    # Sagitta-LMO / FANS options
    K: int = 6
    c_min: float = 0.25
    c_max: float = 0.85
    rho_half: float = 0.025
    c_schedule_mode: str = "coherence"  # "coherence", "fixed", or "late_anneal"
    c_anneal_start_frac: float = 0.60
    rms_match: bool = True
    safety_s8: float = 1.015
    use_adaptive_poly: bool = True
    fixed_schedule_mode: str | None = None  # None, "exact_quintic_5", "polar_express_5"

    # Band-Pass spectral operator & normalization options
    spec_mode: str = "sagitta_lmo"      # "bandpass", "sagitta_lmo" (alias "default"), "tilt_only" (alias "tilt_pow"), "bandpass_s0", "bandpass_sp", "fans_topdamp"
    tilt_power: float = 0.25            # e.g. 0.25 (~sigma^{-1/4}), 0.50 (~sigma^{-1/2})
    tilt_start_frac: float = 0.0        # 0.0 = full-run; >0 = ramp in during cooldown
    tilt_ramp_frac: float = 0.15
    fans_damp_alpha: float = 0.60       # blend weight on C_K in fans_topdamp
    fans_damp_sqrt: bool = False        # use C_K^{1/2} instead of linear blend
    pre_var_mode: str = "none"          # "none", "vs", "disagree"
    pre_var_beta2: float = 0.95
    pre_var_pow: float = 0.50           # 0.5 for Muon-VS (v^{-1/2}), 0.25 for gentle
    post_norm_mode: str = "none"        # "none", "off", "normuon_row", "grad_rowcol"
    post_norm_beta2: float = 0.95
    post_norm_pow: float = 0.50         # 0.5 for NorMuon (v^{-1/2}), 0.25 for grad_rowcol
    wd_mode: str = "l2"                 # "l2", "spectral_mix", "spectral_pure"
    swd_mix: float = 0.50               # fraction of energy-matched Schatten-1 WD
    layer_mode: str = "uniform"         # "uniform", "role_selective" (alias "step1_selective"), "lr_only"

    # Identical Auxiliary AdamW options
    aux_lr: float = 8e-4
    aux_beta1: float = 0.9
    aux_beta2: float = 0.95
    aux_eps: float = 1e-8
    aux_wd_2d: float = 0.01
    aux_wd_1d: float = 0.0

    # Identical LR Schedule options
    warmup_steps: int = 192
    total_steps: int = 3840
    min_lr_ratio: float = 0.1


def _canonical_opt_type(opt_type: str) -> str:
    key = opt_type.strip().lower().replace("-", "_")
    if key in ("muon", "muon_pe5"):
        return "muon"
    if key in ("normuon", "normuon_pe5"):
        return "normuon"
    if key in ("sagion", "sagion+", "sagion_plus", "sagitta_lmo"):
        return key
    raise ValueError(f"Unknown opt_type={opt_type!r}")


def _canonical_spec_mode(spec_mode: str) -> str:
    key = spec_mode.strip().lower()
    if key == "default":
        return "sagitta_lmo"
    if key == "tilt_pow":
        return "tilt_only"
    if key in ("sagitta_lmo", "tilt_only", "fans_topdamp", "bandpass", "bandpass_s0", "bandpass_sp"):
        return key
    raise ValueError(f"Unknown spec_mode={spec_mode!r}")


def _canonical_layer_mode(layer_mode: str) -> str:
    key = layer_mode.strip().lower()
    if key == "step1_selective":
        return "role_selective"
    if key in ("uniform", "role_selective", "lr_only"):
        return key
    raise ValueError(f"Unknown layer_mode={layer_mode!r}")


def _resolve_effective_modes(cfg: OptimizerConfig) -> tuple[str, str, str, str]:
    """Resolve canonical (opt_family, spec_mode, layer_mode, post_norm_mode) tuple."""
    opt_raw = _canonical_opt_type(cfg.opt_type)
    spec_mode = _canonical_spec_mode(cfg.spec_mode)
    layer_mode = _canonical_layer_mode(cfg.layer_mode)
    post_norm_mode = cfg.post_norm_mode

    if opt_raw == "normuon":
        opt_family = "muon"
        if post_norm_mode == "none":
            post_norm_mode = "normuon_row"
    elif opt_raw == "muon":
        opt_family = "muon"
    elif opt_raw in ("sagion+", "sagion_plus"):
        opt_family = "sagion"
        if spec_mode == "sagitta_lmo":
            spec_mode = "bandpass"
        if layer_mode == "uniform":
            layer_mode = "role_selective"
    else:  # "sagion" or "sagitta_lmo"
        opt_family = "sagion"

    return opt_family, spec_mode, layer_mode, post_norm_mode


def sagion_config(
    lr: float = 0.015,
    wd: float = 0.05,
    c: float = 0.90,
    tilt_power: float = 0.25,
    K: int = 6,
    momentum_beta: float = 0.95,
    use_nesterov: bool = True,
    c_min: float | None = None,
    c_max: float | None = None,
    c_schedule_mode: str = "fixed",
    spec_mode: str = "bandpass",
    layer_mode: str = "uniform",
    post_norm_mode: str = "none",
    **kwargs: Any,
) -> OptimizerConfig:
    """Create a SAGION preset config (Uniform Band-Pass: c=0.90, tilt_power=0.25, delta=0.05, K=6)."""
    eff_c_min = float(c if c_min is None else c_min)
    eff_c_max = float(c if c_max is None else c_max)
    return OptimizerConfig(
        opt_type="sagion",
        lr=lr,
        wd=wd,
        momentum_beta=momentum_beta,
        use_nesterov=use_nesterov,
        K=K,
        c_min=eff_c_min,
        c_max=eff_c_max,
        c_schedule_mode=c_schedule_mode,
        spec_mode=spec_mode,
        tilt_power=tilt_power,
        layer_mode=layer_mode,
        post_norm_mode=post_norm_mode,
        **kwargs,
    )


def sagion_plus_config(
    lr: float = 0.015,
    wd: float = 0.05,
    tilt_power: float = 0.25,
    K: int = 6,
    momentum_beta: float = 0.95,
    use_nesterov: bool = True,
    c_min: float = 0.88,
    c_max: float = 0.96,
    c_schedule_mode: str = "fixed",
    spec_mode: str = "bandpass",
    layer_mode: str = "role_selective",
    post_norm_mode: str = "none",
    post_norm_beta2: float = 0.95,
    post_norm_pow: float = 0.50,
    **kwargs: Any,
) -> OptimizerConfig:
    """Create a SAGION+ preset config (role-selective Attention/MLP geometry + MLP NorMuon row norm)."""
    return OptimizerConfig(
        opt_type="sagion",
        lr=lr,
        wd=wd,
        momentum_beta=momentum_beta,
        use_nesterov=use_nesterov,
        K=K,
        c_min=c_min,
        c_max=c_max,
        c_schedule_mode=c_schedule_mode,
        spec_mode=spec_mode,
        tilt_power=tilt_power,
        layer_mode=layer_mode,
        post_norm_mode=post_norm_mode,
        post_norm_beta2=post_norm_beta2,
        post_norm_pow=post_norm_pow,
        **kwargs,
    )


def sagitta_lmo_config(
    lr: float = 0.015,
    wd: float = 0.05,
    c: float = 0.85,
    K: int = 6,
    momentum_beta: float = 0.95,
    use_nesterov: bool = True,
    c_min: float | None = None,
    c_max: float | None = None,
    c_schedule_mode: str = "fixed",
    spec_mode: str = "sagitta_lmo",
    layer_mode: str = "uniform",
    post_norm_mode: str = "none",
    **kwargs: Any,
) -> OptimizerConfig:
    """Create a Sagitta-LMO preset config (pure monotone Sagitta Spectral Ball LMO via FANS)."""
    eff_c_min = float(c if c_min is None else c_min)
    eff_c_max = float(c if c_max is None else c_max)
    return OptimizerConfig(
        opt_type="sagion",
        lr=lr,
        wd=wd,
        momentum_beta=momentum_beta,
        use_nesterov=use_nesterov,
        K=K,
        c_min=eff_c_min,
        c_max=eff_c_max,
        c_schedule_mode=c_schedule_mode,
        spec_mode=spec_mode,
        layer_mode=layer_mode,
        post_norm_mode=post_norm_mode,
        **kwargs,
    )


def MuonPE5(
    lr: float = 0.015,
    wd: float = 0.05,
    momentum_beta: float = 0.95,
    use_nesterov: bool = True,
    muon_poly: str = "polar_express_5",
    **kwargs: Any,
) -> OptimizerConfig:
    """Create a Muon-PE5 preset config."""
    return OptimizerConfig(
        opt_type="muon",
        lr=lr,
        wd=wd,
        momentum_beta=momentum_beta,
        use_nesterov=use_nesterov,
        muon_poly=muon_poly,
        spec_mode="sagitta_lmo",
        layer_mode="uniform",
        post_norm_mode="none",
        **kwargs,
    )


def NorMuonPE5(
    lr: float = 0.015,
    wd: float = 0.05,
    momentum_beta: float = 0.95,
    use_nesterov: bool = True,
    muon_poly: str = "polar_express_5",
    post_norm_beta2: float = 0.95,
    post_norm_pow: float = 0.50,
    **kwargs: Any,
) -> OptimizerConfig:
    """Create a NorMuon-PE5 preset config (Muon-PE5 with norm-preserving row normalization)."""
    return OptimizerConfig(
        opt_type="muon",
        lr=lr,
        wd=wd,
        momentum_beta=momentum_beta,
        use_nesterov=use_nesterov,
        muon_poly=muon_poly,
        spec_mode="sagitta_lmo",
        layer_mode="uniform",
        post_norm_mode="normuon_row",
        post_norm_beta2=post_norm_beta2,
        post_norm_pow=post_norm_pow,
        **kwargs,
    )


SAGION = sagion_config
SAGIONPlus = sagion_plus_config
SagittaLMO = sagitta_lmo_config


def lr_schedule_factor(step: jax.Array, cfg: OptimizerConfig) -> jax.Array:
    s = step.astype(jnp.float32)
    w = float(max(cfg.warmup_steps, 1))
    T = float(max(cfg.total_steps, cfg.warmup_steps + 1))
    warmup_fac = (s + 1.0) / w
    progress = jnp.clip((s - w) / max(T - w, 1.0), 0.0, 1.0)
    cosine_fac = cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + jnp.cos(math.pi * progress))
    return jnp.where(s < w, warmup_fac, cosine_fac)


def _pad_to_32(n: int) -> int:
    return ((n + 31) // 32) * 32


def pack_matrix_groups(attn_mats: jax.Array, mlp_mats: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Flatten [L, 4, d, d] and [L, 3, d_ff, d] and pad each to a multiple of 32 for 32-chip sharding."""
    _, _, d_a, _ = attn_mats.shape
    _, _, m_m, n_m = mlp_mats.shape
    a_flat = attn_mats.reshape(-1, d_a, d_a)
    m_flat = mlp_mats.reshape(-1, m_m, n_m)
    a_pad = jnp.pad(a_flat, ((0, _pad_to_32(a_flat.shape[0]) - a_flat.shape[0]), (0, 0), (0, 0)))
    m_pad = jnp.pad(m_flat, ((0, _pad_to_32(m_flat.shape[0]) - m_flat.shape[0]), (0, 0), (0, 0)))
    return a_pad, m_pad


def unpack_matrix_groups(a_pad: jax.Array, m_pad: jax.Array, n_layers: int = 12) -> tuple[jax.Array, jax.Array]:
    a_flat = a_pad[: n_layers * 4].reshape(n_layers, 4, a_pad.shape[1], a_pad.shape[2])
    m_flat = m_pad[: n_layers * 3].reshape(n_layers, 3, m_pad.shape[1], m_pad.shape[2])
    return a_flat, m_flat


def build_mup_scales(n_layers: int = 12, d_model: int = 768, d_ff: int = 2048) -> tuple[jax.Array, jax.Array]:
    """Per-matrix muP rectangular scaling sqrt(d_out / d_in), zeroed on padding slots."""
    a_len = _pad_to_32(n_layers * 4)
    m_len = _pad_to_32(n_layers * 3)
    a_scales = jnp.zeros((a_len,), dtype=jnp.float32).at[: n_layers * 4].set(1.0)

    # mlp_mats order per layer: [w_gate (d_in -> d_ff), w_up (d_in -> d_ff), w_down (d_ff -> d_in)]
    s_up = math.sqrt(float(d_ff) / float(d_model))
    s_dn = math.sqrt(float(d_model) / float(d_ff))
    per_layer = jnp.array([s_up, s_up, s_dn], dtype=jnp.float32)
    m_real = jnp.tile(per_layer, n_layers)
    m_scales = jnp.zeros((m_len,), dtype=jnp.float32).at[: n_layers * 3].set(m_real)
    return a_scales, m_scales


def build_role_ids(n_layers: int = 12) -> tuple[jax.Array, jax.Array]:
    """Per-matrix role IDs: attn 0..3 (wq, wk, wv, wo), mlp 4..6 (w_gate, w_up, w_down), -1=padding."""
    a_len = _pad_to_32(n_layers * 4)
    m_len = _pad_to_32(n_layers * 3)
    a_roles = jnp.full((a_len,), -1, dtype=jnp.int32).at[: n_layers * 4].set(jnp.tile(jnp.array([0, 1, 2, 3], dtype=jnp.int32), n_layers))
    m_roles = jnp.full((m_len,), -1, dtype=jnp.int32).at[: n_layers * 3].set(jnp.tile(jnp.array([4, 5, 6], dtype=jnp.int32), n_layers))
    return a_roles, m_roles


def init_matrix_group_state(n_mats: int, r: int, m_shape: int, cfg: OptimizerConfig) -> dict[str, jax.Array]:
    _, _, layer_mode, post_norm_mode = _resolve_effective_modes(cfg)
    c0 = cfg.c_max if cfg.c_schedule_mode == "late_anneal" else 0.5 * (cfg.c_min + cfg.c_max)
    kap0 = c0 * float(r)
    beta0 = math.sqrt(max(kap0 * (2.0 - c0), 1e-8))
    st: dict[str, jax.Array] = {
        "m": jnp.zeros((n_mats, m_shape, r), dtype=jnp.float32),
        "tilde_lam": jnp.full((n_mats,), 1.0 / beta0, dtype=jnp.float32),
        "rho_bar": jnp.full((n_mats,), cfg.rho_half, dtype=jnp.float32),
    }
    if post_norm_mode not in ("none", "off") or layer_mode == "role_selective":
        st["v_row"] = jnp.zeros((n_mats, m_shape), dtype=jnp.float32)
        st["v_col"] = jnp.zeros((n_mats, r), dtype=jnp.float32)
    if cfg.pre_var_mode != "none":
        st["v_mat"] = jnp.zeros((n_mats, m_shape, r), dtype=jnp.float32)
    return st


def init_sagion_state(shape: tuple[int, int], cfg: OptimizerConfig | None = None) -> dict[str, jax.Array]:
    """Initialize optimizer state for a single 2D matrix of shape `(m_rows, n_cols)`."""
    if len(shape) != 2:
        raise ValueError(f"Expected 2D matrix shape, got {shape!r}")
    if cfg is None:
        cfg = SAGION()
    _, _, layer_mode, post_norm_mode = _resolve_effective_modes(cfg)
    m_rows, n_cols = int(shape[0]), int(shape[1])
    r = min(m_rows, n_cols)
    c0 = cfg.c_max if cfg.c_schedule_mode == "late_anneal" else 0.5 * (cfg.c_min + cfg.c_max)
    kap0 = c0 * float(r)
    beta0 = math.sqrt(max(kap0 * (2.0 - c0), 1e-8))
    st: dict[str, jax.Array] = {
        "m": jnp.zeros((m_rows, n_cols), dtype=jnp.float32),
        "tilde_lam": jnp.asarray(1.0 / beta0, dtype=jnp.float32),
        "rho_bar": jnp.asarray(cfg.rho_half, dtype=jnp.float32),
        "step": jnp.asarray(0, dtype=jnp.int32),
    }
    if post_norm_mode not in ("none", "off") or layer_mode == "role_selective":
        st["v_row"] = jnp.zeros((m_rows,), dtype=jnp.float32)
        st["v_col"] = jnp.zeros((n_cols,), dtype=jnp.float32)
    if cfg.pre_var_mode != "none":
        st["v_mat"] = jnp.zeros((m_rows, n_cols), dtype=jnp.float32)
    return st


def init_aux_state(aux_params: dict[str, Any]) -> dict[str, Any]:
    return {
        "m": jax.tree_util.tree_map(jnp.zeros_like, aux_params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, aux_params),
    }


def _resolve_sagion_schedule(cfg: OptimizerConfig) -> tuple[tuple[float, float, float], ...] | None:
    if cfg.fixed_schedule_mode is None:
        return None
    if cfg.fixed_schedule_mode == "exact_quintic_5":
        return (EXACT_QUINTIC,) * 5
    if cfg.fixed_schedule_mode == "polar_express_5":
        return tuple(POLAR_EXPRESS_5_OFFICIAL)
    raise ValueError(f"Unknown fixed_schedule_mode={cfg.fixed_schedule_mode}")


def _apply_right_operator(X: jax.Array, T_r: jax.Array) -> jax.Array:
    """Apply symmetric r x r right spectral operator T_r to X (or left-apply if X is wide)."""
    m, n = X.shape
    if m < n:
        return _mxu_mm(T_r, X)
    return _mxu_mm(X, T_r)


def _single_matrix_update(
    W: jax.Array,
    G: jax.Array,
    m_prev: jax.Array,
    tilde_lam_prev: jax.Array,
    rho_bar_prev: jax.Array,
    v_row_prev: jax.Array | None,
    v_col_prev: jax.Array | None,
    v_mat_prev: jax.Array | None,
    mup_scale: jax.Array | float,
    role_id: jax.Array | int,
    lr_t: jax.Array | float,
    step: jax.Array | int,
    cfg: OptimizerConfig,
) -> tuple[jax.Array, dict[str, jax.Array], dict[str, jax.Array]]:
    opt_family, spec_mode, layer_mode, post_norm_mode = _resolve_effective_modes(cfg)
    mup_scale_arr = jnp.asarray(mup_scale, dtype=jnp.float32)
    role_id_arr = jnp.asarray(role_id, dtype=jnp.int32)
    lr_arr = jnp.asarray(lr_t, dtype=jnp.float32)
    step_arr = jnp.asarray(step, dtype=jnp.int32)

    r = min(W.shape)
    alpha = 1.0 - cfg.momentum_beta
    M_cur = cfg.momentum_beta * m_prev + alpha * G
    M_lmo = (alpha * G + cfg.momentum_beta * M_cur) if cfg.use_nesterov else M_cur

    is_active = mup_scale_arr > 0.0
    t_next = step_arr.astype(jnp.float32) + 1.0

    # Optional pre-orthogonalization variance scaling
    M_in = M_lmo
    new_v_mat = v_mat_prev
    if cfg.pre_var_mode != "none":
        assert v_mat_prev is not None
        diff_sq = (G * G) if cfg.pre_var_mode == "vs" else ((G - m_prev) ** 2)
        v_mat_new = cfg.pre_var_beta2 * v_mat_prev + (1.0 - cfg.pre_var_beta2) * diff_sq
        bc_v = 1.0 - (cfg.pre_var_beta2 ** t_next)
        v_hat = v_mat_new / jnp.maximum(bc_v, 1e-8)
        eps_rel = 1e-4 * jnp.mean(v_hat) + 1e-24
        M_in = M_lmo / jnp.power(v_hat + eps_rel, cfg.pre_var_pow)
        new_v_mat = jnp.where(is_active, v_mat_new, v_mat_prev)

    # Role-selective Attention-vs-MLP geometry (for SAGION+)
    is_qk = (role_id_arr == 0) | (role_id_arr == 1)
    is_v = role_id_arr == 2
    is_o = role_id_arr == 3
    is_mlp = role_id_arr >= 4

    if opt_family == "muon":
        sched: Sequence[tuple[float, float, float]] = (
            POLAR_EXPRESS_5_OFFICIAL if cfg.muon_poly == "polar_express_5" else (JORDAN_MUON_5,) * 5
        )
        frob_safety = 1.01 if cfg.muon_poly == "polar_express_5" else 1.0
        lmo_pe = muon_ns_jax(M_in, schedule=sched, frob_safety=frob_safety)

        if spec_mode == "tilt_only":
            # Compute matrix-free spectral tilt (sigma_hat + delta)^{-p}
            eff_tilt_p = cfg.tilt_power
            if layer_mode == "role_selective":
                eff_tilt_p = jnp.where(is_v, 0.35, jnp.where(is_mlp, 0.20, 0.25))
            T_r = _spectral_tilt_operator(M_in, -lmo_pe, delta=_INV_SQRT_DELTA, tilt_power=eff_tilt_p)
            delta_tilt = _apply_right_operator(lmo_pe, T_r)
            rms_pe = jnp.maximum(jnp.sqrt(jnp.mean(lmo_pe ** 2)), 1e-12)
            rms_ti = jnp.maximum(jnp.sqrt(jnp.mean(delta_tilt ** 2)), 1e-12)
            delta_tilt = delta_tilt * (rms_pe / rms_ti)

            if cfg.tilt_start_frac > 0.0:
                start_s = cfg.tilt_start_frac * float(max(cfg.total_steps, 1))
                span_s = max(cfg.tilt_ramp_frac * float(max(cfg.total_steps, 1)), 1.0)
                w_ramp = jnp.clip((step_arr.astype(jnp.float32) - start_s) / span_s, 0.0, 1.0)
                delta_mix = (1.0 - w_ramp) * lmo_pe + w_ramp * delta_tilt
                rms_mix = jnp.maximum(jnp.sqrt(jnp.mean(delta_mix ** 2)), 1e-12)
                delta = delta_mix * (rms_pe / rms_mix)
            else:
                delta = delta_tilt
        else:
            delta = lmo_pe

        new_tilde = tilde_lam_prev
        new_rho = rho_bar_prev
        c_t = jnp.asarray(1.0, dtype=jnp.float32)
        mu0 = jnp.asarray(0.0, dtype=jnp.float32)
        polar_frac = jnp.asarray(1.0, dtype=jnp.float32)
        denom = jnp.asarray(1.0, dtype=jnp.float32)
        clipped_step = jnp.asarray(0.0, dtype=jnp.float32)
    elif opt_family == "sagion":
        # Signed gradient-momentum coherence before updating M_t (Theorem 12)
        g_f = jnp.linalg.norm(G)
        mp_f = jnp.linalg.norm(m_prev)
        dot_gm = jnp.sum(G * m_prev)
        rho_inst = jnp.where(
            step_arr > 0,
            jnp.clip(dot_gm / jnp.maximum(g_f * mp_f, 1e-12), -1.0, 1.0),
            jnp.asarray(cfg.rho_half, dtype=jnp.float32),
        )
        rho_bar = 0.95 * rho_bar_prev + 0.05 * rho_inst
        if cfg.c_schedule_mode == "late_anneal":
            start_s = cfg.c_anneal_start_frac * float(max(cfg.total_steps, 1))
            span_s = max((1.0 - cfg.c_anneal_start_frac) * float(max(cfg.total_steps, 1)), 1.0)
            frac = jnp.clip((step_arr.astype(jnp.float32) - start_s) / span_s, 0.0, 1.0)
            c_t = cfg.c_min + (cfg.c_max - cfg.c_min) * 0.5 * (1.0 + jnp.cos(math.pi * frac))
        elif cfg.c_schedule_mode == "fixed" or abs(cfg.c_max - cfg.c_min) < 1e-8:
            c_t = jnp.asarray(cfg.c_min, dtype=jnp.float32)
        else:
            pos_rho = jnp.maximum(rho_bar, 0.0)
            z_t = pos_rho / (pos_rho + cfg.rho_half)
            c_t = cfg.c_min + (cfg.c_max - cfg.c_min) * z_t
        if layer_mode == "role_selective":
            # Tail trim aggressively on low-SNR Q/K, keep full tail on productive MLP
            c_t = jnp.where(is_qk, jnp.minimum(c_t, 0.88), jnp.where(is_mlp, 0.96, 0.92))
        kap_t = c_t * float(r)

        m_frob = jnp.linalg.norm(M_in)
        lam_t = tilde_lam_prev * jnp.maximum(m_frob, 1e-12)
        sched_override = _resolve_sagion_schedule(cfg)
        lmo, lam_next, info = fans_jax(
            M_in,
            lam_t,
            kappa=kap_t,
            K=cfg.K,
            safety_s8=cfg.safety_s8,
            use_adaptive_poly=cfg.use_adaptive_poly,
            sched_override=sched_override,
            high_prec_k0=(spec_mode == "bandpass_sp"),
        )
        new_tilde = jnp.where(m_frob > 1e-12, lam_next / jnp.maximum(m_frob, 1e-12), tilde_lam_prev)
        new_rho = rho_bar

        if spec_mode == "fans_topdamp":
            lmo_pe = muon_ns_jax(M_in, schedule=POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01)
            C_K = info["C_K"]
            I_r = jnp.eye(r, dtype=jnp.float32)
            if cfg.fans_damp_sqrt:
                # Shift eigenvalues cleanly with +delta*I (never entrywise clip!) -> C_K^{1/2}
                C_sym = 0.5 * (C_K + C_K.T)
                C_sq = _mxu_mm(C_sym, C_sym)
                c_bound = jnp.maximum(1.0, jnp.power(jnp.maximum(jnp.linalg.norm(C_sq), 1e-30), 0.25) * 1.02)
                C_reg = (C_sym / c_bound + _INV_SQRT_DELTA * I_r) / (1.0 + _INV_SQRT_DELTA)
                C_inv = _mat_inv_sqrt(C_reg, _INV_SQRT_3_SCHED)
                C_eff = _mxu_mm(C_reg, C_inv)
                C_eff = 0.5 * (C_eff + C_eff.T)
            else:
                C_eff = C_K
            T_r = (1.0 - cfg.fans_damp_alpha) * I_r + cfg.fans_damp_alpha * C_eff
            delta_raw = _apply_right_operator(lmo_pe, T_r)
            rms_pe = jnp.maximum(jnp.sqrt(jnp.mean(lmo_pe ** 2)), 1e-12)
            rms_raw = jnp.maximum(jnp.sqrt(jnp.mean(delta_raw ** 2)), 1e-12)
            delta = delta_raw * (rms_pe / rms_raw)
        elif spec_mode == "bandpass":
            lmo_pe = muon_ns_jax(M_in, schedule=POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01)
            eff_tilt_p = cfg.tilt_power
            if layer_mode == "role_selective":
                eff_tilt_p = jnp.where(is_v, 0.35, jnp.where(is_mlp, 0.20, 0.25))
            T_r = _spectral_tilt_operator(M_in, -lmo_pe, delta=_INV_SQRT_DELTA, tilt_power=eff_tilt_p)
            delta_bp = _apply_right_operator(lmo, T_r)
            # Match RMS to flat orthogonal step so effective LR is strictly centered
            target_rms = jnp.maximum(jnp.sqrt(jnp.mean(lmo_pe ** 2)), 1e-12)
            cur_rms = jnp.maximum(jnp.sqrt(jnp.mean(delta_bp ** 2)), 1e-12)
            delta = delta_bp * (target_rms / cur_rms)
        elif spec_mode == "bandpass_sp":
            # Single-polar Augmented Polar identity: B_fans = 0.5*(X_tail^T M + M^T X_tail) + lam * C_K
            eff_tilt_p = cfg.tilt_power
            if layer_mode == "role_selective":
                eff_tilt_p = jnp.where(is_v, 0.35, jnp.where(is_mlp, 0.20, 0.25))
            transposed = W.shape[0] < W.shape[1]
            M_w = (M_in.T if transposed else M_in).astype(jnp.float32)
            X_w = ((-lmo).T if transposed else (-lmo)).astype(jnp.float32)
            B_fans = 0.5 * (_mxu_mm(X_w.T, M_w) + _mxu_mm(M_w.T, X_w)) + info["lam_used"] * info["C_K"]
            T_r = _tilt_from_B(B_fans, delta=_INV_SQRT_DELTA, tilt_power=eff_tilt_p)
            delta_bp = _apply_right_operator(lmo, T_r)
            target_rms = jnp.maximum(jnp.sqrt(jnp.mean(lmo ** 2)), 1e-12)
            cur_rms = jnp.maximum(jnp.sqrt(jnp.mean(delta_bp ** 2)), 1e-12)
            delta = delta_bp * (target_rms / cur_rms)
        elif spec_mode == "bandpass_s0":
            eff_tilt_p = cfg.tilt_power
            if layer_mode == "role_selective":
                eff_tilt_p = jnp.where(is_v, 0.35, jnp.where(is_mlp, 0.20, 0.25))
            T_r = _spectral_tilt_from_s0(info["S0_hat"], tilt_power=eff_tilt_p)
            delta_bp = _apply_right_operator(lmo, T_r)
            target_rms = math.sqrt(float(r) / float(W.shape[0] * W.shape[1]))
            cur_rms = jnp.maximum(jnp.sqrt(jnp.mean(delta_bp ** 2)), 1e-12)
            delta = delta_bp * (target_rms / cur_rms)
        elif cfg.rms_match:
            rms_fac = jax.lax.rsqrt(jnp.maximum(c_t * (2.0 - c_t), 1e-4))
            delta = lmo * rms_fac
        else:
            delta = lmo

        mu0 = info["mu0"]
        polar_frac = info["polar_trace_frac"]
        denom = info["denom"]
        clipped_step = jnp.abs(info["clipped_step"])
    else:
        raise ValueError(f"Unknown opt_family={opt_family}")

    # Optional post-orthogonalization neuron / gradient-variance normalization (norm-preserving)
    new_v_row = v_row_prev
    new_v_col = v_col_prev
    if (post_norm_mode != "off") and (post_norm_mode != "none" or layer_mode == "role_selective"):
        assert v_row_prev is not None and v_col_prev is not None
        bc2 = 1.0 - (cfg.post_norm_beta2 ** t_next)
        if post_norm_mode == "normuon_row" or (layer_mode == "role_selective" and post_norm_mode == "none"):
            row_sq = jnp.mean(delta * delta, axis=1)
            vr_next = cfg.post_norm_beta2 * v_row_prev + (1.0 - cfg.post_norm_beta2) * row_sq
            vr_hat = vr_next / jnp.maximum(bc2, 1e-8)
            eps_r = 1e-6 * jnp.mean(vr_hat) + 1e-24
            scale_r = jnp.power(vr_hat + eps_r, -cfg.post_norm_pow)[:, None]
            delta_n = delta * scale_r
            # Norm-preserving rescale
            norm_orig = jnp.linalg.norm(delta)
            norm_new = jnp.maximum(jnp.linalg.norm(delta_n), 1e-12)
            delta_normed = delta_n * (norm_orig / norm_new)
            if layer_mode == "role_selective" and post_norm_mode == "none":
                delta = jnp.where(is_mlp, delta_normed, delta)
            else:
                delta = delta_normed
            new_v_row = jnp.where(is_active, vr_next, v_row_prev)
            new_v_col = v_col_prev
        elif post_norm_mode == "grad_rowcol":
            row_sq = jnp.mean(G * G, axis=1)
            col_sq = jnp.mean(G * G, axis=0)
            vr_next = cfg.post_norm_beta2 * v_row_prev + (1.0 - cfg.post_norm_beta2) * row_sq
            vc_next = cfg.post_norm_beta2 * v_col_prev + (1.0 - cfg.post_norm_beta2) * col_sq
            vr_hat = vr_next / jnp.maximum(bc2, 1e-8)
            vc_hat = vc_next / jnp.maximum(bc2, 1e-8)
            eps_r = 1e-4 * jnp.mean(vr_hat) + 1e-24
            eps_c = 1e-4 * jnp.mean(vc_hat) + 1e-24
            scale_rc = jnp.power(vr_hat + eps_r, -0.5 * cfg.post_norm_pow)[:, None] * jnp.power(vc_hat + eps_c, -0.5 * cfg.post_norm_pow)[None, :]
            delta_n = delta * scale_rc
            norm_orig = jnp.linalg.norm(delta)
            norm_new = jnp.maximum(jnp.linalg.norm(delta_n), 1e-12)
            delta = delta_n * (norm_orig / norm_new)
            new_v_row = jnp.where(is_active, vr_next, v_row_prev)
            new_v_col = jnp.where(is_active, vc_next, v_col_prev)

    # Role-selective LR scaling
    role_lr_mult = jnp.asarray(1.0, dtype=jnp.float32)
    if layer_mode in ("role_selective", "lr_only"):
        role_lr_mult = jnp.where(is_qk, 0.85, jnp.where(is_v, 0.80, jnp.where(is_o, 0.95, jnp.where(is_mlp, 1.15, 1.0))))

    eff_lr = lr_arr * mup_scale_arr * role_lr_mult

    # Weight decay (L2 vs energy-matched Schatten-1 / nuclear WD)
    if cfg.wd_mode == "l2":
        W_decayed = (1.0 - lr_arr * cfg.wd) * W
    else:
        P_w = -muon_ns_jax(W, schedule=POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01)
        nuc_w = jnp.maximum(jnp.sum(W * P_w), 1e-8)
        frob_sq_w = jnp.sum(W * W)
        swd_term = (cfg.wd * (frob_sq_w / nuc_w)) * P_w
        mix = 1.0 if cfg.wd_mode == "spectral_pure" else cfg.swd_mix
        decay_term = (1.0 - mix) * (cfg.wd * W) + mix * swd_term
        W_decayed = W - lr_arr * decay_term

    W_next = jnp.where(is_active, W_decayed + eff_lr * delta, W)
    M_next = jnp.where(is_active, M_cur, m_prev)
    upd_rms = jnp.where(is_active, jnp.sqrt(jnp.mean((eff_lr * delta) ** 2)), 0.0)
    w_rms = jnp.where(is_active, jnp.sqrt(jnp.mean(W_next ** 2)), 0.0)

    next_state: dict[str, jax.Array] = {
        "m": M_next,
        "tilde_lam": new_tilde,
        "rho_bar": new_rho,
    }
    if new_v_row is not None and new_v_col is not None:
        next_state["v_row"] = new_v_row
        next_state["v_col"] = new_v_col
    if new_v_mat is not None:
        next_state["v_mat"] = new_v_mat

    diag = {
        "c_t": jnp.where(is_active, c_t, 0.0),
        "rho_bar": jnp.where(is_active, new_rho, 0.0),
        "tilde_lam": jnp.where(is_active, new_tilde, 0.0),
        "mu0": jnp.where(is_active, mu0, 0.0),
        "polar_frac": jnp.where(is_active, polar_frac, 0.0),
        "denom": jnp.where(is_active, denom, 1e9),
        "clipped_step": jnp.where(is_active, clipped_step, 0.0),
        "upd_rms": upd_rms,
        "w_rms": w_rms,
        "active": is_active.astype(jnp.float32),
    }
    return W_next, next_state, diag


def sagion_update(
    W: jax.Array,
    G: jax.Array,
    state: dict[str, jax.Array],
    lr: float | jax.Array,
    cfg: OptimizerConfig | None = None,
    mup_scale: float | jax.Array = 1.0,
    role_id: int | jax.Array = 0,
    step: int | jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array], dict[str, jax.Array]]:
    """Single-matrix update step for 2D weights using SAGION / SAGION+ / Sagitta-LMO / Muon.

    Args:
        W: 2D weight matrix of shape `(d_out, d_in)` (or `(m, n)`).
        G: 2D gradient matrix of identical shape to `W`.
        state: State dict returned by `init_sagion_state(W.shape, cfg)`.
        lr: Scalar step size (or scheduled LR).
        cfg: `OptimizerConfig` (defaults to `SAGION()` if `None`).
        mup_scale: Rectangular scaling multiplier (`1.0` default, or `sqrt(d_out / d_in)`).
        role_id: Matrix role for `SAGION+` (`0/1=Q/K, 2=V, 3=O, 4..6=MLP, -1=neutral`).
        step: Optional explicit integer step; defaults to `state.get("step", 0)`.

    Returns:
        `(W_next, next_state, diag)` where `next_state` increments `"step"`.
    """
    if cfg is None:
        cfg = SAGION()
    step_val = state.get("step", jnp.asarray(0, dtype=jnp.int32)) if step is None else step
    step_arr = jnp.asarray(step_val, dtype=jnp.int32)
    W_next, next_state, diag = _single_matrix_update(
        W=jnp.asarray(W),
        G=jnp.asarray(G),
        m_prev=state["m"],
        tilde_lam_prev=state["tilde_lam"],
        rho_bar_prev=state["rho_bar"],
        v_row_prev=state.get("v_row"),
        v_col_prev=state.get("v_col"),
        v_mat_prev=state.get("v_mat"),
        mup_scale=jnp.asarray(mup_scale, dtype=jnp.float32),
        role_id=jnp.asarray(role_id, dtype=jnp.int32),
        lr_t=jnp.asarray(lr, dtype=jnp.float32),
        step=step_arr,
        cfg=cfg,
    )
    next_state["step"] = step_arr + 1
    return W_next, next_state, diag


def matrix_shard_step(
    W_shard: jax.Array,       # [k_local, m, r]
    G_shard: jax.Array,       # [k_local, m, r]
    state_shard: dict[str, jax.Array],
    scale_shard: jax.Array,   # [k_local]
    lr_t: jax.Array,
    step: jax.Array,
    cfg: OptimizerConfig,
    role_shard: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array], dict[str, jax.Array]]:
    k_local = W_shard.shape[0]
    if role_shard is None:
        role_shard = jnp.zeros((k_local,), dtype=jnp.int32)
    v_row = state_shard.get("v_row")
    v_col = state_shard.get("v_col")
    v_mat = state_shard.get("v_mat")
    W_n, next_st, diag = jax.vmap(
        lambda w, g, mp, tl, rb, vr, vc, vm, sc, rl: _single_matrix_update(
            w, g, mp, tl, rb, vr, vc, vm, sc, rl, lr_t, step, cfg
        )
    )(
        W_shard,
        G_shard,
        state_shard["m"],
        state_shard["tilde_lam"],
        state_shard["rho_bar"],
        v_row,
        v_col,
        v_mat,
        scale_shard,
        role_shard,
    )
    return W_n, next_st, diag


def aux_adamw_step(
    aux_params: dict[str, Any],
    aux_grads: dict[str, Any],
    aux_state: dict[str, Any],
    aux_lr_t: jax.Array,
    step: jax.Array,
    cfg: OptimizerConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t_next = step.astype(jnp.float32) + 1.0
    bc1 = 1.0 - (cfg.aux_beta1 ** t_next)
    bc2 = 1.0 - (cfg.aux_beta2 ** t_next)

    new_params, new_m, new_v = {}, {}, {}
    for name, w in aux_params.items():
        g = aux_grads[name].astype(jnp.float32)
        m = cfg.aux_beta1 * aux_state["m"][name] + (1.0 - cfg.aux_beta1) * g
        v = cfg.aux_beta2 * aux_state["v"][name] + (1.0 - cfg.aux_beta2) * (g * g)
        m_hat = m / bc1
        v_hat = v / bc2
        wd = cfg.aux_wd_2d if w.ndim >= 2 else cfg.aux_wd_1d
        w_next = w * (1.0 - aux_lr_t * wd) - aux_lr_t * m_hat / (jnp.sqrt(v_hat) + cfg.aux_eps)
        new_params[name] = w_next
        new_m[name] = m
        new_v[name] = v
    return new_params, {"m": new_m, "v": new_v}


__all__ = [
    "OptimizerConfig",
    "SAGION",
    "SAGIONPlus",
    "SagittaLMO",
    "MuonPE5",
    "NorMuonPE5",
    "sagion_config",
    "sagion_plus_config",
    "sagitta_lmo_config",
    "fans_jax",
    "lr_schedule_factor",
    "pack_matrix_groups",
    "unpack_matrix_groups",
    "build_mup_scales",
    "build_role_ids",
    "init_matrix_group_state",
    "init_sagion_state",
    "sagion_update",
    "matrix_shard_step",
    "init_aux_state",
    "aux_adamw_step",
    "make_bf16_safe_minimax_schedule",
    "muon_ns_jax",
]
