"""Distributed XLA-compiled Muon, SAGION (FANS + Algorithm 2), and Auxiliary AdamW.

Designed for 32-chip ZeRO-1 matrix-optimizer sharding via shard_map:
  - 48 attention matrices (768, 768) padded to 64 -> 2 per TPU chip
  - 36 MLP matrices (2048, 768) padded to 64 -> 2 per TPU chip
  - Zero redundant LMO computation across the 32 chips; identical reduce-scatter +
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


def _mxu_mm(A: jax.Array, B: jax.Array) -> jax.Array:
    return jnp.matmul(A.astype(jnp.bfloat16), B.astype(jnp.bfloat16), preferred_element_type=jnp.float32)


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

    S0 = _mxu_mm(G_n.T, G_n)
    S2 = _mxu_mm(S0, S0)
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

    X = (G_n / alpha_n).astype(jnp.bfloat16)
    I_r = jnp.eye(r, dtype=jnp.float32)

    # Step k = 0 reusing cached S0, S2
    a0, b0, c0 = sched_arr[0, 0], sched_arr[0, 1], sched_arr[0, 2]
    M0 = inv_a2 * S0 + mu0_2 * I_r
    M0_sq = inv_a4 * S2 + (2.0 * mu0_2 * inv_a2) * S0 + mu0_4 * I_r
    P = a0 * I_r + b0 * M0 + c0 * M0_sq
    X = _mxu_mm(X, P).astype(jnp.bfloat16)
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
    }


@dataclasses.dataclass(frozen=True)
class OptimizerConfig:
    opt_type: str = "muon"  # "muon" or "sagion"
    lr: float = 0.015
    wd: float = 0.02
    momentum_beta: float = 0.95
    use_nesterov: bool = True
    grad_clip: float = 1.0

    # Muon options
    muon_poly: str = "polar_express_5"  # "polar_express_5" or "jordan_5"

    # SAGION options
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


def lr_schedule_factor(step: jax.Array, cfg: OptimizerConfig) -> jax.Array:
    s = step.astype(jnp.float32)
    w = float(max(cfg.warmup_steps, 1))
    T = float(max(cfg.total_steps, cfg.warmup_steps + 1))
    warmup_fac = (s + 1.0) / w
    progress = jnp.clip((s - w) / max(T - w, 1.0), 0.0, 1.0)
    cosine_fac = cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + jnp.cos(math.pi * progress))
    return jnp.where(s < w, warmup_fac, cosine_fac)


def pack_matrix_groups(attn_mats: jax.Array, mlp_mats: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Flatten [12, 4, 768, 768] -> [64, 768, 768] and [12, 3, 2048, 768] -> [64, 2048, 768]."""
    _, _, d_a, _ = attn_mats.shape
    _, _, m_m, n_m = mlp_mats.shape
    a_flat = attn_mats.reshape(-1, d_a, d_a)
    m_flat = mlp_mats.reshape(-1, m_m, n_m)
    a_pad = jnp.pad(a_flat, ((0, 64 - a_flat.shape[0]), (0, 0), (0, 0)))
    m_pad = jnp.pad(m_flat, ((0, 64 - m_flat.shape[0]), (0, 0), (0, 0)))
    return a_pad, m_pad


def unpack_matrix_groups(a_pad: jax.Array, m_pad: jax.Array, n_layers: int = 12) -> tuple[jax.Array, jax.Array]:
    a_flat = a_pad[: n_layers * 4].reshape(n_layers, 4, a_pad.shape[1], a_pad.shape[2])
    m_flat = m_pad[: n_layers * 3].reshape(n_layers, 3, m_pad.shape[1], m_pad.shape[2])
    return a_flat, m_flat


def build_mup_scales(n_layers: int = 12, d_model: int = 768, d_ff: int = 2048) -> tuple[jax.Array, jax.Array]:
    """Per-matrix muP rectangular scaling sqrt(d_out / d_in), zeroed on padding slots."""
    a_scales = jnp.zeros((64,), dtype=jnp.float32).at[: n_layers * 4].set(1.0)

    # mlp_mats order per layer: [w_gate (d_in=768, d_out=2048), w_up (768->2048), w_down (2048->768)]
    s_up = math.sqrt(float(d_ff) / float(d_model))
    s_dn = math.sqrt(float(d_model) / float(d_ff))
    per_layer = jnp.array([s_up, s_up, s_dn], dtype=jnp.float32)
    m_real = jnp.tile(per_layer, n_layers)  # (36,)
    m_scales = jnp.zeros((64,), dtype=jnp.float32).at[: n_layers * 3].set(m_real)
    return a_scales, m_scales


def init_matrix_group_state(n_mats: int, r: int, m_shape: int, cfg: OptimizerConfig) -> dict[str, jax.Array]:
    c0 = cfg.c_max if cfg.c_schedule_mode == "late_anneal" else 0.5 * (cfg.c_min + cfg.c_max)
    kap0 = c0 * float(r)
    beta0 = math.sqrt(max(kap0 * (2.0 - c0), 1e-8))
    return {
        "m": jnp.zeros((n_mats, m_shape, r), dtype=jnp.float32),
        "tilde_lam": jnp.full((n_mats,), 1.0 / beta0, dtype=jnp.float32),
        "rho_bar": jnp.full((n_mats,), cfg.rho_half, dtype=jnp.float32),
    }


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


def _single_matrix_update(
    W: jax.Array,
    G: jax.Array,
    m_prev: jax.Array,
    tilde_lam_prev: jax.Array,
    rho_bar_prev: jax.Array,
    mup_scale: jax.Array,
    lr_t: jax.Array,
    step: jax.Array,
    cfg: OptimizerConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    r = min(W.shape)
    alpha = 1.0 - cfg.momentum_beta
    M_cur = cfg.momentum_beta * m_prev + alpha * G
    M_lmo = (alpha * G + cfg.momentum_beta * M_cur) if cfg.use_nesterov else M_cur

    is_active = mup_scale > 0.0

    if cfg.opt_type == "muon":
        sched: Sequence[tuple[float, float, float]] = (
            POLAR_EXPRESS_5_OFFICIAL if cfg.muon_poly == "polar_express_5" else (JORDAN_MUON_5,) * 5
        )
        frob_safety = 1.01 if cfg.muon_poly == "polar_express_5" else 1.0
        lmo = muon_ns_jax(M_lmo, schedule=sched, frob_safety=frob_safety)
        delta = lmo
        new_tilde = tilde_lam_prev
        new_rho = rho_bar_prev
        c_t = jnp.asarray(1.0, dtype=jnp.float32)
        mu0 = jnp.asarray(0.0, dtype=jnp.float32)
        polar_frac = jnp.asarray(1.0, dtype=jnp.float32)
        denom = jnp.asarray(1.0, dtype=jnp.float32)
        clipped_step = jnp.asarray(0.0, dtype=jnp.float32)
    elif cfg.opt_type == "sagion":
        # Signed gradient-momentum coherence before updating M_t (Theorem 12)
        g_f = jnp.linalg.norm(G)
        mp_f = jnp.linalg.norm(m_prev)
        dot_gm = jnp.sum(G * m_prev)
        rho_inst = jnp.where(
            step > 0,
            jnp.clip(dot_gm / jnp.maximum(g_f * mp_f, 1e-12), -1.0, 1.0),
            jnp.asarray(cfg.rho_half, dtype=jnp.float32),
        )
        rho_bar = 0.95 * rho_bar_prev + 0.05 * rho_inst
        if cfg.c_schedule_mode == "late_anneal":
            start_s = cfg.c_anneal_start_frac * float(max(cfg.total_steps, 1))
            span_s = max((1.0 - cfg.c_anneal_start_frac) * float(max(cfg.total_steps, 1)), 1.0)
            frac = jnp.clip((step.astype(jnp.float32) - start_s) / span_s, 0.0, 1.0)
            c_t = cfg.c_min + (cfg.c_max - cfg.c_min) * 0.5 * (1.0 + jnp.cos(math.pi * frac))
        elif cfg.c_schedule_mode == "fixed" or abs(cfg.c_max - cfg.c_min) < 1e-8:
            c_t = jnp.asarray(cfg.c_min, dtype=jnp.float32)
        else:
            pos_rho = jnp.maximum(rho_bar, 0.0)
            z_t = pos_rho / (pos_rho + cfg.rho_half)
            c_t = cfg.c_min + (cfg.c_max - cfg.c_min) * z_t
        kap_t = c_t * float(r)

        m_frob = jnp.linalg.norm(M_lmo)
        lam_t = tilde_lam_prev * jnp.maximum(m_frob, 1e-12)
        sched_override = _resolve_sagion_schedule(cfg)
        lmo, lam_next, info = fans_jax(
            M_lmo,
            lam_t,
            kappa=kap_t,
            K=cfg.K,
            safety_s8=cfg.safety_s8,
            use_adaptive_poly=cfg.use_adaptive_poly,
            sched_override=sched_override,
        )
        new_tilde = jnp.where(m_frob > 1e-12, lam_next / jnp.maximum(m_frob, 1e-12), tilde_lam_prev)
        new_rho = rho_bar
        if cfg.rms_match:
            rms_fac = jax.lax.rsqrt(jnp.maximum(c_t * (2.0 - c_t), 1e-4))
            delta = lmo * rms_fac
        else:
            delta = lmo
        mu0 = info["mu0"]
        polar_frac = info["polar_trace_frac"]
        denom = info["denom"]
        clipped_step = jnp.abs(info["clipped_step"])
    else:
        raise ValueError(f"Unknown opt_type={cfg.opt_type}")

    eff_lr = lr_t * mup_scale
    W_next = jnp.where(
        is_active,
        (1.0 - lr_t * cfg.wd) * W + eff_lr * delta,
        W,
    )
    M_next = jnp.where(is_active, M_cur, m_prev)
    upd_rms = jnp.where(is_active, jnp.sqrt(jnp.mean((eff_lr * delta) ** 2)), 0.0)
    w_rms = jnp.where(is_active, jnp.sqrt(jnp.mean(W_next ** 2)), 0.0)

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
    return W_next, M_next, new_tilde, new_rho, diag


def matrix_shard_step(
    W_shard: jax.Array,       # [k_local, m, r]
    G_shard: jax.Array,       # [k_local, m, r]
    state_shard: dict[str, jax.Array],
    scale_shard: jax.Array,   # [k_local]
    lr_t: jax.Array,
    step: jax.Array,
    cfg: OptimizerConfig,
) -> tuple[jax.Array, dict[str, jax.Array], dict[str, jax.Array]]:
    W_n, M_n, tl_n, rb_n, diag = jax.vmap(
        lambda w, g, mp, tl, rb, sc: _single_matrix_update(w, g, mp, tl, rb, sc, lr_t, step, cfg)
    )(W_shard, G_shard, state_shard["m"], state_shard["tilde_lam"], state_shard["rho_bar"], scale_shard)
    return W_n, {"m": M_n, "tilde_lam": tl_n, "rho_bar": rb_n}, diag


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
