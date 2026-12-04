"""Modern ~125M Llama-style Transformer in JAX with Pallas TPU SplashAttention.

Architecture:
  - 32,000-vocab Llama-2 BPE embeddings & untied LM head (fp32 master weights, bf16 compute)
  - 12 Transformer layers, d_model=768, n_heads=6 MHA, head_dim=128 (native TPU v4 128-lane VREG)
  - Pre-RMSNorm, per-head QK-Norm, RoPE (theta=10000), SwiGLU MLP (d_ff=2048)
  - Pallas TPU SplashAttention (CausalMask) with exact fp32 dense causal reference toggle
  - Clean separation of 2D hidden layer matrices (attn/mlp) vs non-hidden (embed/lm_head/1D norms)
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import splash_attention as sa


@dataclasses.dataclass(frozen=True)
class LlamaConfig:
    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 6
    head_dim: int = 128
    d_ff: int = 2048
    seq_len: int = 2048
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    use_qk_norm: bool = True
    use_splash_attn: bool = True
    splash_block_q: int = 512
    splash_block_kv: int = 512
    splash_block_kv_compute: int = 128
    use_fused_bwd_kernel: bool = False

    def __post_init__(self):
        assert self.n_heads * self.head_dim == self.d_model
        assert self.d_model % 128 == 0 and self.d_ff % 128 == 0


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6, out_dtype: jnp.dtype = jnp.bfloat16) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * weight.astype(jnp.float32)).astype(out_dtype)


def precompute_rope_freqs(seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim)))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.einsum("t,d->td", pos, inv_freq)  # [T, D/2]
    cos = jnp.cos(freqs)[None, :, None, :]  # [1, T, 1, D/2]
    sin = jnp.sin(freqs)[None, :, None, :]
    return cos, sin


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    # x: [B, T, H, D]
    x_f32 = x.astype(jnp.float32)
    x1, x2 = jnp.split(x_f32, 2, axis=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return jnp.concatenate([y1, y2], axis=-1).astype(x.dtype)


def init_llama_params(cfg: LlamaConfig, seed: int = 42) -> dict[str, Any]:
    """
    Initialize 125M Llama parameters in fp32, separated into:
      - 'aux': embed_tokens, lm_head, 1D RMSNorm scales
      - 'attn_mats': (n_layers, 4, d_model, d_model) for [wq, wk, wv, wo] stored as (d_out, d_in)
      - 'mlp_mats':  (n_layers, 3, d_ff, d_model)    for [w_gate, w_up, w_down^T]
        Note: w_gate, w_up map d_model -> d_ff (applied as x @ w.T), while w_down maps d_ff -> d_model
        (stored as (d_ff, d_model) = (d_in, d_out) and applied as h @ w).
    """
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 12)

    std_base = 0.02
    std_resid = 0.02 / math.sqrt(2.0 * cfg.n_layers)

    embed_tokens = jax.random.normal(keys[0], (cfg.vocab_size, cfg.d_model), dtype=jnp.float32) * std_base
    lm_head = jax.random.normal(keys[1], (cfg.d_model, cfg.vocab_size), dtype=jnp.float32) * (0.5 / math.sqrt(cfg.d_model))

    wq = jax.random.normal(keys[2], (cfg.n_layers, cfg.d_model, cfg.d_model), dtype=jnp.float32) * std_base
    wk = jax.random.normal(keys[3], (cfg.n_layers, cfg.d_model, cfg.d_model), dtype=jnp.float32) * std_base
    wv = jax.random.normal(keys[4], (cfg.n_layers, cfg.d_model, cfg.d_model), dtype=jnp.float32) * std_base
    wo = jax.random.normal(keys[5], (cfg.n_layers, cfg.d_model, cfg.d_model), dtype=jnp.float32) * std_resid

    w_gate = jax.random.normal(keys[6], (cfg.n_layers, cfg.d_ff, cfg.d_model), dtype=jnp.float32) * std_base
    w_up = jax.random.normal(keys[7], (cfg.n_layers, cfg.d_ff, cfg.d_model), dtype=jnp.float32) * std_base
    w_down = jax.random.normal(keys[8], (cfg.n_layers, cfg.d_ff, cfg.d_model), dtype=jnp.float32) * std_resid

    attn_mats = jnp.stack([wq, wk, wv, wo], axis=1)        # [L, 4, 768, 768]
    mlp_mats = jnp.stack([w_gate, w_up, w_down], axis=1)   # [L, 3, 2048, 768]

    aux = {
        "embed_tokens": embed_tokens,
        "lm_head": lm_head,
        "final_norm": jnp.ones((cfg.d_model,), dtype=jnp.float32),
        "attn_norm": jnp.ones((cfg.n_layers, cfg.d_model), dtype=jnp.float32),
        "ffn_norm": jnp.ones((cfg.n_layers, cfg.d_model), dtype=jnp.float32),
        "q_norm": jnp.ones((cfg.n_layers, cfg.head_dim), dtype=jnp.float32),
        "k_norm": jnp.ones((cfg.n_layers, cfg.head_dim), dtype=jnp.float32),
    }
    return {"aux": aux, "attn_mats": attn_mats, "mlp_mats": mlp_mats}


def count_params(params: dict[str, Any]) -> dict[str, int]:
    total = int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
    matrix = int(params["attn_mats"].size + params["mlp_mats"].size)
    embed = int(params["aux"]["embed_tokens"].size + params["aux"]["lm_head"].size)
    norms = total - matrix - embed
    return {"total": total, "matrix_hidden": matrix, "embed_and_head": embed, "norms_1d": norms}


def theoretical_flops_per_token(cfg: LlamaConfig) -> dict[str, float]:
    """Exact forward+backward FLOPs per token (matmul 6*N_active + causal attn 6*L*D*T)."""
    attn_proj = 4 * cfg.d_model * cfg.d_model
    mlp_proj = 3 * cfg.d_model * cfg.d_ff
    non_emb_mat = cfg.n_layers * (attn_proj + mlp_proj)
    head_mat = cfg.d_model * cfg.vocab_size
    dense_fb_per_tok = 6.0 * float(non_emb_mat + head_mat)
    # Causal attention does half of full 2*T^2*d forward (plus 2.5x backward -> ~5-6*L*d*T)
    causal_attn_fb_per_tok = 6.0 * float(cfg.n_layers * cfg.d_model * cfg.seq_len)
    total_fb_per_tok = dense_fb_per_tok + causal_attn_fb_per_tok
    chinchilla_6n = 6.0 * float(non_emb_mat + 2 * head_mat)
    return {
        "dense_plus_causal_attn_per_tok": total_fb_per_tok,
        "chinchilla_6n_total_per_tok": chinchilla_6n,
    }


def make_splash_kernel(cfg: LlamaConfig):
    mask = sa.MultiHeadMask(masks=[sa.CausalMask(shape=(cfg.seq_len, cfg.seq_len)) for _ in range(cfg.n_heads)])
    bs = sa.BlockSizes(
        block_q=min(cfg.seq_len, cfg.splash_block_q),
        block_kv=min(cfg.seq_len, cfg.splash_block_kv),
        block_kv_compute=min(cfg.seq_len, cfg.splash_block_kv_compute),
        block_q_dkv=min(cfg.seq_len, cfg.splash_block_q),
        block_kv_dkv=min(cfg.seq_len, cfg.splash_block_kv),
        block_kv_dkv_compute=min(cfg.seq_len, cfg.splash_block_kv_compute),
        block_q_dq=min(cfg.seq_len, cfg.splash_block_q),
        block_kv_dq=min(cfg.seq_len, cfg.splash_block_kv),
        use_fused_bwd_kernel=cfg.use_fused_bwd_kernel,
    )
    return sa.make_splash_mha_single_device(mask=mask, block_sizes=bs)


def llama_forward_logits(
    params: dict[str, Any],
    tokens_in: jax.Array,   # [B, T] int32/uint16
    cfg: LlamaConfig,
    splash_kernel: Any | None = None,
) -> jax.Array:
    """Compute next-token logits [B, T, vocab_size] in fp32."""
    aux = params["aux"]
    attn_mats = params["attn_mats"]  # [L, 4, d, d]
    mlp_mats = params["mlp_mats"]    # [L, 3, d_ff, d]

    B, T = tokens_in.shape
    H, D = cfg.n_heads, cfg.head_dim
    sm_scale = 1.0 / math.sqrt(float(D))
    cos, sin = precompute_rope_freqs(T, D, cfg.rope_theta)

    if cfg.use_splash_attn and splash_kernel is None:
        splash_kernel = make_splash_kernel(cfg)

    x = aux["embed_tokens"][tokens_in.astype(jnp.int32)]  # [B, T, d] fp32

    layer_xs = (
        attn_mats,
        mlp_mats,
        aux["attn_norm"],
        aux["ffn_norm"],
        aux["q_norm"],
        aux["k_norm"],
    )

    def block_fn(x_cur: jax.Array, layer_data):
        a_m, m_m, a_norm, f_norm, qn, kn = layer_data
        wq, wk, wv, wo = a_m[0].astype(jnp.bfloat16), a_m[1].astype(jnp.bfloat16), a_m[2].astype(jnp.bfloat16), a_m[3].astype(jnp.bfloat16)
        wg, wu, wd = m_m[0].astype(jnp.bfloat16), m_m[1].astype(jnp.bfloat16), m_m[2].astype(jnp.bfloat16)

        h = rms_norm(x_cur, a_norm, cfg.rms_eps, out_dtype=jnp.bfloat16)
        q = jnp.matmul(h, wq.T, preferred_element_type=jnp.float32).reshape(B, T, H, D).astype(jnp.bfloat16)
        k = jnp.matmul(h, wk.T, preferred_element_type=jnp.float32).reshape(B, T, H, D).astype(jnp.bfloat16)
        v = jnp.matmul(h, wv.T, preferred_element_type=jnp.float32).reshape(B, T, H, D).astype(jnp.bfloat16)

        if cfg.use_qk_norm:
            q = rms_norm(q, qn, cfg.rms_eps, out_dtype=jnp.bfloat16)
            k = rms_norm(k, kn, cfg.rms_eps, out_dtype=jnp.bfloat16)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        q_h = jnp.transpose(q, (0, 2, 1, 3))  # [B, H, T, D]
        k_h = jnp.transpose(k, (0, 2, 1, 3))
        v_h = jnp.transpose(v, (0, 2, 1, 3))

        if cfg.use_splash_attn:
            q_scaled = (q_h.astype(jnp.float32) * sm_scale).astype(jnp.bfloat16)
            attn_out = jax.vmap(lambda qi, ki, vi: splash_kernel(qi, ki, vi))(q_scaled, k_h, v_h)
        else:
            logits = jnp.einsum("bhtd,bhsd->bhts", q_h.astype(jnp.float32), k_h.astype(jnp.float32)) * sm_scale
            mask = jnp.tril(jnp.ones((T, T), dtype=bool))
            logits = jnp.where(mask[None, None, :, :], logits, -1e9)
            probs = jax.nn.softmax(logits, axis=-1)
            attn_out = jnp.einsum("bhts,bhsd->bhtd", probs, v_h.astype(jnp.float32)).astype(jnp.bfloat16)

        attn_flat = jnp.transpose(attn_out, (0, 2, 1, 3)).reshape(B, T, cfg.d_model)
        o_proj = jnp.matmul(attn_flat, wo.T, preferred_element_type=jnp.float32)
        x_mid = x_cur + o_proj

        h2 = rms_norm(x_mid, f_norm, cfg.rms_eps, out_dtype=jnp.bfloat16)
        gate_lin = jnp.matmul(h2, wg.T, preferred_element_type=jnp.float32)
        up_lin = jnp.matmul(h2, wu.T, preferred_element_type=jnp.float32)
        ff_act = (jax.nn.silu(gate_lin) * up_lin).astype(jnp.bfloat16)
        ff_out = jnp.matmul(ff_act, wd, preferred_element_type=jnp.float32)
        return x_mid + ff_out, None

    x_final, _ = jax.lax.scan(block_fn, x, layer_xs)
    x_normed = rms_norm(x_final, aux["final_norm"], cfg.rms_eps, out_dtype=jnp.bfloat16)
    return jnp.matmul(x_normed, aux["lm_head"].astype(jnp.bfloat16), preferred_element_type=jnp.float32)


def llama_forward_loss(
    params: dict[str, Any],
    tokens_in: jax.Array,   # [B, T] int32/uint16
    targets: jax.Array,     # [B, T] int32/uint16
    cfg: LlamaConfig,
    splash_kernel: Any | None = None,
) -> jax.Array:
    """Compute mean cross-entropy loss in fp32 over [B, T]."""
    logits = llama_forward_logits(params, tokens_in, cfg, splash_kernel=splash_kernel)
    m = jnp.max(logits, axis=-1)
    lse = m + jnp.log(jnp.sum(jnp.exp(logits - m[..., None]), axis=-1))
    tgt_logits = jnp.take_along_axis(logits, targets.astype(jnp.int32)[..., None], axis=-1)[..., 0]
    return jnp.mean(lse - tgt_logits)
