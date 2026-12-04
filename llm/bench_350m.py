"""Quick 32-TPU micro-benchmark for 350M Llama architecture & batch size MFU (SAGION / SAGION+ / Sagitta-LMO / Muon)."""

from __future__ import annotations

import argparse
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from llm.model import LlamaConfig, count_params, init_llama_params, theoretical_flops_per_token
from llm.optimizers import (
    MuonPE5,
    NorMuonPE5,
    SAGION,
    SAGIONPlus,
    SagittaLMO,
    build_mup_scales,
    build_role_ids,
    init_aux_state,
    init_matrix_group_state,
    pack_matrix_groups,
)
from llm.train import _build_train_and_eval_fns


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--d-model", type=int, default=1024)
    p.add_argument("--n-layers", type=int, default=24)
    p.add_argument("--n-heads", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--d-ff", type=int, default=2688)
    p.add_argument("--batch-per-chip", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument(
        "--optimizer",
        default=None,
        choices=["sagion", "sagion+", "sagitta-lmo", "muon", "normuon"],
        help="High-level optimizer preset (defaults to --opt-type if omitted).",
    )
    p.add_argument(
        "--opt-type",
        default="sagion",
        choices=["muon", "normuon", "sagion", "sagion+", "sagion_plus", "sagitta-lmo", "sagitta_lmo"],
    )
    args = p.parse_args()

    jax.distributed.initialize()
    pid = jax.process_index()
    n_global = jax.device_count()
    n_local = jax.local_device_count()
    mesh = Mesh(np.array(jax.devices()), ("dp",))
    rep_sharding = NamedSharding(mesh, P())
    dp_sharding = NamedSharding(mesh, P("dp"))

    mcfg = LlamaConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        head_dim=args.head_dim,
        d_ff=args.d_ff,
        seq_len=args.seq_len,
        use_splash_attn=True,
    )
    opt_choice = (args.optimizer or args.opt_type).strip().lower().replace("_", "-")
    preset_fn = {
        "sagion": SAGION,
        "sagion+": SAGIONPlus,
        "sagion-plus": SAGIONPlus,
        "sagitta-lmo": SagittaLMO,
        "muon": MuonPE5,
        "normuon": NorMuonPE5,
    }[opt_choice]
    ocfg = preset_fn(
        lr=0.015,
        wd=0.05,
        warmup_steps=100,
        total_steps=19000,
    )

    init_p = init_llama_params(mcfg, seed=42)
    pcounts = count_params(init_p)
    flops = theoretical_flops_per_token(mcfg)
    a_pad, m_pad = pack_matrix_groups(init_p["attn_mats"], init_p["mlp_mats"])
    a_sc, m_sc = build_mup_scales(mcfg.n_layers, mcfg.d_model, mcfg.d_ff)
    a_rl, m_rl = build_role_ids(mcfg.n_layers)

    dev_list = list(mesh.devices.flat)
    k_a = a_pad.shape[0] // n_global
    k_m = m_pad.shape[0] // n_global
    aux_params = jax.tree_util.tree_map(lambda x: jax.device_put(x, rep_sharding), init_p["aux"])
    aux_state = jax.tree_util.tree_map(lambda x: jax.device_put(x, rep_sharding), init_aux_state(init_p["aux"]))

    def _shard_arr(arr, k_loc):
        loc = np.concatenate([np.asarray(arr[i * k_loc : (i + 1) * k_loc]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
        return jax.make_array_from_process_local_data(dp_sharding, loc)

    attn_shard = _shard_arr(a_pad, k_a)
    mlp_shard = _shard_arr(m_pad, k_m)
    attn_scales = _shard_arr(a_sc, k_a)
    mlp_scales = _shard_arr(m_sc, k_m)
    attn_roles = _shard_arr(a_rl, k_a)
    mlp_roles = _shard_arr(m_rl, k_m)

    init_a_st = init_matrix_group_state(a_pad.shape[0], mcfg.d_model, mcfg.d_model, ocfg)
    init_m_st = init_matrix_group_state(m_pad.shape[0], mcfg.d_model, mcfg.d_ff, ocfg)
    attn_state = {k: _shard_arr(v, k_a) for k, v in init_a_st.items()}
    mlp_state = {k: _shard_arr(v, k_m) for k, v in init_m_st.items()}

    train_step, _ = _build_train_and_eval_fns(mesh, mcfg, ocfg)
    bx = jax.make_array_from_process_local_data(dp_sharding, np.ones((n_local * args.batch_per_chip, args.seq_len), dtype=np.int32))
    by = jax.make_array_from_process_local_data(dp_sharding, np.ones((n_local * args.batch_per_chip, args.seq_len), dtype=np.int32))

    # Compile + warmup 2 steps
    t_c = time.perf_counter()
    for s in range(2):
        step_arr = jax.device_put(np.array([s], dtype=np.int32), rep_sharding)
        aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, m = train_step(
            aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, attn_scales, mlp_scales, attn_roles, mlp_roles, bx, by, step_arr
        )
    _ = float(jax.device_get(m["loss"]))
    compile_s = time.perf_counter() - t_c

    t0 = time.perf_counter()
    for s in range(2, 2 + args.steps):
        step_arr = jax.device_put(np.array([s], dtype=np.int32), rep_sharding)
        aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, m = train_step(
            aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, attn_scales, mlp_scales, attn_roles, mlp_roles, bx, by, step_arr
        )
    loss_val = float(jax.device_get(m["loss"]))
    wall = time.perf_counter() - t0

    tok_per_step = n_global * args.batch_per_chip * args.seq_len
    ms_step = (wall * 1000.0) / args.steps
    tok_s = (args.steps * tok_per_step) / wall
    mfu = 100.0 * (flops["dense_plus_causal_attn_per_tok"] * tok_s) / (32.0 * 275e12)

    if pid == 0:
        print(
            f"[BENCH 350M] d={args.d_model} L={args.n_layers} H={args.n_heads} D={args.head_dim} "
            f"d_ff={args.d_ff} bpc={args.batch_per_chip} opt={opt_choice} | "
            f"params={pcounts['total']:,} (hidden={pcounts['matrix_hidden']:,}) | "
            f"compile={compile_s:.1f}s ms/step={ms_step:.2f}ms tok/s={tok_s/1e6:.2f}M MFU={mfu:.2f}% loss={loss_val:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
