"""Distributed 32-TPU v4-64 training harness for Llama pretraining (SAGION, SAGION+, Sagitta-LMO, Muon)."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from llm.eval_zeroshot_tpu import evaluate_cache_on_32tpu
from llm.model import (
    LlamaConfig,
    count_params,
    init_llama_params,
    llama_forward_loss,
    make_splash_kernel,
    theoretical_flops_per_token,
)
from llm.optimizers import (
    MuonPE5,
    NorMuonPE5,
    OptimizerConfig,
    SAGION,
    SAGIONPlus,
    SagittaLMO,
    aux_adamw_step,
    build_mup_scales,
    build_role_ids,
    init_aux_state,
    init_matrix_group_state,
    lr_schedule_factor,
    matrix_shard_step,
    pack_matrix_groups,
    unpack_matrix_groups,
)

REPO_ROOT = Path("/home/tasma/sagion")
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "llm" / "results"
CKPT_ROOT = REPO_ROOT / "checkpoints"


class ShardDataLoader:
    """Zero-copy uint16 memmap loader reading deterministic host shards."""

    def __init__(self, split_dir: Path, process_idx: int, local_devices: int, batch_per_chip: int, seq_len: int):
        local_shard = split_dir / "shard_local.bin"
        shard_path = local_shard if local_shard.exists() else (split_dir / f"shard_{process_idx:02d}.bin")
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing data shard: {shard_path}")
        self.buf = np.memmap(shard_path, dtype=np.uint16, mode="r")
        self.local_batch = local_devices * batch_per_chip
        self.seq_len = seq_len
        self.tokens_per_step = self.local_batch * seq_len
        self.max_steps = (len(self.buf) - 1) // self.tokens_per_step

    def get_batch(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        idx = step % self.max_steps
        start = idx * self.tokens_per_step
        chunk = np.asarray(self.buf[start : start + self.tokens_per_step + 1], dtype=np.int32)
        x = chunk[:-1].reshape(self.local_batch, self.seq_len)
        y = chunk[1:].reshape(self.local_batch, self.seq_len)
        return x, y


class ValDataLoader:
    """Deterministic held-out validation slice across all 8 hosts."""

    def __init__(self, val_path: Path, process_idx: int, num_processes: int, local_devices: int, batch_per_chip: int, seq_len: int):
        if not val_path.exists():
            raise FileNotFoundError(f"Missing validation data: {val_path}")
        self.buf = np.memmap(val_path, dtype=np.uint16, mode="r")
        self.local_batch = local_devices * batch_per_chip
        self.seq_len = seq_len
        self.tokens_per_host_step = self.local_batch * seq_len
        self.tokens_per_global_step = self.tokens_per_host_step * num_processes
        self.process_idx = process_idx
        self.max_steps = (len(self.buf) - 1) // self.tokens_per_global_step

    def get_batch(self, eval_step: int) -> tuple[np.ndarray, np.ndarray]:
        step_idx = eval_step % self.max_steps
        start = step_idx * self.tokens_per_global_step + self.process_idx * self.tokens_per_host_step
        chunk = np.asarray(self.buf[start : start + self.tokens_per_host_step + 1], dtype=np.int32)
        x = chunk[:-1].reshape(self.local_batch, self.seq_len)
        y = chunk[1:].reshape(self.local_batch, self.seq_len)
        return x, y


def _build_train_and_eval_fns(
    mesh: Mesh,
    model_cfg: LlamaConfig,
    opt_cfg: OptimizerConfig,
):
    splash_kernel = make_splash_kernel(model_cfg) if model_cfg.use_splash_attn else None
    n_layers = model_cfg.n_layers

    in_specs_train = (
        P(),       # aux_params
        P("dp"),   # attn_shard
        P("dp"),   # mlp_shard
        P(),       # aux_state
        P("dp"),   # attn_state
        P("dp"),   # mlp_state
        P("dp"),   # attn_scales
        P("dp"),   # mlp_scales
        P("dp"),   # attn_roles
        P("dp"),   # mlp_roles
        P("dp"),   # x
        P("dp"),   # y
        P(),       # step
    )
    out_specs_train = (
        P(),       # aux_params
        P("dp"),   # attn_shard
        P("dp"),   # mlp_shard
        P(),       # aux_state
        P("dp"),   # attn_state
        P("dp"),   # mlp_state
        P(),       # metrics
    )

    def _train_step_sharded(
        aux_params,
        attn_shard,
        mlp_shard,
        aux_state,
        attn_state,
        mlp_state,
        attn_scales,
        mlp_scales,
        attn_roles,
        mlp_roles,
        x,
        y,
        step,
    ):
        attn_all = jax.lax.all_gather(attn_shard.astype(jnp.bfloat16), "dp", axis=0, tiled=True)
        mlp_all = jax.lax.all_gather(mlp_shard.astype(jnp.bfloat16), "dp", axis=0, tiled=True)
        attn_mats, mlp_mats = unpack_matrix_groups(attn_all, mlp_all, n_layers=n_layers)

        def loss_fn(aux_p, a_m, m_m):
            p = {"aux": aux_p, "attn_mats": a_m, "mlp_mats": m_m}
            return llama_forward_loss(p, x, y, model_cfg, splash_kernel=splash_kernel)

        loss, (aux_g, attn_g_all, mlp_g_all) = jax.value_and_grad(loss_fn, argnums=(0, 1, 2))(
            aux_params, attn_mats, mlp_mats
        )

        # Average loss & auxiliary grads across 32 chips
        loss_mean = jax.lax.pmean(loss, "dp")
        aux_g_mean = jax.lax.pmean(aux_g, "dp")

        # Reduce-scatter stacked matrix grads in fp32 -> 2 matrices per chip
        attn_g_pad, mlp_g_pad = pack_matrix_groups(attn_g_all.astype(jnp.float32), mlp_g_all.astype(jnp.float32))
        attn_g_shard = jax.lax.psum_scatter(attn_g_pad, "dp", scatter_dimension=0, tiled=True) / 32.0
        mlp_g_shard = jax.lax.psum_scatter(mlp_g_pad, "dp", scatter_dimension=0, tiled=True) / 32.0

        # Exact global gradient norm clipping across aux + sharded matrices
        aux_sq = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(aux_g_mean))
        mat_sq_local = jnp.sum(attn_g_shard ** 2) + jnp.sum(mlp_g_shard ** 2)
        mat_sq = jax.lax.psum(mat_sq_local, "dp")
        global_grad_norm = jnp.sqrt(aux_sq + mat_sq + 1e-16)
        clip_fac = jnp.minimum(1.0, opt_cfg.grad_clip / jnp.maximum(global_grad_norm, 1e-8))

        aux_g_clipped = jax.tree_util.tree_map(lambda g: g * clip_fac, aux_g_mean)
        attn_g_clipped = attn_g_shard * clip_fac
        mlp_g_clipped = mlp_g_shard * clip_fac

        # Shared LR schedule factor
        sched_fac = lr_schedule_factor(step[0], opt_cfg)
        lr_t = opt_cfg.lr * sched_fac
        aux_lr_t = opt_cfg.aux_lr * sched_fac

        # Update sharded matrices + replicated aux
        attn_next, attn_st_next, attn_diag = matrix_shard_step(
            attn_shard, attn_g_clipped, attn_state, attn_scales, lr_t, step[0], opt_cfg, role_shard=attn_roles
        )
        mlp_next, mlp_st_next, mlp_diag = matrix_shard_step(
            mlp_shard, mlp_g_clipped, mlp_state, mlp_scales, lr_t, step[0], opt_cfg, role_shard=mlp_roles
        )
        aux_next, aux_st_next = aux_adamw_step(aux_params, aux_g_clipped, aux_state, aux_lr_t, step[0], opt_cfg)

        # Aggregate diagnostics cleanly across active matrices
        def _agg_diag(d_a, d_m):
            act_sum = jax.lax.psum(jnp.sum(d_a["active"]) + jnp.sum(d_m["active"]), "dp")
            act_sum = jnp.maximum(act_sum, 1.0)
            c_mean = jax.lax.psum(jnp.sum(d_a["c_t"]) + jnp.sum(d_m["c_t"]), "dp") / act_sum
            rho_mean = jax.lax.psum(jnp.sum(d_a["rho_bar"]) + jnp.sum(d_m["rho_bar"]), "dp") / act_sum
            tl_mean = jax.lax.psum(jnp.sum(d_a["tilde_lam"]) + jnp.sum(d_m["tilde_lam"]), "dp") / act_sum
            mu0_mean = jax.lax.psum(jnp.sum(d_a["mu0"]) + jnp.sum(d_m["mu0"]), "dp") / act_sum
            pf_mean = jax.lax.psum(jnp.sum(d_a["polar_frac"]) + jnp.sum(d_m["polar_frac"]), "dp") / act_sum
            denom_min = jax.lax.pmin(jnp.minimum(jnp.min(d_a["denom"]), jnp.min(d_m["denom"])), "dp")
            clip_max = jax.lax.pmax(jnp.maximum(jnp.max(d_a["clipped_step"]), jnp.max(d_m["clipped_step"])), "dp")
            upd_rms = jax.lax.psum(jnp.sum(d_a["upd_rms"]) + jnp.sum(d_m["upd_rms"]), "dp") / act_sum
            w_rms = jax.lax.psum(jnp.sum(d_a["w_rms"]) + jnp.sum(d_m["w_rms"]), "dp") / act_sum
            return {
                "c_t_mean": c_mean,
                "rho_bar_mean": rho_mean,
                "tilde_lam_mean": tl_mean,
                "mu0_mean": mu0_mean,
                "polar_frac_mean": pf_mean,
                "denom_min": denom_min,
                "newton_clip_max": clip_max,
                "upd_rms_mean": upd_rms,
                "w_rms_mean": w_rms,
            }

        diag_agg = _agg_diag(attn_diag, mlp_diag)
        metrics = {
            "loss": loss_mean,
            "grad_norm": global_grad_norm,
            "mat_grad_norm": jnp.sqrt(mat_sq + 1e-16),
            "aux_grad_norm": jnp.sqrt(aux_sq + 1e-16),
            "lr_t": lr_t,
            "aux_lr_t": aux_lr_t,
            "embed_rms": jnp.sqrt(jnp.mean(aux_next["embed_tokens"] ** 2)),
            "lm_head_rms": jnp.sqrt(jnp.mean(aux_next["lm_head"] ** 2)),
            **diag_agg,
        }
        return aux_next, attn_next, mlp_next, aux_st_next, attn_st_next, mlp_st_next, metrics

    train_step = jax.jit(
        shard_map(
            _train_step_sharded,
            mesh=mesh,
            in_specs=in_specs_train,
            out_specs=out_specs_train,
            check_vma=False,
        ),
        donate_argnums=(0, 1, 2, 3, 4, 5),
    )

    def _eval_step_sharded(aux_params, attn_shard, mlp_shard, x, y):
        attn_all = jax.lax.all_gather(attn_shard.astype(jnp.bfloat16), "dp", axis=0, tiled=True)
        mlp_all = jax.lax.all_gather(mlp_shard.astype(jnp.bfloat16), "dp", axis=0, tiled=True)
        attn_mats, mlp_mats = unpack_matrix_groups(attn_all, mlp_all, n_layers=n_layers)
        p = {"aux": aux_params, "attn_mats": attn_mats, "mlp_mats": mlp_mats}
        loss = llama_forward_loss(p, x, y, model_cfg, splash_kernel=splash_kernel)
        return jax.lax.pmean(loss, "dp")

    eval_step = jax.jit(
        shard_map(
            _eval_step_sharded,
            mesh=mesh,
            in_specs=(P(), P("dp"), P("dp"), P("dp"), P("dp")),
            out_specs=P(),
            check_vma=False,
        )
    )
    return train_step, eval_step


def evaluate_validation(
    eval_step,
    aux_params,
    attn_shard,
    mlp_shard,
    val_loader: ValDataLoader,
    mesh: Mesh,
    eval_steps: int,
) -> float:
    dp_sharding = NamedSharding(mesh, P("dp"))
    losses = []
    n_steps = min(eval_steps, val_loader.max_steps)
    for es in range(n_steps):
        vx, vy = val_loader.get_batch(es)
        bx = jax.make_array_from_process_local_data(dp_sharding, vx)
        by = jax.make_array_from_process_local_data(dp_sharding, vy)
        loss_val = float(jax.device_get(eval_step(aux_params, attn_shard, mlp_shard, bx, by)))
        losses.append(loss_val)
    return float(np.mean(losses))


def save_checkpoint_npz(
    ckpt_dir: Path,
    step: int,
    aux_params,
    attn_shard,
    mlp_shard,
    aux_state,
    attn_state,
    mlp_state,
    mesh: Mesh,
    filename: str = "latest.npz",
) -> None:
    """Gather sharded state to process 0 and write an atomic single-file checkpoint."""
    # Replicate sharded arrays via shard_map all_gather before device_get across hosts
    gather_fn = jax.jit(
        shard_map(
            lambda a_s, m_s, a_st, m_st: (
                jax.lax.all_gather(a_s, "dp", axis=0, tiled=True),
                jax.lax.all_gather(m_s, "dp", axis=0, tiled=True),
                {k: jax.lax.all_gather(v, "dp", axis=0, tiled=True) for k, v in a_st.items()},
                {k: jax.lax.all_gather(v, "dp", axis=0, tiled=True) for k, v in m_st.items()},
            ),
            mesh=mesh,
            in_specs=(P("dp"), P("dp"), P("dp"), P("dp")),
            out_specs=(P(), P(), P(), P()),
            check_vma=False,
        )
    )
    a_full, m_full, a_st_full, m_st_full = gather_fn(attn_shard, mlp_shard, attn_state, mlp_state)

    aux_host = jax.device_get(aux_params)
    attn_host = jax.device_get(a_full)
    mlp_host = jax.device_get(m_full)
    aux_st_host = jax.device_get(aux_state)
    attn_st_host = jax.device_get(a_st_full)
    mlp_st_host = jax.device_get(m_st_full)

    if jax.process_index() != 0:
        return
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    flat: dict[str, np.ndarray] = {"step": np.array([step], dtype=np.int64)}
    for k, v in aux_host.items():
        flat[f"aux.{k}"] = np.asarray(v)
    flat["attn_shard"] = np.asarray(attn_host)
    flat["mlp_shard"] = np.asarray(mlp_host)
    for k, v in aux_st_host["m"].items():
        flat[f"aux_m.{k}"] = np.asarray(v)
    for k, v in aux_st_host["v"].items():
        flat[f"aux_v.{k}"] = np.asarray(v)
    for k, v in attn_st_host.items():
        flat[f"attn_st.{k}"] = np.asarray(v)
    for k, v in mlp_st_host.items():
        flat[f"mlp_st.{k}"] = np.asarray(v)

    tmp_path = ckpt_dir / f"{filename}.tmp.npz"
    final_path = ckpt_dir / filename
    np.savez(tmp_path, **flat)
    os.replace(tmp_path, final_path)


def save_eval_params_npz(
    ckpt_dir: Path,
    step: int,
    aux_params,
    attn_shard,
    mlp_shard,
    mesh: Mesh,
    filename: str = "eval_params.npz",
) -> None:
    """Save minimal model-only parameters (no optimizer state) to pid==0 for evaluation/export."""
    gather_fn = jax.jit(
        shard_map(
            lambda a_s, m_s: (
                jax.lax.all_gather(a_s, "dp", axis=0, tiled=True),
                jax.lax.all_gather(m_s, "dp", axis=0, tiled=True),
            ),
            mesh=mesh,
            in_specs=(P("dp"), P("dp")),
            out_specs=(P(), P()),
            check_vma=False,
        )
    )
    a_full, m_full = gather_fn(attn_shard, mlp_shard)
    aux_host = jax.device_get(aux_params)
    attn_host = jax.device_get(a_full)
    mlp_host = jax.device_get(m_full)
    if jax.process_index() != 0:
        return
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    flat: dict[str, np.ndarray] = {"step": np.array([step], dtype=np.int64)}
    for k, v in aux_host.items():
        flat[f"aux.{k}"] = np.asarray(v)
    flat["attn_shard"] = np.asarray(attn_host)
    flat["mlp_shard"] = np.asarray(mlp_host)
    tmp_path = ckpt_dir / f"{filename}.tmp.npz"
    final_path = ckpt_dir / filename
    np.savez(tmp_path, **flat)
    os.replace(tmp_path, final_path)


def run_training(args: argparse.Namespace) -> None:
    jax.distributed.initialize()
    pid = jax.process_index()
    n_procs = jax.process_count()
    n_local = jax.local_device_count()
    n_global = jax.device_count()
    assert n_global == 32 and n_procs == 8 and n_local == 4, (
        f"Expected 8 workers / 32 TPUs, got procs={n_procs}, global={n_global}, local={n_local}"
    )

    mesh = Mesh(np.array(jax.devices()), ("dp",))
    rep_sharding = NamedSharding(mesh, P())
    dp_sharding = NamedSharding(mesh, P("dp"))

    model_cfg = LlamaConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        head_dim=args.head_dim,
        d_ff=args.d_ff,
        seq_len=args.seq_len,
        use_splash_attn=not args.no_splash_attn,
        use_fused_bwd_kernel=args.fused_bwd,
    )
    opt_cfg = build_optimizer_config(args)

    # Identical initialization across all 32 chips
    init_p = init_llama_params(model_cfg, seed=args.seed)
    pcounts = count_params(init_p)
    flops_info = theoretical_flops_per_token(model_cfg)

    a_pad, m_pad = pack_matrix_groups(init_p["attn_mats"], init_p["mlp_mats"])
    a_scales, m_scales = build_mup_scales(model_cfg.n_layers, model_cfg.d_model, model_cfg.d_ff)
    a_roles, m_roles = build_role_ids(model_cfg.n_layers)

    # Create replicated / sharded JAX arrays cleanly
    aux_params = jax.tree_util.tree_map(lambda x: jax.device_put(x, rep_sharding), init_p["aux"])
    aux_state = jax.tree_util.tree_map(lambda x: jax.device_put(x, rep_sharding), init_aux_state(init_p["aux"]))

    # Note: slice exactly by each local device's index in mesh.devices!
    dev_list = list(mesh.devices.flat)
    k_a = a_pad.shape[0] // n_global
    k_m = m_pad.shape[0] // n_global
    local_slice_a = np.concatenate([np.asarray(a_pad[i * k_a : (i + 1) * k_a]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
    local_slice_m = np.concatenate([np.asarray(m_pad[i * k_m : (i + 1) * k_m]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
    local_sc_a = np.concatenate([np.asarray(a_scales[i * k_a : (i + 1) * k_a]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
    local_sc_m = np.concatenate([np.asarray(m_scales[i * k_m : (i + 1) * k_m]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
    local_rl_a = np.concatenate([np.asarray(a_roles[i * k_a : (i + 1) * k_a]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
    local_rl_m = np.concatenate([np.asarray(m_roles[i * k_m : (i + 1) * k_m]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)

    attn_shard = jax.make_array_from_process_local_data(dp_sharding, local_slice_a)
    mlp_shard = jax.make_array_from_process_local_data(dp_sharding, local_slice_m)
    attn_scales = jax.make_array_from_process_local_data(dp_sharding, local_sc_a)
    mlp_scales = jax.make_array_from_process_local_data(dp_sharding, local_sc_m)
    attn_roles = jax.make_array_from_process_local_data(dp_sharding, local_rl_a)
    mlp_roles = jax.make_array_from_process_local_data(dp_sharding, local_rl_m)

    init_a_st = init_matrix_group_state(a_pad.shape[0], model_cfg.d_model, model_cfg.d_model, opt_cfg)
    init_m_st = init_matrix_group_state(m_pad.shape[0], model_cfg.d_model, model_cfg.d_ff, opt_cfg)
    local_a_st = {
        k: np.concatenate([np.asarray(v[i * k_a : (i + 1) * k_a]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
        for k, v in init_a_st.items()
    }
    local_m_st = {
        k: np.concatenate([np.asarray(v[i * k_m : (i + 1) * k_m]) for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
        for k, v in init_m_st.items()
    }
    attn_state = {k: jax.make_array_from_process_local_data(dp_sharding, v) for k, v in local_a_st.items()}
    mlp_state = {k: jax.make_array_from_process_local_data(dp_sharding, v) for k, v in local_m_st.items()}

    train_loader = ShardDataLoader(DATA_DIR / f"train_{args.split}", pid, n_local, args.batch_per_chip, args.seq_len)
    val_loader = ValDataLoader(DATA_DIR / "val.bin", pid, n_procs, n_local, args.batch_per_chip, args.seq_len)

    tokens_per_step = 32 * args.batch_per_chip * args.seq_len
    if args.total_steps > train_loader.max_steps:
        raise ValueError(f"total_steps={args.total_steps} > shard max_steps={train_loader.max_steps}")

    run_dir = RESULTS_DIR / args.run_name
    ckpt_dir = CKPT_ROOT / args.run_name
    if pid == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[run={args.run_name}] host={os.uname().nodename} pid={pid} params={pcounts['total']:,} "
            f"(matrix={pcounts['matrix_hidden']:,}) tok/step={tokens_per_step:,} steps={args.total_steps}",
            flush=True,
        )

    train_step, eval_step = _build_train_and_eval_fns(mesh, model_cfg, opt_cfg)

    # Compile & initial validation at step 0
    val0 = evaluate_validation(eval_step, aux_params, attn_shard, mlp_shard, val_loader, mesh, args.eval_steps)
    val_history = [{"step": 0, "tokens": 0, "wall_sec": 0.0, "val_loss": val0, "val_ppl": float(math.exp(min(val0, 20.0)))}]
    if pid == 0:
        print(f"[run={args.run_name}] step=0 val_loss={val0:.4f} val_ppl={val_history[0]['val_ppl']:.2f}", flush=True)

    train_history: list[dict[str, Any]] = []
    jsonl_path = run_dir / "train_log.jsonl"
    jf = open(jsonl_path, "w") if pid == 0 else None

    # Warmup XLA compilation on step 0 without distorting steady-state MFU timer
    t_compile0 = time.perf_counter()
    bx0, by0 = train_loader.get_batch(0)
    gx0 = jax.make_array_from_process_local_data(dp_sharding, bx0)
    gy0 = jax.make_array_from_process_local_data(dp_sharding, by0)
    step_arr0 = jax.device_put(np.array([0], dtype=np.int32), rep_sharding)
    aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, metrics0 = train_step(
        aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, attn_scales, mlp_scales, attn_roles, mlp_roles, gx0, gy0, step_arr0
    )
    m0 = {k: float(jax.device_get(v)) for k, v in metrics0.items()}
    compile_sec = time.perf_counter() - t_compile0

    rec0 = {"step": 1, "tokens": tokens_per_step, "wall_sec": 0.0, "step_ms": compile_sec * 1000.0, **m0}
    train_history.append(rec0)
    if pid == 0:
        assert jf is not None
        jf.write(json.dumps(rec0) + "\n")
        jf.flush()
        print(
            f"[run={args.run_name}] compile+step1={compile_sec:.2f}s loss={m0['loss']:.4f} "
            f"c_t={m0['c_t_mean']:.3f} rho={m0['rho_bar_mean']:.4f} pol={m0['polar_frac_mean']:.4f} d_min={m0['denom_min']:.2e}",
            flush=True,
        )

    t_train_start = time.perf_counter()
    t_last_log = t_train_start
    last_log_step = 1
    eval_time_accum = 0.0
    ckpt_time_accum = 0.0
    step_times_ms: list[float] = []
    peak_tpu_v4_flops = 32.0 * 275e12  # 8.8 PFLOP/s BF16 across 32 TPU v4 chips

    ckpt_steps_set = set(int(s) for s in (args.save_ckpt_steps or []))

    # Pre-fetch / double-buffer next host batch
    for step in range(1, args.total_steps):
        bx, by = train_loader.get_batch(step)
        gx = jax.make_array_from_process_local_data(dp_sharding, bx)
        gy = jax.make_array_from_process_local_data(dp_sharding, by)
        step_arr = jax.device_put(np.array([step], dtype=np.int32), rep_sharding)

        t_s0 = time.perf_counter()
        aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, metrics = train_step(
            aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, attn_scales, mlp_scales, attn_roles, mlp_roles, gx, gy, step_arr
        )

        is_log = ((step + 1) % args.log_every == 0) or (step + 1 == args.total_steps)
        is_eval = ((step + 1) % args.eval_every == 0) or (step + 1 == args.total_steps)
        is_named_ckpt = (step + 1) in ckpt_steps_set
        is_ckpt = is_named_ckpt or (args.save_ckpt and (((step + 1) % args.ckpt_every == 0) or (step + 1 == args.total_steps)))

        if is_log or is_eval or is_ckpt:
            m_host = {k: float(jax.device_get(v)) for k, v in metrics.items()}
            now = time.perf_counter()
            dt_win = max(now - t_last_log, 1e-6)
            steps_since = max((step + 1) - last_log_step, 1)
            win_step_ms = (dt_win * 1000.0) / steps_since
            t_last_log = now
            last_log_step = step + 1
            if step >= 5:
                step_times_ms.append(win_step_ms)
            train_wall = (now - t_train_start) - eval_time_accum - ckpt_time_accum
            tokens_seen = (step + 1) * tokens_per_step
            rec = {
                "step": step + 1,
                "tokens": tokens_seen,
                "wall_sec": train_wall,
                "step_ms": win_step_ms,
                **m_host,
            }
            train_history.append(rec)
            if pid == 0:
                assert jf is not None
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                tok_s = (steps_since * tokens_per_step) / dt_win
                mfu_pct = 100.0 * (flops_info["dense_plus_causal_attn_per_tok"] * tok_s) / peak_tpu_v4_flops
                print(
                    f"[{args.run_name}] step={step + 1}/{args.total_steps} ({tokens_seen/1e6:.1f}M tok) "
                    f"loss={m_host['loss']:.4f} gnorm={m_host['grad_norm']:.2f} "
                    f"c_t={m_host['c_t_mean']:.3f} rho={m_host['rho_bar_mean']:.4f} "
                    f"pol={m_host['polar_frac_mean']:.4f} step={win_step_ms:.1f}ms mfu={mfu_pct:.1f}%",
                    flush=True,
                )
            if not math.isfinite(m_host["loss"]):
                raise RuntimeError(f"Non-finite training loss at step {step + 1}: {m_host}")

        if is_eval:
            te0 = time.perf_counter()
            vloss = evaluate_validation(eval_step, aux_params, attn_shard, mlp_shard, val_loader, mesh, args.eval_steps)
            eval_time_accum += time.perf_counter() - te0
            train_wall = (time.perf_counter() - t_train_start) - eval_time_accum - ckpt_time_accum
            vppl = float(math.exp(min(vloss, 20.0)))
            vrec = {
                "step": step + 1,
                "tokens": (step + 1) * tokens_per_step,
                "wall_sec": train_wall,
                "val_loss": vloss,
                "val_ppl": vppl,
            }
            val_history.append(vrec)
            if pid == 0:
                print(
                    f"[{args.run_name}] EVAL step={step + 1} tokens={(step + 1)*tokens_per_step/1e6:.1f}M "
                    f"val_loss={vloss:.4f} val_ppl={vppl:.2f} train_wall={train_wall:.1f}s",
                    flush=True,
                )

        if is_ckpt:
            tc0 = time.perf_counter()
            if is_named_ckpt:
                save_checkpoint_npz(
                    ckpt_dir, step + 1, aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, mesh,
                    filename=f"step_{step + 1:05d}.npz",
                )
            if args.save_ckpt and (((step + 1) % args.ckpt_every == 0) or (step + 1 == args.total_steps)):
                save_checkpoint_npz(ckpt_dir, step + 1, aux_params, attn_shard, mlp_shard, aux_state, attn_state, mlp_state, mesh)
            ckpt_time_accum += time.perf_counter() - tc0

    if jf is not None:
        jf.close()

    total_train_wall = (time.perf_counter() - t_train_start) - eval_time_accum - ckpt_time_accum
    total_tokens_steady = max((args.total_steps - 1), 1) * tokens_per_step
    steady_tok_s = total_tokens_steady / max(total_train_wall, 1e-6)
    steady_mfu_exact = 100.0 * (flops_info["dense_plus_causal_attn_per_tok"] * steady_tok_s) / peak_tpu_v4_flops
    steady_mfu_6n = 100.0 * (flops_info["chinchilla_6n_total_per_tok"] * steady_tok_s) / peak_tpu_v4_flops

    summary = {
        "run_name": args.run_name,
        "host_pid0": os.uname().nodename if pid == 0 else None,
        "model_cfg": dataclasses.asdict(model_cfg),
        "opt_cfg": dataclasses.asdict(opt_cfg),
        "param_counts": pcounts,
        "flops_per_token": flops_info,
        "tokens_per_step": tokens_per_step,
        "total_tokens": args.total_steps * tokens_per_step,
        "compile_sec": compile_sec,
        "total_train_wall_sec": total_train_wall,
        "steady_tokens_per_sec": steady_tok_s,
        "steady_ms_per_step": (total_train_wall * 1000.0) / max(args.total_steps - 1, 1),
        "median_logged_step_ms": float(np.median(step_times_ms)) if step_times_ms else 0.0,
        "mfu_pct_exact_causal": steady_mfu_exact,
        "mfu_pct_chinchilla_6n": steady_mfu_6n,
        "final_val_loss": val_history[-1]["val_loss"],
        "final_val_ppl": val_history[-1]["val_ppl"],
        "best_val_loss": min(v["val_loss"] for v in val_history),
        "val_history": val_history,
        "train_history": train_history,
    }

    if args.save_eval_params:
        save_eval_params_npz(ckpt_dir, args.total_steps, aux_params, attn_shard, mlp_shard, mesh)
        if pid == 0:
            print(f"[{args.run_name}] Saved minimal eval_params.npz to {ckpt_dir}", flush=True)

    eval_cache_stats: dict[str, Any] = {}
    for cache_path_str in (args.eval_caches or []):
        cache_path = Path(cache_path_str)
        suite_tag = cache_path.stem.replace("eval_cache_", "")
        out_raw = run_dir / f"eval_raw_{suite_tag}.npz"
        eval_cache_stats[suite_tag] = evaluate_cache_on_32tpu(
            cache_path,
            out_raw,
            aux_params,
            attn_shard,
            mlp_shard,
            model_cfg,
            mesh,
        )

    if pid == 0:
        summary["eval_cache_stats"] = eval_cache_stats
        out_path = run_dir / "summary.json"
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(
            f"[{args.run_name}] DONE: wall={total_train_wall:.1f}s ({steady_tok_s/1e6:.2f} Mtok/s, "
            f"MFU={steady_mfu_exact:.1f}%), final_val_loss={summary['final_val_loss']:.4f}, "
            f"ppl={summary['final_val_ppl']:.2f}. Saved {out_path}",
            flush=True,
        )
        if args.delete_ckpt_on_finish and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            print(f"[{args.run_name}] Deleted checkpoint directory {ckpt_dir} (storage hygiene).", flush=True)


def build_optimizer_config(args: argparse.Namespace) -> OptimizerConfig:
    """Construct an `OptimizerConfig` from parsed training CLI arguments."""
    return OptimizerConfig(
        opt_type=args.opt_type,
        lr=args.lr,
        wd=args.wd,
        momentum_beta=args.momentum_beta,
        use_nesterov=not args.no_nesterov,
        grad_clip=args.grad_clip,
        muon_poly=args.muon_poly,
        K=args.K,
        c_min=args.c_min,
        c_max=args.c_max,
        rho_half=args.rho_half,
        c_schedule_mode=args.c_schedule,
        c_anneal_start_frac=args.c_anneal_start_frac,
        rms_match=not args.no_rms_match,
        safety_s8=args.safety_s8,
        use_adaptive_poly=not args.no_adaptive_poly,
        fixed_schedule_mode=args.fixed_schedule_mode,
        spec_mode=args.spec_mode,
        tilt_power=args.tilt_power,
        tilt_start_frac=args.tilt_start_frac,
        tilt_ramp_frac=args.tilt_ramp_frac,
        fans_damp_alpha=args.fans_damp_alpha,
        fans_damp_sqrt=args.fans_damp_sqrt,
        pre_var_mode=args.pre_var_mode,
        pre_var_beta2=args.pre_var_beta2,
        pre_var_pow=args.pre_var_pow,
        post_norm_mode=args.post_norm_mode,
        post_norm_beta2=args.post_norm_beta2,
        post_norm_pow=args.post_norm_pow,
        wd_mode=args.wd_mode,
        swd_mix=args.swd_mix,
        layer_mode=args.layer_mode,
        aux_lr=args.aux_lr,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        min_lr_ratio=args.min_lr_ratio,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--split", default="1b", choices=["1b", "3b", "10b"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-per-chip", type=int, default=4)
    p.add_argument("--total-steps", type=int, default=3840)
    p.add_argument("--warmup-steps", type=int, default=192)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=240)
    p.add_argument("--eval-steps", type=int, default=64)
    p.add_argument("--ckpt-every", type=int, default=960)
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--save-eval-params", action="store_true")
    p.add_argument("--eval-caches", nargs="*", default=None)
    p.add_argument("--save-ckpt-steps", nargs="*", type=int, default=None)
    p.add_argument("--delete-ckpt-on-finish", action="store_true")

    # Attention flags
    p.add_argument("--no-splash-attn", action="store_true")
    p.add_argument("--fused-bwd", action="store_true")

    # Optimizer flags (--optimizer sets named presets; --opt-type allows granular backend selection)
    p.add_argument(
        "--optimizer",
        default=None,
        choices=["sagion", "sagion+", "sagitta-lmo", "muon", "normuon"],
        help="High-level optimizer preset (sagion, sagion+, sagitta-lmo, muon, normuon).",
    )
    p.add_argument(
        "--opt-type",
        default=argparse.SUPPRESS,
        choices=["muon", "normuon", "sagion", "sagion+", "sagion_plus", "sagitta-lmo", "sagitta_lmo"],
        help="Low-level optimizer backend or preset alias (optional when --optimizer is given).",
    )
    p.add_argument("--lr", type=float, default=argparse.SUPPRESS)
    p.add_argument("--wd", type=float, default=argparse.SUPPRESS)
    p.add_argument("--momentum-beta", type=float, default=0.95)
    p.add_argument("--no-nesterov", action="store_true")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--muon-poly", default=argparse.SUPPRESS, choices=["polar_express_5", "jordan_5"])
    p.add_argument("--K", type=int, default=argparse.SUPPRESS)
    p.add_argument("--c-min", type=float, default=argparse.SUPPRESS)
    p.add_argument("--c-max", type=float, default=argparse.SUPPRESS)
    p.add_argument("--rho-half", type=float, default=0.025)
    p.add_argument("--c-schedule", default=argparse.SUPPRESS, choices=["coherence", "fixed", "late_anneal"])
    p.add_argument("--c-anneal-start-frac", type=float, default=0.60)
    p.add_argument("--no-rms-match", action="store_true")
    p.add_argument("--safety-s8", type=float, default=1.015)
    p.add_argument("--no-adaptive-poly", action="store_true")
    p.add_argument("--fixed-schedule-mode", default=None)
    p.add_argument(
        "--spec-mode",
        default=argparse.SUPPRESS,
        choices=["sagitta_lmo", "default", "bandpass", "tilt_only", "tilt_pow", "fans_topdamp", "bandpass_s0", "bandpass_sp"],
    )
    p.add_argument("--tilt-power", type=float, default=argparse.SUPPRESS)
    p.add_argument("--tilt-start-frac", type=float, default=0.0)
    p.add_argument("--tilt-ramp-frac", type=float, default=0.15)
    p.add_argument("--fans-damp-alpha", type=float, default=0.60)
    p.add_argument("--fans-damp-sqrt", action="store_true")
    p.add_argument("--pre-var-mode", default="none", choices=["none", "vs", "disagree"])
    p.add_argument("--pre-var-beta2", type=float, default=0.95)
    p.add_argument("--pre-var-pow", type=float, default=0.50)
    p.add_argument("--post-norm-mode", default=argparse.SUPPRESS, choices=["none", "off", "normuon_row", "grad_rowcol"])
    p.add_argument("--post-norm-beta2", type=float, default=argparse.SUPPRESS)
    p.add_argument("--post-norm-pow", type=float, default=argparse.SUPPRESS)
    p.add_argument("--wd-mode", default="l2", choices=["l2", "spectral_mix", "spectral_pure"])
    p.add_argument("--swd-mix", type=float, default=0.50)
    p.add_argument(
        "--layer-mode",
        default=argparse.SUPPRESS,
        choices=["uniform", "role_selective", "step1_selective", "lr_only"],
    )
    p.add_argument("--aux-lr", type=float, default=8e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)

    args = p.parse_args(argv)
    explicit = vars(args)
    if args.optimizer is None and "opt_type" not in explicit:
        p.error("one of --optimizer or --opt-type is required")

    preset_name = args.optimizer
    if preset_name is None:
        ot_raw = explicit["opt_type"].strip().lower().replace("_", "-")
        if ot_raw in ("sagion+", "sagion-plus"):
            preset_name = "sagion+"
        elif ot_raw == "sagitta-lmo":
            preset_name = "sagitta-lmo"
        elif ot_raw == "normuon":
            preset_name = "normuon"

    if preset_name is not None:
        preset_cfg = {
            "sagion": SAGION(),
            "sagion+": SAGIONPlus(),
            "sagitta-lmo": SagittaLMO(),
            "muon": MuonPE5(),
            "normuon": NorMuonPE5(),
        }[preset_name]
        defaults = {
            "opt_type": preset_cfg.opt_type,
            "lr": preset_cfg.lr,
            "wd": preset_cfg.wd,
            "muon_poly": preset_cfg.muon_poly,
            "K": preset_cfg.K,
            "c_min": preset_cfg.c_min,
            "c_max": preset_cfg.c_max,
            "c_schedule": preset_cfg.c_schedule_mode,
            "spec_mode": preset_cfg.spec_mode,
            "tilt_power": preset_cfg.tilt_power,
            "post_norm_mode": preset_cfg.post_norm_mode,
            "post_norm_beta2": preset_cfg.post_norm_beta2,
            "post_norm_pow": preset_cfg.post_norm_pow,
            "layer_mode": preset_cfg.layer_mode,
        }
        if args.optimizer is None:
            explicit["opt_type"] = preset_cfg.opt_type
    else:
        defaults = {
            "opt_type": explicit["opt_type"],
            "lr": 0.015,
            "wd": 0.02,
            "muon_poly": "polar_express_5",
            "K": 4,
            "c_min": 0.25,
            "c_max": 0.85,
            "c_schedule": "coherence",
            "spec_mode": "sagitta_lmo",
            "tilt_power": 0.25,
            "post_norm_mode": "none",
            "post_norm_beta2": 0.95,
            "post_norm_pow": 0.50,
            "layer_mode": "uniform",
        }

    for key, val in defaults.items():
        if key not in explicit:
            setattr(args, key, val)
    return args


if __name__ == "__main__":
    run_training(parse_args())
