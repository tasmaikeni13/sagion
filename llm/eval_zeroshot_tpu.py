"""32-TPU distributed JAX zero-shot & MMLU log-likelihood evaluator for SAGION / SAGION+."""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.experimental.multihost_utils
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from llm.model import LlamaConfig, llama_forward_logits, make_splash_kernel
from llm.optimizers import unpack_matrix_groups

BUCKETS = [128, 256, 512, 1024, 2048]


def _default_bpc_for_bucket(bucket_len: int, d_model: int) -> int:
    # Keep per-chip logits [B, T, 32000] well within 32 GB HBM on TPU v4
    scale = 1 if d_model <= 768 else 2
    if bucket_len <= 256:
        return 16 // scale
    if bucket_len <= 512:
        return 8 // scale
    if bucket_len <= 1024:
        return 4 // scale
    return 2 if scale == 1 else 2


def evaluate_cache_on_32tpu(
    cache_npz: Path,
    out_raw_npz: Path,
    aux_params: Any,
    attn_shard: jax.Array,
    mlp_shard: jax.Array,
    model_cfg: LlamaConfig,
    mesh: Mesh,
    batch_per_chip_override: int | None = None,
) -> dict[str, Any]:
    """Evaluate all length-bucketed requests in `cache_npz` across all 32 TPU chips."""
    t0 = time.perf_counter()
    pid = jax.process_index()
    dev_list = list(mesh.devices.flat)
    n_global_devs = len(dev_list)
    assert n_global_devs == 32, f"Expected 32 TPU devices, got {n_global_devs}"

    dp_sharding = NamedSharding(mesh, P("dp"))
    cache = np.load(cache_npz)
    num_unique = int(cache["num_unique"][0])

    sum_lp_all = np.zeros((num_unique,), dtype=np.float64)
    is_greedy_all = np.zeros((num_unique,), dtype=bool)
    filled_mask = np.zeros((num_unique,), dtype=bool)

    local_dev_indices = [i for i, d in enumerate(dev_list) if d.process_index == pid]
    n_layers = model_cfg.n_layers

    bucket_stats: dict[str, Any] = {}
    for b in BUCKETS:
        key_inp = f"b{b}_inp"
        if key_inp not in cache:
            continue
        inp_arr = cache[key_inp]
        tgt_arr = cache[f"b{b}_tgt"]
        cstart_arr = cache[f"b{b}_cstart"]
        cend_arr = cache[f"b{b}_cend"]
        rid_arr = cache[f"b{b}_rid"]
        n_b = inp_arr.shape[0]
        if n_b == 0:
            continue

        bpc = batch_per_chip_override or _default_bpc_for_bucket(b, model_cfg.d_model)
        gbs = n_global_devs * bpc
        use_splash = bool(model_cfg.use_splash_attn and b >= 512)
        cfg_b = dataclasses.replace(
            model_cfg,
            seq_len=b,
            use_splash_attn=use_splash,
            splash_block_q=min(b, model_cfg.splash_block_q),
            splash_block_kv=min(b, model_cfg.splash_block_kv),
            splash_block_kv_compute=min(b, model_cfg.splash_block_kv_compute),
        )
        splash_kernel = make_splash_kernel(cfg_b) if use_splash else None
        pos_row = jnp.arange(b, dtype=jnp.int32)[None, :]

        def _eval_ll_sharded(aux_p, a_sh, m_sh, inp_loc, tgt_loc, cs_loc, ce_loc):
            attn_all = jax.lax.all_gather(a_sh.astype(jnp.bfloat16), "dp", axis=0, tiled=True)
            mlp_all = jax.lax.all_gather(m_sh.astype(jnp.bfloat16), "dp", axis=0, tiled=True)
            attn_mats, mlp_mats = unpack_matrix_groups(attn_all, mlp_all, n_layers=n_layers)
            p = {"aux": aux_p, "attn_mats": attn_mats, "mlp_mats": mlp_mats}
            logits = llama_forward_logits(p, inp_loc, cfg_b, splash_kernel=splash_kernel)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            tok_lps = jnp.take_along_axis(log_probs, tgt_loc[..., None], axis=-1)[..., 0]
            mask = (pos_row >= cs_loc[:, None]) & (pos_row < ce_loc[:, None])
            sum_lp = jnp.sum(jnp.where(mask, tok_lps, 0.0), axis=-1)
            pred_ids = jnp.argmax(logits, axis=-1)
            greedy = jnp.all((pred_ids == tgt_loc) | (~mask), axis=-1)
            return (
                jax.lax.all_gather(sum_lp, "dp", axis=0, tiled=True),
                jax.lax.all_gather(greedy, "dp", axis=0, tiled=True),
            )

        eval_ll_fn = jax.jit(
            shard_map(
                _eval_ll_sharded,
                mesh=mesh,
                in_specs=(P(), P("dp"), P("dp"), P("dp"), P("dp"), P("dp"), P("dp")),
                out_specs=(P(), P()),
                check_vma=False,
            )
        )

        t_b = time.perf_counter()
        n_batches = (n_b + gbs - 1) // gbs
        for bi in range(n_batches):
            s_idx = bi * gbs
            e_idx = min(s_idx + gbs, n_b)
            real_cnt = e_idx - s_idx

            if real_cnt < gbs:
                pad_n = gbs - real_cnt
                b_inp = np.concatenate([inp_arr[s_idx:e_idx], np.zeros((pad_n, b), dtype=np.int32)], axis=0)
                b_tgt = np.concatenate([tgt_arr[s_idx:e_idx], np.zeros((pad_n, b), dtype=np.int32)], axis=0)
                b_cs = np.concatenate([cstart_arr[s_idx:e_idx], np.zeros((pad_n,), dtype=np.int32)], axis=0)
                b_ce = np.concatenate([cend_arr[s_idx:e_idx], np.ones((pad_n,), dtype=np.int32)], axis=0)
            else:
                b_inp = inp_arr[s_idx:e_idx]
                b_tgt = tgt_arr[s_idx:e_idx]
                b_cs = cstart_arr[s_idx:e_idx]
                b_ce = cend_arr[s_idx:e_idx]

            loc_inp = np.concatenate([b_inp[i * bpc : (i + 1) * bpc] for i in local_dev_indices], axis=0)
            loc_tgt = np.concatenate([b_tgt[i * bpc : (i + 1) * bpc] for i in local_dev_indices], axis=0)
            loc_cs = np.concatenate([b_cs[i * bpc : (i + 1) * bpc] for i in local_dev_indices], axis=0)
            loc_ce = np.concatenate([b_ce[i * bpc : (i + 1) * bpc] for i in local_dev_indices], axis=0)

            all_lp, all_gr = eval_ll_fn(
                aux_params,
                attn_shard,
                mlp_shard,
                jax.make_array_from_process_local_data(dp_sharding, loc_inp),
                jax.make_array_from_process_local_data(dp_sharding, loc_tgt),
                jax.make_array_from_process_local_data(dp_sharding, loc_cs),
                jax.make_array_from_process_local_data(dp_sharding, loc_ce),
            )
            lp_np = np.asarray(jax.device_get(all_lp))[:real_cnt]
            gr_np = np.asarray(jax.device_get(all_gr))[:real_cnt]
            if pid == 0:
                rids = rid_arr[s_idx:e_idx]
                sum_lp_all[rids] = lp_np
                is_greedy_all[rids] = gr_np
                filled_mask[rids] = True

        bucket_stats[str(b)] = {
            "count": int(n_b),
            "batches": int(n_batches),
            "bpc": int(bpc),
            "wall_sec": float(time.perf_counter() - t_b),
        }

    total_wall = time.perf_counter() - t0
    if pid == 0:
        assert np.all(filled_mask), f"Unfilled requests: {int(np.sum(~filled_mask))}"
        out_raw_npz.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_raw_npz.with_suffix(".tmp.npz")
        np.savez(tmp_path, sum_logprob=sum_lp_all, is_greedy=is_greedy_all)
        tmp_path.replace(out_raw_npz)
        print(
            f"[eval_zeroshot_tpu] Scored {num_unique:,} unique requests across 32 TPUs in {total_wall:.2f}s "
            f"-> {out_raw_npz}",
            flush=True,
        )
    jax.experimental.multihost_utils.sync_global_devices("eval_zeroshot_tpu_done")

    return {"num_unique": num_unique, "wall_sec": total_wall, "buckets": bucket_stats}


def _load_ckpt_to_32tpu(ckpt_path: Path, model_cfg: LlamaConfig, mesh: Mesh):
    pid = jax.process_index()
    dev_list = list(mesh.devices.flat)
    rep_sharding = NamedSharding(mesh, P())
    dp_sharding = NamedSharding(mesh, P("dp"))

    ckpt = np.load(ckpt_path)
    aux_host = {
        k[len("aux.") :]: np.asarray(ckpt[k], dtype=np.float32)
        for k in ckpt.files
        if k.startswith("aux.")
    }
    attn_full = np.asarray(ckpt["attn_shard"], dtype=np.float32)
    mlp_full = np.asarray(ckpt["mlp_shard"], dtype=np.float32)

    k_a = attn_full.shape[0] // len(dev_list)
    k_m = mlp_full.shape[0] // len(dev_list)
    assert attn_full.shape[0] % len(dev_list) == 0 and mlp_full.shape[0] % len(dev_list) == 0

    aux_params = jax.tree_util.tree_map(lambda x: jax.device_put(x, rep_sharding), aux_host)
    loc_a = np.concatenate([attn_full[i * k_a : (i + 1) * k_a] for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
    loc_m = np.concatenate([mlp_full[i * k_m : (i + 1) * k_m] for i, d in enumerate(dev_list) if d.process_index == pid], axis=0)
    attn_shard = jax.make_array_from_process_local_data(dp_sharding, loc_a)
    mlp_shard = jax.make_array_from_process_local_data(dp_sharding, loc_m)
    return aux_params, attn_shard, mlp_shard


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--cache-npz", type=Path, required=True)
    p.add_argument("--out-raw-npz", type=Path, required=True)
    p.add_argument("--model-cfg-json", type=Path, default=None)
    p.add_argument("--batch-per-chip", type=int, default=None)
    args = p.parse_args()

    jax.distributed.initialize()
    assert jax.device_count() == 32 and jax.process_count() == 8
    mesh = Mesh(np.array(jax.devices()), ("dp",))

    if args.model_cfg_json is not None and args.model_cfg_json.exists():
        with open(args.model_cfg_json, "r") as f:
            mc = json.load(f)
        if "model_cfg" in mc:
            mc = mc["model_cfg"]
        model_cfg = LlamaConfig(**mc)
    else:
        model_cfg = LlamaConfig()

    aux_params, attn_shard, mlp_shard = _load_ckpt_to_32tpu(args.ckpt, model_cfg, mesh)
    stats = evaluate_cache_on_32tpu(
        args.cache_npz,
        args.out_raw_npz,
        aux_params,
        attn_shard,
        mlp_shard,
        model_cfg,
        mesh,
        batch_per_chip_override=args.batch_per_chip,
    )
    if jax.process_index() == 0:
        print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
