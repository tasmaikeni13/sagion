"""Pillar 4: TPU v4 Wall-Clock Latency & HBM Memory Efficiency Microbenchmarks."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from analysis.cluster_runner import RESULTS_DIR, run_32chip_shards
from analysis.optimizers import fans_v0_jax, muon_ns_jax
from analysis.polynomials import EXACT_QUINTIC, JORDAN_MUON_5, POLAR_EXPRESS_5_OFFICIAL


def _bench_compiled(fn, args, warmup: int = 10, iters: int = 100) -> dict[str, float]:
    compiled = jax.jit(fn).lower(*args).compile()
    mem = compiled.memory_analysis()
    temp_mb = float(getattr(mem, "temp_size_in_bytes", 0)) / (1024.0 * 1024.0)
    arg_mb = float(getattr(mem, "argument_size_in_bytes", 0)) / (1024.0 * 1024.0)
    out_mb = float(getattr(mem, "output_size_in_bytes", 0)) / (1024.0 * 1024.0)
    alias_mb = float(getattr(mem, "alias_size_in_bytes", 0)) / (1024.0 * 1024.0)
    total_hbm_mb = temp_mb + arg_mb + out_mb - alias_mb

    # Warmup
    for _ in range(warmup):
        out = compiled(*args)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = compiled(*args)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p10_ms": float(np.percentile(arr, 10)),
        "p90_ms": float(np.percentile(arr, 90)),
        "std_ms": float(np.std(arr)),
        "temp_hbm_mb": temp_mb,
        "total_hbm_mb": total_hbm_mb,
    }


def run_bench_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    shapes = cfg["shapes"]
    iters = int(cfg.get("iters", 80))
    rows: list[dict[str, Any]] = []
    key = jax.random.PRNGKey(42)

    for m, n in shapes:
        r = min(m, n)
        kappa = 0.3 * r
        G = jax.random.normal(key, (m, n), dtype=jnp.bfloat16)
        lam = jnp.asarray(1.0, dtype=jnp.float32)
        pv = jnp.ones((r,), dtype=jnp.float32) / np.sqrt(r)
        G.block_until_ready()

        configs = [
            ("Muon-NS5-bf16", lambda g: muon_ns_jax(g, (JORDAN_MUON_5,) * 5, compute_dtype=jnp.bfloat16, accum_dtype=jnp.float32), (G,)),
            ("Muon-PolarExp5-bf16", lambda g: muon_ns_jax(g, POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01, compute_dtype=jnp.bfloat16, accum_dtype=jnp.float32), (G,)),
        ]
        for K in [3, 4, 5]:
            sched = (EXACT_QUINTIC,) * K
            configs.extend([
                (
                    f"FANS-K{K}-pure_bf16-frob-c3",
                    lambda g, l, p, sc=sched: fans_v0_jax(g, l, kappa, sc, compute_dtype=jnp.bfloat16, state_dtype=jnp.bfloat16, denom_mode="c_minus_c3", norm_mode="frobenius"),
                    (G, lam, pv),
                ),
                (
                    f"FANS-K{K}-mixed-frob-cxtx",
                    lambda g, l, p, sc=sched: fans_v0_jax(g, l, kappa, sc, compute_dtype=jnp.bfloat16, state_dtype=jnp.float32, denom_mode="c_xtx", norm_mode="frobenius"),
                    (G, lam, pv),
                ),
                (
                    f"FANS-K{K}-mixed-power1-cxtx",
                    lambda g, l, p, sc=sched: fans_v0_jax(g, l, kappa, sc, compute_dtype=jnp.bfloat16, state_dtype=jnp.float32, denom_mode="c_xtx", norm_mode="power1", power_v=p, power_steps=1),
                    (G, lam, pv),
                ),
            ])

        for name, fn, args in configs:
            stats = _bench_compiled(fn, args, warmup=10, iters=iters)
            rows.append({"m": m, "n": n, "r": r, "method": name, **stats})

    return {"rows": rows}


def run_all_pillar4() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    shapes = [
        [1024, 1024],
        [2048, 2048],
        [4096, 4096],
        [4096, 1024],
        [8192, 2048],
        [16384, 4096],
    ]
    # Distribute shapes across 6 TPU chips on our pod (1 shape per chip for zero thermal/memory interference!)
    shards = [{"shapes": [sh], "iters": 80} for sh in shapes]
    print(f"Dispatching {len(shards)} TPU v4 wall-clock microbenchmark shards...")
    t0 = time.perf_counter()
    res_list = run_32chip_shards("analysis/pillar4_tpu_bench.py", shards, job_tag="p4_bench", chips_per_slot=1)
    rows = [r for res in res_list for r in res["rows"]]
    print(f"Completed Pillar 4 benchmarks in {time.perf_counter() - t0:.1f}s")

    out_path = RESULTS_DIR / "pillar4_summary.json"
    with open(out_path, "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    print(f"Saved Pillar 4 results to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()
    if args.run_all:
        run_all_pillar4()
        return
    with open(args.config, "r") as f:
        cfg = json.load(f)
    res = run_bench_shard(cfg)
    with open(args.output, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
