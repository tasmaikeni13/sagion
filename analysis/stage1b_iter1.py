"""Stage 1B Iteration 1: Verify FANS-v1 on Pillar 1 (Static + Online) and Pillar 4 (TPU Latency)."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from analysis.cluster_runner import RESULTS_DIR, run_32chip_shards
from analysis.fans_v1 import FANS_V1_SCHEDULES, fans_v1_jax
from analysis.optimizers import muon_ns_jax
from analysis.pillar1_numerical import _solve_sagion_from_svd
from analysis.pillar4_tpu_bench import _bench_compiled
from analysis.polynomials import POLAR_EXPRESS_5_OFFICIAL
from analysis.spectra import generate_spectrum


def run_v1_static_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    cases = cfg["cases"]
    out_rows: list[dict[str, Any]] = []
    mat_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    jit_cache: dict[tuple[Any, ...], Any] = {}

    for c in cases:
        seed = int(c["seed"])
        m, n = int(c["m"]), int(c["n"])
        r = min(m, n)
        c_budget = float(c["c_budget"])
        kappa = c_budget * r
        spec_kind = c["spectrum"]
        K = int(c["K"])
        scale_factor = float(c.get("scale_factor", 1.0))

        mkey = (seed, m, n, spec_kind, scale_factor, c.get("low_rank", 0))
        if mkey not in mat_cache:
            rng = np.random.default_rng(seed)
            if spec_kind == "zero":
                G_np = np.zeros((m, n), dtype=np.float32)
                U = np.zeros((m, r), dtype=np.float64)
                sigma = np.zeros(r, dtype=np.float64)
                Vt = np.zeros((r, n), dtype=np.float64)
            else:
                sigma = generate_spectrum(
                    spec_kind,
                    r,
                    rng,
                    gamma=float(c.get("gamma", 1.0)),
                    spike_rank=int(c.get("spike_rank", 16)),
                    noise_std=float(c.get("noise_std", 0.05)),
                    cond=float(c.get("cond", 100.0)),
                    low_rank=int(c.get("low_rank", max(1, int(0.5 * kappa)))),
                ) * scale_factor
                U, _ = np.linalg.qr(rng.standard_normal((m, r)), mode="reduced")
                V, _ = np.linalg.qr(rng.standard_normal((n, r)), mode="reduced")
                Vt = V.T
                G_np = ((U * sigma[None, :]) @ Vt).astype(np.float32)
            mat_cache[mkey] = (G_np, U, sigma, Vt)

        G_np, U, sigma, Vt = mat_cache[mkey]
        exact = _solve_sagion_from_svd(U, sigma, Vt, kappa)
        X_star = exact["X_star"]
        lam_star = float(exact["lambda_star"])
        lam0 = max(lam_star, 1e-12 * max(1.0, float(np.linalg.norm(G_np))))

        key = (m, n, K)
        if key not in jit_cache:
            jit_cache[key] = jax.jit(
                lambda G_j, lam_j, kap_j: fans_v1_jax(
                    G_j, lam_j, kap_j, schedule=None, K=K,
                    compute_dtype=jnp.bfloat16, state_dtype=jnp.float32,
                    use_adaptive_poly=True, use_highest_fp32=False,
                )
            )

        lmo_j, lam_next_j, info_j = jit_cache[key](
            jnp.asarray(G_np, dtype=jnp.float32),
            jnp.asarray(lam0, dtype=jnp.float32),
            jnp.asarray(kappa, dtype=jnp.float32),
        )
        lmo_np = np.asarray(jax.device_get(lmo_j), dtype=np.float64)
        lam_next = float(jax.device_get(lam_next_j))
        info = {k: float(np.asarray(jax.device_get(v))) for k, v in info_j.items()}

        X_hat = -lmo_np
        x_star_norm = float(np.linalg.norm(X_star, ord="fro"))
        rel_err = float(np.linalg.norm(X_hat - X_star, ord="fro") / x_star_norm) if x_star_norm > 1e-12 else float(np.linalg.norm(X_hat - X_star, ord="fro"))
        lam_ratio = (lam_next / lam_star) if lam_star > 1e-15 else float("nan")

        out_rows.append(
            {
                **c,
                "r": r,
                "kappa": kappa,
                "lam_star": lam_star,
                "lam_next": lam_next,
                "lam_next_over_star": lam_ratio,
                "rel_frob_err": rel_err,
                "mu0": info["mu0"],
                "sigma_8": info["sigma_8"],
                "polar_trace_frac": info["polar_trace_frac"],
                "denom": info["denom"],
                "has_nan": bool(np.isnan(X_hat).any() or np.isnan(lam_next)),
            }
        )
    return {"mode": "v1_static", "rows": out_rows}


def run_v1_online_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    cases = cfg["cases"]
    out_rows: list[dict[str, Any]] = []

    for c in cases:
        seed = int(c["seed"])
        m, n = int(c["m"]), int(c["n"])
        r = min(m, n)
        c_budget = float(c["c_budget"])
        kappa = c_budget * r
        steps = int(c.get("steps", 2000))
        ema_alpha = float(c.get("ema_alpha", 0.05))
        K = int(c["K"])
        eval_every = int(c.get("eval_every", 200))

        rng = np.random.default_rng(seed)
        step_fn = jax.jit(
            lambda M_j, lam_j: fans_v1_jax(
                M_j, lam_j, kappa=kappa, schedule=None, K=K,
                compute_dtype=jnp.bfloat16, state_dtype=jnp.float32,
                use_adaptive_poly=True, use_highest_fp32=False,
            )
        )

        U_base, _ = np.linalg.qr(rng.standard_normal((m, r)), mode="reduced")
        V_base, _ = np.linalg.qr(rng.standard_normal((n, r)), mode="reduced")
        sigma_base = generate_spectrum("power_law", r, rng, gamma=1.0)
        Q_rot_u, _ = np.linalg.qr(rng.standard_normal((m, 4)), mode="reduced")

        M_np = np.zeros((m, n), dtype=np.float32)
        beta_k = math.sqrt(kappa * (2.0 - kappa / r))
        tilde_lam = 1.0 / beta_k

        rel_lmo_errs, lam_rel_errs, polar_fracs = [], [], []
        neg_denoms, nan_steps = 0, 0

        for t in range(steps):
            U_base = U_base + 0.015 * (Q_rot_u @ (Q_rot_u.T @ U_base))
            if t % 50 == 0:
                U_base, _ = np.linalg.qr(U_base, mode="reduced")
            cur_scale = 10.0 ** (3.0 * math.sin(2.0 * math.pi * t / 400.0))
            noise = rng.standard_normal((m, n)) * (0.3 / math.sqrt(max(m, n)))
            G_t = cur_scale * (((U_base * sigma_base[None, :]) @ V_base.T) + noise)
            M_np = G_t.astype(np.float32) if t == 0 else ((1.0 - ema_alpha) * M_np + ema_alpha * G_t).astype(np.float32)

            m_frob = float(np.linalg.norm(M_np))
            lam_t = tilde_lam * max(m_frob, 1e-12)
            lmo_j, lam_next_j, info_j = step_fn(jnp.asarray(M_np), jnp.asarray(lam_t, dtype=jnp.float32))
            lam_next = float(jax.device_get(lam_next_j))
            denom_val = float(jax.device_get(info_j["denom"]))
            p_frac = float(jax.device_get(info_j["polar_trace_frac"]))
            if denom_val <= 0.0:
                neg_denoms += 1
            if np.isnan(lam_next):
                nan_steps += 1
                break
            tilde_lam = lam_next / max(m_frob, 1e-12)

            if t % eval_every == 0 or t == steps - 1:
                lmo_np = np.asarray(jax.device_get(lmo_j), dtype=np.float64)
                U_e, s_e, Vt_e = np.linalg.svd(M_np, full_matrices=False)
                exact = _solve_sagion_from_svd(U_e, s_e, Vt_e, kappa)
                X_star = exact["X_star"]
                X_hat = -lmo_np
                rel_err = float(np.linalg.norm(X_hat - X_star, ord="fro") / max(np.linalg.norm(X_star, ord="fro"), 1e-12))
                lam_star = float(exact["lambda_star"])
                lam_err = abs(lam_next / lam_star - 1.0) if lam_star > 1e-15 else 0.0
                if t >= 100:
                    rel_lmo_errs.append(rel_err)
                    lam_rel_errs.append(lam_err)
                    polar_fracs.append(p_frac)

        out_rows.append(
            {
                **c,
                "kappa": kappa,
                "mean_rel_lmo_err": float(np.mean(rel_lmo_errs)) if rel_lmo_errs else float("nan"),
                "max_rel_lmo_err": float(np.max(rel_lmo_errs)) if rel_lmo_errs else float("nan"),
                "mean_lam_rel_err": float(np.mean(lam_rel_errs)) if lam_rel_errs else float("nan"),
                "max_lam_rel_err": float(np.max(lam_rel_errs)) if lam_rel_errs else float("nan"),
                "mean_polar_frac": float(np.mean(polar_fracs)) if polar_fracs else float("nan"),
                "neg_denom_count": neg_denoms,
                "nan_steps": nan_steps,
            }
        )
    return {"mode": "v1_online", "rows": out_rows}


def run_v1_bench_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    rows = []
    key = jax.random.PRNGKey(42)
    for m, n in cfg["shapes"]:
        r = min(m, n)
        kappa = 0.3 * r
        G = jax.random.normal(key, (m, n), dtype=jnp.bfloat16)
        lam = jnp.asarray(1.0, dtype=jnp.float32)
        G.block_until_ready()
        configs = [
            ("Muon-PolarExp5-bf16", lambda g: muon_ns_jax(g, POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01, compute_dtype=jnp.bfloat16, accum_dtype=jnp.float32), (G,)),
        ]
        for K in [3, 4, 5]:
            configs.append(
                (
                    f"FANS-v1-K{K}-fastMXU",
                    lambda g, l, kk=K: fans_v1_jax(g, l, kappa, schedule=None, K=kk, compute_dtype=jnp.bfloat16, state_dtype=jnp.float32, use_adaptive_poly=True, use_highest_fp32=False),
                    (G, lam),
                )
            )
        for name, fn, args in configs:
            stats = _bench_compiled(fn, args, warmup=10, iters=80)
            rows.append({"m": m, "n": n, "r": r, "method": name, **stats})
    return {"mode": "v1_bench", "rows": rows}


def run_all_iter1() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Static shards across shapes & spectra
    static_groups = []
    shapes = [(512, 512), (1024, 1024), (2048, 2048), (4096, 1024), (8192, 2048)]
    spectra_main = ["power_law", "power_law_noisy", "spiked", "two_scale_outlier", "ill_cond_exp", "flat"]
    for s_idx, (m, n) in enumerate(shapes):
        for spec in spectra_main:
            if (m, n) == (8192, 2048) and spec not in ("power_law_noisy", "two_scale_outlier", "flat"):
                continue
            grp = []
            for c_budget in ([0.3] if (m, n) == (8192, 2048) else [0.1, 0.3, 0.5]):
                for K in [3, 4, 5]:
                    grp.append({
                        "seed": 1000 + s_idx * 100 + abs(hash(spec)) % 97,
                        "m": m, "n": n, "c_budget": c_budget, "spectrum": spec, "K": K, "tag": "v1_s8_mm",
                    })
            static_groups.append(grp)
    static_groups.append([
        {"seed": 5001, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "low_rank", "low_rank": 100, "K": 4, "tag": "edge_lowrank"},
        {"seed": 5003, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "rank1", "K": 4, "tag": "edge_rank1"},
        {"seed": 5005, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "zero", "K": 4, "tag": "edge_zero"},
        {"seed": 5006, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "power_law_noisy", "scale_factor": 1e-6, "K": 4, "tag": "edge_1e-6"},
        {"seed": 5007, "m": 1024, "n": 1024, "c_budget": 0.3, "spectrum": "power_law_noisy", "scale_factor": 1e4, "K": 4, "tag": "edge_1e4"},
    ])
    shards = [{"mode": "v1_static", "cases": g} for g in static_groups]
    print(f"Dispatching FANS-v1 static tests ({sum(len(g) for g in static_groups)} cases across {len(shards)} shards)...")
    t0 = time.perf_counter()
    st_res = run_32chip_shards("analysis/stage1b_iter1.py", shards, job_tag="s1b_v1f_st", chips_per_slot=1)
    st_rows = [r for res in st_res for r in res["rows"]]
    print(f"FANS-v1 static done in {time.perf_counter() - t0:.1f}s")

    # Online trajectories (0 NaNs target!)
    on_shards = []
    for m, n in [(512, 512), (1024, 1024), (2048, 512)]:
        for c_budget in [0.15, 0.35]:
            for K in [3, 4, 5]:
                on_shards.append({
                    "mode": "v1_online",
                    "cases": [{
                        "seed": 7000 + m + int(c_budget * 100) + K,
                        "m": m, "n": n, "c_budget": c_budget, "K": K, "steps": 2000, "eval_every": 200,
                    }],
                })
    print(f"Dispatching {len(on_shards)} FANS-v1 2000-step online trajectories...")
    t0 = time.perf_counter()
    on_res = run_32chip_shards("analysis/stage1b_iter1.py", on_shards, job_tag="s1b_v1f_on", chips_per_slot=1)
    on_rows = [r for res in on_res for r in res["rows"]]
    print(f"FANS-v1 online done in {time.perf_counter() - t0:.1f}s")

    # TPU latency benchmark
    b_shards = [{"mode": "v1_bench", "shapes": [sh]} for sh in [[1024, 1024], [2048, 2048], [4096, 4096], [4096, 1024], [8192, 2048], [16384, 4096]]]
    print("Dispatching FANS-v1 TPU latency microbenchmarks...")
    b_res = run_32chip_shards("analysis/stage1b_iter1.py", b_shards, job_tag="s1b_v1f_b", chips_per_slot=1)
    b_rows = [r for res in b_res for r in res["rows"]]

    out_path = RESULTS_DIR / "stage1b_iter1_fast_summary.json"
    with open(out_path, "w") as f:
        json.dump({"static": st_rows, "online": on_rows, "bench": b_rows}, f, indent=2)
    print(f"Saved Stage 1B Iter 1 summary to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()
    if args.run_all:
        run_all_iter1()
        return
    with open(args.config, "r") as f:
        cfg = json.load(f)
    mode = cfg["mode"]
    if mode == "v1_static":
        res = run_v1_static_shard(cfg)
    elif mode == "v1_online":
        res = run_v1_online_shard(cfg)
    elif mode == "v1_bench":
        res = run_v1_bench_shard(cfg)
    else:
        raise ValueError(mode)
    with open(args.output, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
