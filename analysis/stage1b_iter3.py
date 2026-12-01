"""Stage 1B Iteration 3: Calibrated Adaptive Budget, Pure Low-c vs High-c Pareto Sweep,
K=3 Wall-Clock Compute-Matched Comparison, and End-to-End TPU Throughput Benchmark.
Shares exact Tasks 1-3 benchmark implementations with Iteration 2."""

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
from analysis.fans_v1 import fans_v1_jax
from analysis.optimizers import fmuon_jax, muon_ns_jax
from analysis.polynomials import JORDAN_MUON_5, POLAR_EXPRESS_5_OFFICIAL
from analysis.stage1b_iter2 import (
    _fine_lr_grid,
    run_mlp_iter2,
    run_quadratics_iter2,
    run_transformer_iter2,
)


def make_iter3_optimizer(opt_name: str, opt_cfg: dict[str, Any]):
    """Build (init_ps(W), step_lmo(G_t, M_prev, M_cur, ps, t)) for Iteration 3."""
    if opt_name in ("muon_ns5", "muon_pe5", "fmuon", "norm_sgd"):
        def init_ps(W):
            return {"lam": jnp.asarray(1.0, dtype=jnp.float32), "rho": jnp.asarray(0.5, dtype=jnp.float32)}

        if opt_name == "muon_ns5":
            fn = lambda M: muon_ns_jax(M, (JORDAN_MUON_5,) * 5)
        elif opt_name == "muon_pe5":
            fn = lambda M: muon_ns_jax(M, POLAR_EXPRESS_5_OFFICIAL, frob_safety=1.01)
        elif opt_name == "fmuon":
            om = float(opt_cfg.get("omega", 0.25))
            fn = lambda M: fmuon_jax(M, omega=om, rho=1.0, schedule=POLAR_EXPRESS_5_OFFICIAL)
        else:
            def fn(M):
                mf = jnp.linalg.norm(M.astype(jnp.float32))
                return jnp.where(mf > 1e-12, -M.astype(jnp.float32) / mf, jnp.zeros_like(M, dtype=jnp.float32))

        def step_lmo(G_t, M_prev, M_cur, ps, t):
            return fn(M_cur), ps

        return init_ps, step_lmo

    if opt_name == "fans_v1":
        c_budget = float(opt_cfg["c_budget"])
        K = int(opt_cfg.get("K", 4))

        def init_ps(W):
            r = min(W.shape)
            kap = c_budget * r
            beta = math.sqrt(kap * (2.0 - kap / r))
            return {"lam": jnp.asarray(1.0 / beta, dtype=jnp.float32), "rho": jnp.asarray(0.05, dtype=jnp.float32)}

        def step_lmo(G_t, M_prev, M_cur, ps, t):
            r = min(M_cur.shape)
            kap = c_budget * float(r)
            m_frob = jnp.linalg.norm(M_cur.astype(jnp.float32))
            lam_t = ps["lam"] * jnp.maximum(m_frob, 1e-12)
            lmo, lam_next, _ = fans_v1_jax(M_cur, lam_t, kappa=kap, K=K)
            new_tilde = jnp.where(m_frob > 1e-12, lam_next / jnp.maximum(m_frob, 1e-12), ps["lam"])
            return lmo, {"lam": new_tilde, "rho": ps["rho"]}

        return init_ps, step_lmo

    if opt_name in ("ada_sagion_wide", "ada_sagion_bal", "ada_sagion_f"):
        c_min = float(opt_cfg.get("c_min", 0.05 if opt_name != "ada_sagion_bal" else 0.25))
        c_max = float(opt_cfg.get("c_max", 0.85))
        K = int(opt_cfg.get("K", 4))
        rho_half = float(opt_cfg.get("rho_half", 0.025))
        omega_max = float(opt_cfg.get("omega_max", 0.20 if opt_name == "ada_sagion_f" else 0.0))
        c_blend = float(opt_cfg.get("c_blend", 0.20))

        def init_ps(W):
            r = min(W.shape)
            kap0 = 0.5 * (c_min + c_max) * r
            beta0 = math.sqrt(kap0 * (2.0 - kap0 / r))
            return {"lam": jnp.asarray(1.0 / beta0, dtype=jnp.float32), "rho": jnp.asarray(rho_half, dtype=jnp.float32)}

        def step_lmo(G_t, M_prev, M_cur, ps, t):
            r = min(M_cur.shape)
            g_f = jnp.linalg.norm(G_t.astype(jnp.float32))
            mp_f = jnp.linalg.norm(M_prev.astype(jnp.float32))
            dot_gm = jnp.sum(G_t.astype(jnp.float32) * M_prev.astype(jnp.float32))
            rho_inst = jnp.where(t > 0, jnp.clip(dot_gm / jnp.maximum(g_f * mp_f, 1e-12), -1.0, 1.0), rho_half)
            rho_bar = 0.95 * ps["rho"] + 0.05 * rho_inst

            pos_rho = jnp.maximum(rho_bar, 0.0)
            z_t = pos_rho / (pos_rho + rho_half)
            c_t = c_min + (c_max - c_min) * z_t
            kap_t = c_t * float(r)

            m_frob = jnp.linalg.norm(M_cur.astype(jnp.float32))
            lam_t = ps["lam"] * jnp.maximum(m_frob, 1e-12)
            lmo, lam_next, _ = fans_v1_jax(M_cur, lam_t, kappa=kap_t, K=K)
            new_tilde = jnp.where(m_frob > 1e-12, lam_next / jnp.maximum(m_frob, 1e-12), ps["lam"])

            if omega_max > 0.0:
                om_t = omega_max * jnp.clip((c_blend - c_t) / jnp.maximum(c_blend - c_min, 1e-6), 0.0, 1.0)
                beta_t = jnp.sqrt(kap_t * (2.0 - c_t))
                g_dir = jnp.where(m_frob > 1e-12, -M_cur.astype(jnp.float32) / jnp.maximum(m_frob, 1e-12), jnp.zeros_like(M_cur, dtype=jnp.float32))
                lmo = (1.0 - om_t) * lmo + om_t * beta_t * g_dir

            return lmo, {"lam": new_tilde, "rho": rho_bar}

        return init_ps, step_lmo

    raise ValueError(f"Unknown iter3 optimizer: {opt_name}")


def run_all_iter3() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fine_base = [0.002, 0.0035, 0.006, 0.01, 0.018, 0.032, 0.056, 0.1, 0.18]

    opt_suite = [
        ("muon_ns5", {}),
        ("muon_pe5", {}),
        ("fmuon", {"omega": 0.25}),
        ("fans_v1", {"c_budget": 0.05, "K": 4}),
        ("fans_v1", {"c_budget": 0.35, "K": 4}),
        ("fans_v1", {"c_budget": 0.35, "K": 3}),
        ("fans_v1", {"c_budget": 0.80, "K": 3}),
        ("fans_v1", {"c_budget": 0.85, "K": 4}),
        ("ada_sagion_wide", {"c_min": 0.05, "c_max": 0.85, "K": 4, "rho_half": 0.025}),
        ("ada_sagion_bal", {"c_min": 0.25, "c_max": 0.85, "K": 4, "rho_half": 0.025}),
        ("ada_sagion_f", {"c_min": 0.05, "c_max": 0.85, "K": 4, "rho_half": 0.025, "omega_max": 0.20, "c_blend": 0.20}),
        ("adamw", {}),
    ]

    shards: list[dict[str, Any]] = []
    # Exact Task 1 (4 regimes)
    for regime in ["stationary_low_snr", "annealing_snr", "heavy_tailed", "shifting_subspace"]:
        for opt_name, opt_cfg in opt_suite:
            shards.append({
                "mode": "task1_quadratics", "d": 512, "steps": 500, "regime": regime,
                "opt_name": opt_name, "opt_cfg": opt_cfg,
                "lr_grid": _fine_lr_grid(opt_name, opt_cfg, fine_base),
                "tune_seeds": [1, 2], "eval_seeds": list(range(101, 117)),
            })

    # Exact Task 2: Deep Linear (512) + SwiGLU (256..2048)
    for d, aspect, arch in [(512, 1, "deep_linear"), (256, 4, "swiglu"), (512, 4, "swiglu"), (1024, 4, "swiglu"), (2048, 4, "swiglu")]:
        for opt_name, opt_cfg in opt_suite:
            shards.append({
                "mode": "task2_mlp_mup", "d": d, "aspect": aspect, "arch": arch,
                "steps": 350, "batch_size": 64, "label_noise": 0.35,
                "opt_name": opt_name, "opt_cfg": opt_cfg,
                "lr_grid": _fine_lr_grid(opt_name, opt_cfg, fine_base),
                "tune_seeds": [11, 12], "eval_seeds": list(range(201, 213)),
            })

    # Wall-clock-matched K=3 (400 steps <= 350 steps * 9.82ms / 8.20ms = 419 steps) at d=2048
    for oname, ocfg in [("fans_v1", {"c_budget": 0.35, "K": 3}), ("fans_v1", {"c_budget": 0.80, "K": 3})]:
        shards.append({
            "mode": "task2_mlp_mup", "d": 2048, "aspect": 4, "arch": "swiglu",
            "steps": 400, "batch_size": 64, "label_noise": 0.35,
            "opt_name": oname, "opt_cfg": {**ocfg, "wall_matched": True},
            "lr_grid": _fine_lr_grid(oname, ocfg, fine_base),
            "tune_seeds": [11, 12], "eval_seeds": list(range(201, 213)),
        })

    cache_path = RESULTS_DIR / "stage1b_iter3_t3_e2e_cache.json"
    if not cache_path.exists():
        for d, noise in [(256, 0.40), (256, 2.00), (512, 0.40)]:
            for opt_name, opt_cfg in opt_suite:
                shards.append({
                    "mode": "task3_transformer", "d": d, "steps": 350, "label_noise": noise,
                    "opt_name": opt_name, "opt_cfg": opt_cfg,
                    "lr_grid": _fine_lr_grid(opt_name, opt_cfg, fine_base),
                    "tune_seeds": [21, 22], "eval_seeds": list(range(301, 313)),
                })

    shards.sort(key=lambda x: (-x.get("d", 0), x["mode"]))
    print(f"Dispatching {len(shards)} corrected Stage 1B Iteration 3 shards across 32 TPU slots...")
    t0 = time.perf_counter()
    res_list = run_32chip_shards("analysis/stage1b_iter3.py", shards, job_tag="s1b_i3", chips_per_slot=1, skip_existing=True)
    if cache_path.exists():
        with open(cache_path, "r") as f:
            res_list.extend(json.load(f)["rows"])
    print(f"Stage 1B Iteration 3 done in {time.perf_counter() - t0:.1f}s ({len(res_list)} total rows)")

    out_path = RESULTS_DIR / "stage1b_iter3_summary.json"
    with open(out_path, "w") as f:
        json.dump({"rows": res_list}, f, indent=2)
    print(f"Saved Stage 1B Iteration 3 results to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()
    if args.run_all:
        run_all_iter3()
        return
    with open(args.config, "r") as f:
        cfg = json.load(f)
    mode = cfg["mode"]
    if mode == "task1_quadratics":
        res = run_quadratics_iter2(cfg, make_opt_fn=make_iter3_optimizer)
    elif mode == "task2_mlp_mup":
        res = run_mlp_iter2(cfg, make_opt_fn=make_iter3_optimizer)
    elif mode == "task3_transformer":
        res = run_transformer_iter2(cfg, make_opt_fn=make_iter3_optimizer)
        res["label_noise"] = cfg["label_noise"]
    else:
        raise ValueError(mode)
    with open(args.output, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
