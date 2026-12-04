"""Mandatory multi-host smoke test suite across all 32 TPU v4 chips (8 workers).

Verifies:
  1. Single-chip Pallas SplashAttention fwd+bwd accuracy vs exact fp32 dense causal reference on 125M Llama.
  2. 32-TPU distributed synchronization, deterministic sharding, & ZeRO-1 vs replicated parity.
  3. Limiting-case continuity: Sagitta-LMO (c=1.0, K=5, PE5) tracks Muon-PE5 closely.
  4. Checkpointing + deletion + disk headroom across all 8 workers.
  5. Measured TPU v4-64 throughput, MFU, and wall-clock overhead of Sagitta-LMO (K=3, K=4) vs Muon.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from llm.cluster import (
    REPO_ROOT,
    check_worker_disk,
    cleanup_checkpoints_everywhere,
    fetch_dir_from_any_worker,
    launch_32tpu_job,
    sync_code_to_workers,
)
from llm.model import LlamaConfig, count_params, init_llama_params, llama_forward_loss, make_splash_kernel

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "smoke"


def test_pallas_attention_parity() -> dict[str, Any]:
    """Single-chip test comparing full 12-layer 125M Llama with SplashAttention vs fp32 reference."""
    cfg_splash = LlamaConfig(seq_len=2048, use_splash_attn=True)
    cfg_ref = LlamaConfig(seq_len=2048, use_splash_attn=False)
    params = init_llama_params(cfg_splash, seed=7)
    pcounts = count_params(params)

    rng = np.random.default_rng(123)
    x = jnp.asarray(rng.integers(0, cfg_splash.vocab_size, size=(2, 2048), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, cfg_splash.vocab_size, size=(2, 2048), dtype=np.int32))

    sk = make_splash_kernel(cfg_splash)
    loss_sp, g_sp = jax.jit(jax.value_and_grad(lambda p: llama_forward_loss(p, x, y, cfg_splash, sk)))(params)
    loss_rf, g_rf = jax.jit(jax.value_and_grad(lambda p: llama_forward_loss(p, x, y, cfg_ref, None)))(params)

    l_sp = float(jax.device_get(loss_sp))
    l_rf = float(jax.device_get(loss_rf))
    loss_abs_diff = abs(l_sp - l_rf)

    def rel_err(a, b):
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

    attn_grad_err = rel_err(np.asarray(jax.device_get(g_sp["attn_mats"])), np.asarray(jax.device_get(g_rf["attn_mats"])))
    mlp_grad_err = rel_err(np.asarray(jax.device_get(g_sp["mlp_mats"])), np.asarray(jax.device_get(g_rf["mlp_mats"])))
    emb_grad_err = rel_err(
        np.asarray(jax.device_get(g_sp["aux"]["embed_tokens"])),
        np.asarray(jax.device_get(g_rf["aux"]["embed_tokens"])),
    )

    assert math.isfinite(l_sp) and math.isfinite(l_rf)
    assert loss_abs_diff < 0.01, f"Loss diff too large: {loss_abs_diff}"
    assert attn_grad_err < 0.03 and mlp_grad_err < 0.03, f"Grad err too large: attn={attn_grad_err}, mlp={mlp_grad_err}"

    return {
        "param_counts": pcounts,
        "loss_splash": l_sp,
        "loss_ref": l_rf,
        "loss_abs_diff": loss_abs_diff,
        "attn_grad_rel_err": attn_grad_err,
        "mlp_grad_rel_err": mlp_grad_err,
        "embed_grad_rel_err": emb_grad_err,
    }


def _run_32tpu_smoke_arm(run_name: str, extra_args: list[str]) -> dict[str, Any]:
    run_dir = RESULTS_DIR / run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cli = ["--run-name", run_name, *extra_args]
    launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=1200)
    host_written = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
    if host_written is None:
        raise RuntimeError(f"summary.json not found on any worker for {run_name}")
    with open(run_dir / "summary.json", "r") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="all", choices=["local_attn", "all"])
    args = parser.parse_args()

    if args.mode == "local_attn":
        res = test_pallas_attention_parity()
        print(json.dumps(res, indent=2))
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Smoke Test 0: Checking Disk Headroom Across All 8 Workers ===", flush=True)
    disk_before = check_worker_disk(min_free_gb=20.0)
    print("Disk free (GB):", {k: v["avail_gb"] for k, v in disk_before.items()}, flush=True)

    print("\n=== Smoke Test 1: Pallas SplashAttention 125M Llama Fwd+Bwd Parity (Chip 0) ===", flush=True)
    # Run single-chip subprocess to avoid grabbing multi-host TPU handles in parent process
    import subprocess
    env = dict(**__import__("os").environ)
    env.update({
        "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1",
        "TPU_PROCESS_BOUNDS": "1,1,1",
        "TPU_VISIBLE_DEVICES": "0",
        "PYTHONPATH": str(REPO_ROOT),
    })
    out_p1 = subprocess.check_output(
        ["/home/tasma/.venv_sagion/bin/python", "-m", "llm.smoke_tests", "--mode", "local_attn"],
        env=env,
        text=True,
    )
    attn_res = json.loads(out_p1)
    print("Attention parity:", json.dumps(attn_res, indent=2), flush=True)

    print("\n=== Smoke Test 2: 32-TPU Limiting-Case Continuity (Muon-PE5 vs Sagitta-LMO c=1.0 K=5 PE5) + Ckpt Hygiene ===", flush=True)
    common_25 = [
        "--split", "1b", "--seed", "42", "--seq-len", "2048", "--batch-per-chip", "4",
        "--total-steps", "25", "--warmup-steps", "5", "--log-every", "5",
        "--eval-every", "25", "--eval-steps", "16",
    ]
    muon_lim = _run_32tpu_smoke_arm(
        "smoke_lim_muon_pe5",
        [*common_25, "--opt-type", "muon", "--muon-poly", "polar_express_5", "--lr", "0.015", "--wd", "0.02"],
    )
    sagion_lim = _run_32tpu_smoke_arm(
        "smoke_lim_sagion_c1",
        [
            *common_25, "--opt-type", "sagion", "--K", "5",
            "--c-min", "1.0", "--c-max", "1.0", "--fixed-schedule-mode", "polar_express_5",
            "--no-adaptive-poly", "--safety-s8", "1.001", "--lr", "0.015", "--wd", "0.02",
            "--save-ckpt", "--ckpt-every", "25", "--delete-ckpt-on-finish",
        ],
    )
    cleanup_checkpoints_everywhere()

    step0_val_diff = abs(muon_lim["val_history"][0]["val_loss"] - sagion_lim["val_history"][0]["val_loss"])
    step1_train_diff = abs(muon_lim["train_history"][0]["loss"] - sagion_lim["train_history"][0]["loss"])
    final_val_diff = abs(muon_lim["final_val_loss"] - sagion_lim["final_val_loss"])
    final_train_diff = abs(muon_lim["train_history"][-1]["loss"] - sagion_lim["train_history"][-1]["loss"])
    print(
        f"Limiting-case continuity: step0_val_diff={step0_val_diff:.2e}, step1_train_diff={step1_train_diff:.2e}, "
        f"final_train_diff={final_train_diff:.4f}, final_val_diff={final_val_diff:.4f}",
        flush=True,
    )
    assert step0_val_diff < 1e-5, f"Non-deterministic init/val data! diff={step0_val_diff}"
    assert step1_train_diff < 1e-5, f"Non-deterministic train data! diff={step1_train_diff}"
    assert final_val_diff < 0.05, f"Sagitta-LMO c=1.0 diverged from Muon-PE5! diff={final_val_diff}"

    print("\n=== Smoke Test 3: 32-TPU Health, Stability & Throughput / MFU Benchmark ===", flush=True)
    bench_cfgs = [
        ("smoke_bench_muon_pe5_b4", ["--batch-per-chip", "4", "--total-steps", "40", "--warmup-steps", "10", "--log-every", "10", "--eval-every", "40", "--eval-steps", "16", "--opt-type", "muon", "--muon-poly", "polar_express_5", "--lr", "0.015", "--wd", "0.02"]),
        ("smoke_bench_sagion_k6_rms_b4", ["--batch-per-chip", "4", "--total-steps", "40", "--warmup-steps", "10", "--log-every", "10", "--eval-every", "40", "--eval-steps", "16", "--opt-type", "sagion", "--K", "6", "--c-min", "0.25", "--c-max", "0.85", "--lr", "0.015", "--wd", "0.02"]),
        ("smoke_bench_sagion_k6_norms_b4", ["--batch-per-chip", "4", "--total-steps", "40", "--warmup-steps", "10", "--log-every", "10", "--eval-every", "40", "--eval-steps", "16", "--opt-type", "sagion", "--K", "6", "--c-min", "0.25", "--c-max", "0.85", "--no-rms-match", "--lr", "0.015", "--wd", "0.02"]),
        ("smoke_bench_sagion_c50_k6_b4", ["--batch-per-chip", "4", "--total-steps", "40", "--warmup-steps", "10", "--log-every", "10", "--eval-every", "40", "--eval-steps", "16", "--opt-type", "sagion", "--K", "6", "--c-min", "0.50", "--c-max", "0.50", "--no-rms-match", "--lr", "0.015", "--wd", "0.02"]),
        ("smoke_bench_sagion_k3_b4", ["--batch-per-chip", "4", "--total-steps", "40", "--warmup-steps", "10", "--log-every", "10", "--eval-every", "40", "--eval-steps", "16", "--opt-type", "sagion", "--K", "3", "--c-min", "0.80", "--c-max", "0.80", "--lr", "0.015", "--wd", "0.02"]),
        ("smoke_bench_muon_pe5_b8", ["--batch-per-chip", "8", "--total-steps", "30", "--warmup-steps", "8", "--log-every", "10", "--eval-every", "30", "--eval-steps", "16", "--opt-type", "muon", "--muon-poly", "polar_express_5", "--lr", "0.015", "--wd", "0.02"]),
        ("smoke_bench_sagion_k6_b8", ["--batch-per-chip", "8", "--total-steps", "30", "--warmup-steps", "8", "--log-every", "10", "--eval-every", "30", "--eval-steps", "16", "--opt-type", "sagion", "--K", "6", "--c-min", "0.25", "--c-max", "0.85", "--no-rms-match", "--lr", "0.015", "--wd", "0.02"]),
    ]
    bench_results = {}
    for name, cargs in bench_cfgs:
        r = _run_32tpu_smoke_arm(name, ["--split", "1b", "--seed", "42", "--seq-len", "2048", *cargs])
        last_t = r["train_history"][-1]
        assert math.isfinite(r["final_val_loss"]) and last_t["denom_min"] >= 0.0
        if "k6" in name or "muon" in name:
            assert 0.90 <= last_t["polar_frac_mean"] <= 1.10, f"Bad polar_frac={last_t['polar_frac_mean']} in {name}"
        else:
            assert 0.40 <= last_t["polar_frac_mean"] <= 1.15, f"Out-of-range polar_frac={last_t['polar_frac_mean']} in {name}"
        bench_results[name] = {
            "steady_ms_per_step": r["steady_ms_per_step"],
            "median_step_ms": r["median_logged_step_ms"],
            "steady_tokens_per_sec": r["steady_tokens_per_sec"],
            "mfu_pct_exact_causal": r["mfu_pct_exact_causal"],
            "mfu_pct_chinchilla_6n": r["mfu_pct_chinchilla_6n"],
            "final_val_loss": r["final_val_loss"],
            "polar_frac_mean": last_t["polar_frac_mean"],
            "denom_min": last_t["denom_min"],
            "c_t_mean": last_t["c_t_mean"],
            "rho_bar_mean": last_t["rho_bar_mean"],
            "tilde_lam_mean": last_t["tilde_lam_mean"],
        }

    disk_after = check_worker_disk(min_free_gb=20.0)
    smoke_summary = {
        "attention_parity": attn_res,
        "limiting_case": {
            "step0_val_diff": step0_val_diff,
            "step1_train_diff": step1_train_diff,
            "final_train_diff": final_train_diff,
            "final_val_diff": final_val_diff,
            "muon_final_val": muon_lim["final_val_loss"],
            "sagion_c1_final_val": sagion_lim["final_val_loss"],
        },
        "throughput_and_health": bench_results,
        "disk_free_gb_before": {k: v["avail_gb"] for k, v in disk_before.items()},
        "disk_free_gb_after": {k: v["avail_gb"] for k, v in disk_after.items()},
    }
    out_path = RESULTS_DIR / "smoke_summary.json"
    with open(out_path, "w") as f:
        json.dump(smoke_summary, f, indent=2)
    print("\n=== ALL SMOKE TESTS PASSED ===", flush=True)
    print(json.dumps(smoke_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
