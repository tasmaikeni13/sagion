"""Storage-aware 1B-token hyperparameter sweep orchestrator (4 Muon + 4 SAGION arms) on 32 TPUs."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from llm.analyze import plot_sweep
from llm.cluster import (
    REPO_ROOT,
    check_worker_disk,
    cleanup_checkpoints_everywhere,
    fetch_dir_from_any_worker,
    launch_32tpu_job,
)

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "sweep"


def build_sweep_arms(batch_per_chip: int = 4, seq_len: int = 2048) -> list[dict[str, Any]]:
    tokens_per_step = 32 * batch_per_chip * seq_len
    total_steps = (1_000_000_000 + tokens_per_step - 1) // tokens_per_step  # ~1.007B tokens
    # Round nicely to multiple of 60 for clean eval cadence
    total_steps = ((total_steps + 59) // 60) * 60
    warmup_steps = max(total_steps // 20, 50)
    eval_every = max(total_steps // 16, 120)
    ckpt_every = max(total_steps // 2, 1000)

    base = {
        "split": "1b",
        "seed": 42,
        "seq_len": seq_len,
        "batch_per_chip": batch_per_chip,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "log_every": 40,
        "eval_every": eval_every,
        "eval_steps": 64,
        "ckpt_every": ckpt_every,
        "aux_lr": 8e-4,
        "min_lr_ratio": 0.1,
    }

    arms = [
        # Interleaved 4 Muon + 4 SAGION arms so direct pairs complete early in the sweep
        {
            **base,
            "run_name": "sweep_m2_pe5_lr015_wd02",
            "family": "muon",
            "label": "Muon-PE5 (lr=0.015, wd=0.02)",
            "extra_args": ["--opt-type", "muon", "--muon-poly", "polar_express_5", "--lr", "0.015", "--wd", "0.02"],
        },
        {
            **base,
            "run_name": "sweep_s1_sagion_c25_85_lr015_wd02",
            "family": "sagion",
            "label": "SAGION (c=0.25..0.85, K=6, lr=0.015, wd=0.02)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-min", "0.25", "--c-max", "0.85",
                "--rho-half", "0.025", "--no-rms-match", "--lr", "0.015", "--wd", "0.02",
            ],
        },
        {
            **base,
            "run_name": "sweep_m3_pe5_lr025_wd05",
            "family": "muon",
            "label": "Muon-PE5 (lr=0.025, wd=0.05)",
            "extra_args": ["--opt-type", "muon", "--muon-poly", "polar_express_5", "--lr", "0.025", "--wd", "0.05"],
        },
        {
            **base,
            "run_name": "sweep_s2_sagion_c25_85_lr025_wd05",
            "family": "sagion",
            "label": "SAGION (c=0.25..0.85, K=6, lr=0.025, wd=0.05)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-min", "0.25", "--c-max", "0.85",
                "--rho-half", "0.025", "--no-rms-match", "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            **base,
            "run_name": "sweep_m1_pe5_lr008_wd02",
            "family": "muon",
            "label": "Muon-PE5 (lr=0.008, wd=0.02)",
            "extra_args": ["--opt-type", "muon", "--muon-poly", "polar_express_5", "--lr", "0.008", "--wd", "0.02"],
        },
        {
            **base,
            "run_name": "sweep_s3_sagion_c50_lr020_wd02",
            "family": "sagion",
            "label": "SAGION (c=0.50, K=6, lr=0.020, wd=0.02)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-min", "0.50", "--c-max", "0.50",
                "--no-rms-match", "--lr", "0.020", "--wd", "0.02",
            ],
        },
        {
            **base,
            "run_name": "sweep_m4_ns5_lr015_wd01",
            "family": "muon",
            "label": "Muon-NS5 (lr=0.015, wd=0.01)",
            "extra_args": ["--opt-type", "muon", "--muon-poly", "jordan_5", "--lr", "0.015", "--wd", "0.01"],
        },
        {
            **base,
            "run_name": "sweep_s4_sagion_c80_lr015_wd02",
            "family": "sagion",
            "label": "SAGION (c=0.80, K=6, lr=0.015, wd=0.02)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-min", "0.80", "--c-max", "0.80",
                "--no-rms-match", "--lr", "0.015", "--wd", "0.02",
            ],
        },
    ]
    return arms


def _summarize_arm(arm: dict[str, Any], s: dict[str, Any]) -> dict[str, Any]:
    last_t = s["train_history"][-1] if s.get("train_history") else {}
    return {
        "run_name": arm["run_name"],
        "family": arm["family"],
        "label": arm["label"],
        "total_tokens": s["total_tokens"],
        "total_train_wall_sec": s["total_train_wall_sec"],
        "steady_ms_per_step": s["steady_ms_per_step"],
        "steady_tokens_per_sec": s["steady_tokens_per_sec"],
        "mfu_pct_exact_causal": s["mfu_pct_exact_causal"],
        "final_val_loss": s["final_val_loss"],
        "final_val_ppl": s["final_val_ppl"],
        "best_val_loss": s["best_val_loss"],
        "final_c_t_mean": last_t.get("c_t_mean"),
        "final_rho_bar_mean": last_t.get("rho_bar_mean"),
        "final_polar_frac_mean": last_t.get("polar_frac_mean"),
        "final_denom_min": last_t.get("denom_min"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-per-chip", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of run_name values")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    arms = build_sweep_arms(batch_per_chip=args.batch_per_chip, seq_len=args.seq_len)
    if args.arms:
        wanted = set(args.arms)
        arms = [a for a in arms if a["run_name"] in wanted]

    sweep_status_path = RESULTS_DIR / "sweep_status.json"
    sweep_summary_path = RESULTS_DIR / "sweep_summary.json"
    completed_rows: list[dict[str, Any]] = []

    print(f"=== Starting 1B-Token Sweep ({len(arms)} arms, batch_per_chip={args.batch_per_chip}) ===", flush=True)
    t_all = time.perf_counter()

    for idx, arm in enumerate(arms):
        run_name = arm["run_name"]
        run_dir = RESULTS_DIR / run_name
        summary_file = run_dir / "summary.json"

        disk_pre = check_worker_disk(min_free_gb=15.0)
        print(
            f"\n>>> [{idx + 1}/{len(arms)}] {run_name} ({arm['label']}) | "
            f"min_worker_free={min(v['avail_gb'] for v in disk_pre.values()):.1f} GB",
            flush=True,
        )

        with open(sweep_status_path, "w") as f:
            json.dump(
                {
                    "state": "running",
                    "current_arm_idx": idx + 1,
                    "total_arms": len(arms),
                    "current_run_name": run_name,
                    "completed": completed_rows,
                    "disk_free_gb": {k: v["avail_gb"] for k, v in disk_pre.items()},
                },
                f,
                indent=2,
            )

        if args.skip_existing and summary_file.exists():
            print(f"[sweep] Skipping existing completed arm {run_name}", flush=True)
            with open(summary_file, "r") as f:
                s = json.load(f)
        else:
            cleanup_checkpoints_everywhere()
            cli = [
                "--run-name", run_name,
                "--split", arm["split"],
                "--seed", str(arm["seed"]),
                "--seq-len", str(arm["seq_len"]),
                "--batch-per-chip", str(arm["batch_per_chip"]),
                "--total-steps", str(arm["total_steps"]),
                "--warmup-steps", str(arm["warmup_steps"]),
                "--log-every", str(arm["log_every"]),
                "--eval-every", str(arm["eval_every"]),
                "--eval-steps", str(arm["eval_steps"]),
                "--ckpt-every", str(arm["ckpt_every"]),
                "--aux-lr", str(arm["aux_lr"]),
                "--min-lr-ratio", str(arm["min_lr_ratio"]),
                "--save-ckpt",
                "--delete-ckpt-on-finish",
                *arm["extra_args"],
            ]
            launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=7200)
            host_written = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
            if host_written is None:
                raise RuntimeError(f"Missing summary.json after arm {run_name}")
            with open(summary_file, "r") as f:
                s = json.load(f)
            # Storage hygiene: ensure checkpoints are removed across all 8 workers before next arm
            cleanup_checkpoints_everywhere()

        row = _summarize_arm(arm, s)
        completed_rows.append(row)
        disk_post = check_worker_disk(min_free_gb=15.0)
        print(
            f"<<< Completed {run_name}: val_loss={row['final_val_loss']:.4f}, ppl={row['final_val_ppl']:.2f}, "
            f"wall={row['total_train_wall_sec']:.1f}s, MFU={row['mfu_pct_exact_causal']:.1f}%, "
            f"min_worker_free={min(v['avail_gb'] for v in disk_post.values()):.1f} GB",
            flush=True,
        )
        with open(sweep_summary_path, "w") as f:
            json.dump({"arms": completed_rows}, f, indent=2)

    muon_rows = sorted([r for r in completed_rows if r["family"] == "muon"], key=lambda r: r["final_val_loss"])
    sagion_rows = sorted([r for r in completed_rows if r["family"] == "sagion"], key=lambda r: r["final_val_loss"])
    final_summary = {
        "total_sweep_wall_sec": time.perf_counter() - t_all,
        "arms": completed_rows,
        "best_muon": muon_rows[0] if muon_rows else None,
        "best_sagion": sagion_rows[0] if sagion_rows else None,
    }
    with open(sweep_summary_path, "w") as f:
        json.dump(final_summary, f, indent=2)
    with open(sweep_status_path, "w") as f:
        json.dump({"state": "completed", **final_summary}, f, indent=2)
    try:
        plot_sweep()
    except Exception as exc:
        print(f"[sweep] Warning: plot_sweep failed: {exc}", flush=True)
    print("\n=== 1B-TOKEN SWEEP COMPLETE ===", flush=True)
    print(json.dumps(final_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
