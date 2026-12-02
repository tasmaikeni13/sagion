"""Storage-aware 3B-token main run orchestrator (best Muon vs best SAGION from 1B sweep).

NOTE: Must only be executed after the 1B sweep completes and is explicitly authorized.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from llm.cluster import (
    REPO_ROOT,
    VENV_PYTHON,
    check_worker_disk,
    cleanup_checkpoints_everywhere,
    fetch_dir_from_any_worker,
    launch_32tpu_job,
)
from llm.run_sweep import build_sweep_arms

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "main"
DATA_DIR = REPO_ROOT / "data"


def ensure_3b_split() -> None:
    meta_3b = DATA_DIR / "train_3b" / "meta.json"
    if meta_3b.exists():
        return
    print("[main] Preparing non-overlapping 3B-token FineWeb-Edu split...", flush=True)
    subprocess.run(
        [VENV_PYTHON, "-u", "-m", "llm.prepare_data", "--splits", "3b", "--num-workers", "128"],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT), **__import__("os").environ},
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--muon-arm", default=None, help="Run name of Muon arm from sweep (defaults to best_muon)")
    parser.add_argument("--sagion-arm", default=None, help="Run name of SAGION arm from sweep (defaults to best_sagion)")
    parser.add_argument("--batch-per-chip", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    sweep_path = RESULTS_DIR / "sweep_summary.json"
    if not sweep_path.exists():
        raise FileNotFoundError(f"Sweep summary not found at {sweep_path}. Complete 1B sweep first.")
    with open(sweep_path, "r") as f:
        sweep = json.load(f)

    muon_name = args.muon_arm or sweep["best_muon"]["run_name"]
    sagion_name = args.sagion_arm or sweep["best_sagion"]["run_name"]

    arm_map = {a["run_name"]: a for a in build_sweep_arms(batch_per_chip=args.batch_per_chip, seq_len=args.seq_len)}
    if muon_name not in arm_map or sagion_name not in arm_map:
        raise ValueError(f"Selected arms ({muon_name}, {sagion_name}) not in sweep definitions.")

    check_worker_disk(min_free_gb=20.0)
    ensure_3b_split()
    check_worker_disk(min_free_gb=15.0)

    tokens_per_step = 32 * args.batch_per_chip * args.seq_len
    total_steps = ((3_000_000_000 + tokens_per_step - 1) // tokens_per_step)
    total_steps = ((total_steps + 59) // 60) * 60
    warmup_steps = max(total_steps // 20, 200)
    eval_every = max(total_steps // 24, 240)
    ckpt_every = max(total_steps // 4, 1500)

    selected = [
        ("main_3b_muon", arm_map[muon_name]),
        ("main_3b_sagion", arm_map[sagion_name]),
    ]
    main_results: dict[str, Any] = {
        "selected_muon_arm": muon_name,
        "selected_sagion_arm": sagion_name,
        "runs": {},
    }

    t0 = time.perf_counter()
    for run_name, arm in selected:
        run_dir = RESULTS_DIR / run_name
        summary_file = run_dir / "summary.json"
        disk_pre = check_worker_disk(min_free_gb=15.0)
        print(f"\n>>> Starting 3B Run '{run_name}' from {arm['label']} | min_free={min(v['avail_gb'] for v in disk_pre.values()):.1f} GB", flush=True)

        if args.skip_existing and summary_file.exists():
            with open(summary_file, "r") as f:
                s = json.load(f)
        else:
            cleanup_checkpoints_everywhere()
            cli = [
                "--run-name", run_name,
                "--split", "3b",
                "--seed", str(arm["seed"]),
                "--seq-len", str(args.seq_len),
                "--batch-per-chip", str(args.batch_per_chip),
                "--total-steps", str(total_steps),
                "--warmup-steps", str(warmup_steps),
                "--log-every", "40",
                "--eval-every", str(eval_every),
                "--eval-steps", "64",
                "--ckpt-every", str(ckpt_every),
                "--aux-lr", str(arm["aux_lr"]),
                "--min-lr-ratio", str(arm["min_lr_ratio"]),
                "--save-ckpt",
                "--delete-ckpt-on-finish",
                *arm["extra_args"],
            ]
            launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=18000)
            host_written = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
            if host_written is None:
                raise RuntimeError(f"Missing summary.json for {run_name}")
            with open(summary_file, "r") as f:
                s = json.load(f)
            cleanup_checkpoints_everywhere()

        main_results["runs"][run_name] = {
            "source_arm": arm["run_name"],
            "label": arm["label"],
            "total_tokens": s["total_tokens"],
            "total_train_wall_sec": s["total_train_wall_sec"],
            "steady_ms_per_step": s["steady_ms_per_step"],
            "mfu_pct_exact_causal": s["mfu_pct_exact_causal"],
            "final_val_loss": s["final_val_loss"],
            "final_val_ppl": s["final_val_ppl"],
            "best_val_loss": s["best_val_loss"],
            "val_history": s["val_history"],
        }
        with open(RESULTS_DIR / "main_summary.json", "w") as f:
            json.dump(main_results, f, indent=2)

    main_results["total_main_wall_sec"] = time.perf_counter() - t0
    with open(RESULTS_DIR / "main_summary.json", "w") as f:
        json.dump(main_results, f, indent=2)
    print("\n=== 3B MAIN RUN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
