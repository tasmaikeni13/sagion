"""Round 5: 2-Arm LR Left-Peak Bracketing (d4b at lr=0.010, uniform bandpass d3 at lr=0.015)."""

from __future__ import annotations

import json
import time
from typing import Any

from llm.cluster import (
    REPO_ROOT,
    check_worker_disk,
    cleanup_checkpoints_everywhere,
    fetch_dir_from_any_worker,
    launch_32tpu_job,
)
from llm.run_sweep import _summarize_arm

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "explore_r5"
BASELINE_VAL_LOSS = 2.870411489158869


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    arms: list[dict[str, Any]] = [
        {
            "run_name": "r5_d4b_lr010",
            "family": "r5_lr_bracket",
            "label": "LR-Bracket: Champ exp_d4b at lr=0.010, wd=0.05",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass", "--layer-mode", "step1_selective",
                "--lr", "0.010", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r5_d3_bandpass_lr015",
            "family": "r5_lr_bracket",
            "label": "LR-Bracket: Uniform Band-Pass FANS (c=0.90) at lr=0.015, wd=0.05",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.90", "--c-max", "0.90",
                "--spec-mode", "bandpass", "--tilt-power", "0.25",
                "--lr", "0.015", "--wd", "0.05",
            ],
        },
    ]

    completed_rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for idx, arm in enumerate(arms):
        run_name = arm["run_name"]
        run_dir = RESULTS_DIR / run_name
        summary_file = run_dir / "summary.json"
        check_worker_disk(min_free_gb=15.0)
        print(f"\n>>> [{idx + 1}/{len(arms)}] {run_name} ({arm['label']})", flush=True)
        cleanup_checkpoints_everywhere()
        cli = [
            "--run-name", run_name,
            "--split", "1b", "--seed", "42", "--seq-len", "2048", "--batch-per-chip", "4",
            "--total-steps", "3840", "--warmup-steps", "192",
            "--log-every", "80", "--eval-every", "240", "--eval-steps", "64",
            "--aux-lr", "0.0008", "--min-lr-ratio", "0.1",
            *arm["extra_args"],
        ]
        launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=3600, stream_all_workers=False)
        host_written = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
        if host_written is None:
            raise RuntimeError(f"Missing summary.json after {run_name}")
        with open(summary_file, "r") as f:
            s = json.load(f)
        cleanup_checkpoints_everywhere()

        row = _summarize_arm(arm, s)
        row["delta_vs_muon_pe5"] = row["final_val_loss"] - BASELINE_VAL_LOSS
        row["val_curve"] = {str(v["step"]): v["val_loss"] for v in s["val_history"] if v["step"] in (240, 960, 1920, 2880, 3840)}
        completed_rows.append(row)
        with open(RESULTS_DIR / "explore_round5_summary.json", "w") as f:
            json.dump({"baseline_muon_pe5": BASELINE_VAL_LOSS, "wall_sec": time.perf_counter() - t_all, "arms": completed_rows}, f, indent=2)
        print(
            f"<<< Completed {run_name}: val_loss={row['final_val_loss']:.5f} (delta={row['delta_vs_muon_pe5']:+.5f}), "
            f"ppl={row['final_val_ppl']:.3f}, step={row['steady_ms_per_step']:.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
