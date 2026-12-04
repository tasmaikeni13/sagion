"""Round 3 Targeted Ablations, LR-Centering, and Fast S0-Tilt Check on Champion exp_d4b (4 x 1B arms on 32 TPUs)."""

from __future__ import annotations

import argparse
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
LOGS_DIR = REPO_ROOT / "logs" / "explore_r3"
BASELINE_VAL_LOSS = 2.870411489158869


def build_round3_arms() -> list[dict[str, Any]]:
    return [
        {
            "run_name": "r3_sel_bandpass_no_normuon",
            "family": "r3_ablation",
            "label": "Abl2: Layer-Selective Band-Pass FANS (NO NorMuon)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass", "--layer-mode", "step1_selective", "--post-norm-mode", "off",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r3_d4b_lr030",
            "family": "r3_lr_center",
            "label": "LR-Check3: Exact Champ exp_d4b at lr=0.030",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass", "--layer-mode", "step1_selective",
                "--lr", "0.030", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r3_d4b_lr020",
            "family": "r3_lr_center",
            "label": "LR-Check4: Exact Champ exp_d4b at lr=0.020",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass", "--layer-mode", "step1_selective",
                "--lr", "0.020", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r3_fast_s0_d4b_k6",
            "family": "r3_fast",
            "label": "Fast-S0 Champ: Single-Loop S0 Band-Pass (K=6) + Layer-Selective + MLP NorMuon",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass_s0", "--layer-mode", "step1_selective",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--arms", nargs="*", default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    status_path = RESULTS_DIR / "explore_round3_status.json"
    summary_path = RESULTS_DIR / "explore_round3_summary.json"

    arms = build_round3_arms()
    if args.arms:
        wanted = set(args.arms)
        arms = [a for a in arms if a["run_name"] in wanted]

    completed_rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for idx, arm in enumerate(arms):
        run_name = arm["run_name"]
        run_dir = RESULTS_DIR / run_name
        summary_file = run_dir / "summary.json"

        disk_pre = check_worker_disk(min_free_gb=15.0)
        print(
            f"\n>>> [{idx + 1}/{len(arms)}] {run_name} ({arm['label']}) | min_free={min(v['avail_gb'] for v in disk_pre.values()):.1f} GB",
            flush=True,
        )
        with open(status_path, "w") as f:
            json.dump(
                {
                    "state": "running",
                    "current_idx": idx + 1,
                    "total_arms": len(arms),
                    "current_run_name": run_name,
                    "completed": completed_rows,
                },
                f,
                indent=2,
            )

        if args.skip_existing and summary_file.exists():
            print(f"[round3] Reusing existing {summary_file}", flush=True)
            with open(summary_file, "r") as f:
                s = json.load(f)
        else:
            cleanup_checkpoints_everywhere()
            cli = [
                "--run-name", run_name,
                "--split", "1b",
                "--seed", "42",
                "--seq-len", "2048",
                "--batch-per-chip", "4",
                "--total-steps", "3840",
                "--warmup-steps", "192",
                "--log-every", "80",
                "--eval-every", "240",
                "--eval-steps", "64",
                "--aux-lr", "0.0008",
                "--min-lr-ratio", "0.1",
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

        ranked = sorted(completed_rows, key=lambda r: r["final_val_loss"])
        with open(summary_path, "w") as f:
            json.dump(
                {
                    "baseline_muon_pe5": BASELINE_VAL_LOSS,
                    "wall_sec": time.perf_counter() - t_all,
                    "arms": ranked,
                },
                f,
                indent=2,
            )
        print(
            f"<<< Completed {run_name}: val_loss={row['final_val_loss']:.5f} "
            f"(delta={row['delta_vs_muon_pe5']:+.5f}), ppl={row['final_val_ppl']:.3f}, "
            f"step={row['steady_ms_per_step']:.2f}ms, MFU={row['mfu_pct_exact_causal']:.1f}%",
            flush=True,
        )

    ranked = sorted(completed_rows, key=lambda r: r["final_val_loss"])
    with open(status_path, "w") as f:
        json.dump({"state": "completed", "baseline_muon_pe5": BASELINE_VAL_LOSS, "arms": ranked}, f, indent=2)
    print("\n=== ROUND 3 LEADERBOARD ===", flush=True)
    for r in ranked:
        print(
            f"  {r['run_name']:<30} val={r['final_val_loss']:.5f} ({r['delta_vs_muon_pe5']:+.5f}) "
            f"ppl={r['final_val_ppl']:.3f} step={r['steady_ms_per_step']:.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
