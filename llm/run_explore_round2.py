"""Round 2 Focused Synthesis, Additive Combinations & Fair Baseline Controls (8 x 1B arms on 32 TPUs)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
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
LOGS_DIR = REPO_ROOT / "logs" / "explore_r2"
BASELINE_VAL_LOSS = 2.870411489158869  # Verified sweep_m3_pe5_lr025_wd05


def build_round2_arms() -> list[dict[str, Any]]:
    return [
        {
            "run_name": "r2_c1_muon_sel_lr",
            "family": "r2_control",
            "label": "Ctrl1: Muon-PE5 + Selective LR Only (QK .85/V .80/O .95/MLP 1.15)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--layer-mode", "lr_only", "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r2_s2_selective_bandpass_rowcol",
            "family": "r2_synthesis",
            "label": "Syn2: Layer-Selective Band-Pass FANS + Grad-RowCol (lr=0.025)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass", "--layer-mode", "step1_selective",
                "--post-norm-mode", "grad_rowcol", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.25",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r2_s1_bandpass_grad_rowcol",
            "family": "r2_synthesis",
            "label": "Syn1: Uniform Band-Pass FANS (c=0.90) + Grad-RowCol (lr=0.025)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.90", "--c-max", "0.90",
                "--spec-mode", "bandpass", "--tilt-power", "0.25",
                "--post-norm-mode", "grad_rowcol", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.25",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r2_c2_grad_rowcol_sel_lr",
            "family": "r2_control",
            "label": "Ctrl2: Grad-RowCol + Selective LR Only (no Band-Pass)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--layer-mode", "lr_only",
                "--post-norm-mode", "grad_rowcol", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.25",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r2_a1_sel_tilt_no_fans",
            "family": "r2_ablation",
            "label": "Abl1: Layer-Selective Tilt + NorMuon (NO FANS tail trim)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--spec-mode", "tilt_pow", "--layer-mode", "step1_selective",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r2_s3_fast_s0_selective_rowcol",
            "family": "r2_fast",
            "label": "Syn3: Fast Single-Loop S0 Band-Pass + Layer-Selective + Grad-RowCol",
            "extra_args": [
                "--opt-type", "sagion", "--K", "5", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass_s0", "--layer-mode", "step1_selective",
                "--post-norm-mode", "grad_rowcol", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.25",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r2_l1_champ_lr030",
            "family": "r2_lr_center",
            "label": "LR-Check1: Selective Band-Pass FANS + Grad-RowCol (lr=0.030)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass", "--layer-mode", "step1_selective",
                "--post-norm-mode", "grad_rowcol", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.25",
                "--lr", "0.030", "--wd", "0.05",
            ],
        },
        {
            "run_name": "r2_l2_muon_sel_lr_lr030",
            "family": "r2_lr_center",
            "label": "LR-Check2: Muon-PE5 + Selective LR Only (lr=0.030)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--layer-mode", "lr_only", "--lr", "0.030", "--wd", "0.05",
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
    status_path = RESULTS_DIR / "explore_round2_status.json"
    summary_path = RESULTS_DIR / "explore_round2_summary.json"

    arms = build_round2_arms()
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
            print(f"[round2] Reusing existing {summary_file}", flush=True)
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
    print("\n=== ROUND 2 LEADERBOARD ===", flush=True)
    for r in ranked:
        print(
            f"  {r['run_name']:<32} val={r['final_val_loss']:.5f} ({r['delta_vs_muon_pe5']:+.5f}) "
            f"ppl={r['final_val_ppl']:.3f} step={r['steady_ms_per_step']:.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
