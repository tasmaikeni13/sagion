"""Round 1 Post-Sweep Exploration Orchestrator (9 distinct 1B-token arms on 32 TPUs)."""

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
LOGS_DIR = REPO_ROOT / "logs" / "explore_r1"
BASELINE_VAL_LOSS = 2.870411489158869  # Verified sweep_m3_pe5_lr025_wd05


def build_round1_arms() -> list[dict[str, Any]]:
    common = ["--lr", "0.025", "--wd", "0.05"]
    return [
        {
            "run_name": "exp_d1a_tilt_m025",
            "family": "d1_tilt",
            "label": "D1a: Muon-PE5 + Tilt (sigma^-0.25 full-run)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--spec-mode", "tilt_pow", "--tilt-power", "0.25", "--tilt-start-frac", "0.0",
                *common,
            ],
        },
        {
            "run_name": "exp_d1b_tilt_m035_cd",
            "family": "d1_tilt",
            "label": "D1b: Muon-PE5 + Cooldown Tilt (sigma^-0.35 from 40%)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--spec-mode", "tilt_pow", "--tilt-power", "0.35", "--tilt-start-frac", "0.40", "--tilt-ramp-frac", "0.15",
                *common,
            ],
        },
        {
            "run_name": "exp_d1c_fans_topdamp",
            "family": "d1_fans_damp",
            "label": "D1c: FANS Top-Damp (c=0.50, 0.3I + 0.7 C_K^0.5)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "5", "--c-schedule", "fixed", "--c-min", "0.50", "--c-max", "0.50",
                "--spec-mode", "fans_topdamp", "--fans-damp-alpha", "0.70", "--fans-damp-sqrt",
                *common,
            ],
        },
        {
            "run_name": "exp_d2a_normuon",
            "family": "d2_var",
            "label": "D2a: NorMuon-PE5 (row-wise O_t^2 norm, beta2=0.95)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--post-norm-mode", "normuon_row", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.50",
                *common,
            ],
        },
        {
            "run_name": "exp_d2b_grad_rowcol",
            "family": "d2_var",
            "label": "D2b: Grad-RowCol Preconditioned Polar (G^2 factored, p=0.25)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--post-norm-mode", "grad_rowcol", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.25",
                *common,
            ],
        },
        {
            "run_name": "exp_d2c_muon_vs",
            "family": "d2_var",
            "label": "D2c: Muon-VS (pre-polar G^2 variance scaling, p=0.50)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--pre-var-mode", "vs", "--pre-var-beta2", "0.95", "--pre-var-pow", "0.50",
                *common,
            ],
        },
        {
            "run_name": "exp_d3_bandpass_fans",
            "family": "d3_bandpass",
            "label": "D3: Band-Pass FANS (c_tail=0.90, K=6 + Tilt sigma^-0.25)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.90", "--c-max", "0.90",
                "--spec-mode", "bandpass", "--tilt-power", "0.25",
                *common,
            ],
        },
        {
            "run_name": "exp_d4a_spectral_wd",
            "family": "d4_reg",
            "label": "D4a: Muon-PE5 + Energy-Matched Spectral WD (50% L2 / 50% Nuc)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--wd-mode", "spectral_mix", "--swd-mix", "0.50",
                *common,
            ],
        },
        {
            "run_name": "exp_d4b_layer_selective",
            "family": "d4_selective",
            "label": "D4b: Step-1 Layer-Selective Geometry (QK/VO/MLP + NorMuon)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass", "--layer-mode", "step1_selective",
                *common,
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
    status_path = RESULTS_DIR / "explore_round1_status.json"
    summary_path = RESULTS_DIR / "explore_round1_summary.json"

    arms = build_round1_arms()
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
            print(f"[round1] Reusing existing {summary_file}", flush=True)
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
    print("\n=== ROUND 1 LEADERBOARD ===", flush=True)
    for r in ranked:
        print(
            f"  {r['run_name']:<26} val={r['final_val_loss']:.5f} ({r['delta_vs_muon_pe5']:+.5f}) "
            f"ppl={r['final_val_ppl']:.3f} step={r['steady_ms_per_step']:.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
