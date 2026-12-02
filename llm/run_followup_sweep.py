"""Targeted 1B-token follow-up sweep orchestrator on 32 TPUs (storage-aware)."""

from __future__ import annotations

import json
import math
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
from llm.run_sweep import _summarize_arm

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "sweep"


def _run_arm(arm: dict[str, Any], completed_rows: list[dict[str, Any]], status_path: Path) -> dict[str, Any]:
    run_name = arm["run_name"]
    run_dir = RESULTS_DIR / run_name
    summary_file = run_dir / "summary.json"

    disk_pre = check_worker_disk(min_free_gb=15.0)
    print(
        f"\n>>> Running {run_name} ({arm['label']}) | min_worker_free={min(v['avail_gb'] for v in disk_pre.values()):.1f} GB",
        flush=True,
    )
    with open(status_path, "w") as f:
        json.dump(
            {
                "state": "running",
                "current_run_name": run_name,
                "completed_followup": completed_rows,
                "disk_free_gb": {k: v["avail_gb"] for k, v in disk_pre.items()},
            },
            f,
            indent=2,
        )

    if summary_file.exists():
        print(f"[followup] Reusing existing {summary_file}", flush=True)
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
            "--log-every", "40",
            "--eval-every", "240",
            "--eval-steps", "64",
            "--ckpt-every", "1920",
            "--aux-lr", "0.0008",
            "--min-lr-ratio", "0.1",
            "--save-ckpt",
            "--delete-ckpt-on-finish",
            *arm["extra_args"],
        ]
        launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=7200)
        host_written = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
        if host_written is None:
            raise RuntimeError(f"Missing summary.json after {run_name}")
        with open(summary_file, "r") as f:
            s = json.load(f)
        cleanup_checkpoints_everywhere()

    row = _summarize_arm(arm, s)
    completed_rows.append(row)
    disk_post = check_worker_disk(min_free_gb=15.0)
    print(
        f"<<< Completed {run_name}: val_loss={row['final_val_loss']:.4f}, ppl={row['final_val_ppl']:.2f}, "
        f"wall={row['total_train_wall_sec']:.1f}s, MFU={row['mfu_pct_exact_causal']:.1f}%, "
        f"min_free={min(v['avail_gb'] for v in disk_post.values()):.1f} GB",
        flush=True,
    )
    return row


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    status_path = RESULTS_DIR / "followup_status.json"
    summary_path = RESULTS_DIR / "followup_summary.json"
    combined_path = RESULTS_DIR / "combined_sweep_summary.json"

    with open(RESULTS_DIR / "sweep_summary.json", "r") as f:
        initial_sweep = json.load(f)

    m3_row = next(r for r in initial_sweep["arms"] if r["run_name"] == "sweep_m3_pe5_lr025_wd05")
    completed_rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    # 1. Muon-PE5 peak check (sweep_m5: lr=0.035, wd=0.05)
    m5_arm = {
        "run_name": "sweep_m5_pe5_lr035_wd05",
        "family": "muon",
        "label": "Muon-PE5 (lr=0.035, wd=0.05)",
        "extra_args": ["--opt-type", "muon", "--muon-poly", "polar_express_5", "--lr", "0.035", "--wd", "0.05"],
    }
    m5_row = _run_arm(m5_arm, completed_rows, status_path)

    # Track winning Muon config; run sweep_m6 if m5 decisively beats m3 (2.8704)
    muon_candidates = [(m3_row["final_val_loss"], 0.025, 0.05, m3_row), (m5_row["final_val_loss"], 0.035, 0.05, m5_row)]
    if m5_row["final_val_loss"] < m3_row["final_val_loss"] - 0.004:
        m6_arm = {
            "run_name": "sweep_m6_pe5_lr050_wd05",
            "family": "muon",
            "label": "Muon-PE5 (lr=0.050, wd=0.05)",
            "extra_args": ["--opt-type", "muon", "--muon-poly", "polar_express_5", "--lr", "0.050", "--wd", "0.05"],
        }
        m6_row = _run_arm(m6_arm, completed_rows, status_path)
        muon_candidates.append((m6_row["final_val_loss"], 0.050, 0.05, m6_row))

    muon_candidates.sort(key=lambda x: x[0])
    _, best_lr, best_wd, best_muon_row = muon_candidates[0]
    print(f"\n[followup] Selected winning Muon anchor: {best_muon_row['run_name']} (lr={best_lr}, wd={best_wd}, val_loss={best_muon_row['final_val_loss']:.4f})", flush=True)

    # 2. Four targeted SAGION arms anchored on Muon's peak
    hot_lr = round(best_lr * 1.4, 4)
    rms_c50_lr = round(best_lr / math.sqrt(0.5 * 1.5), 4)

    sagion_arms = [
        {
            "run_name": "sweep_s5_sagion_c85_matched",
            "family": "sagion",
            "label": f"SAGION (c=0.85, K=6, lr={best_lr:.3f}, wd={best_wd:.2f})",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed",
                "--c-min", "0.85", "--c-max", "0.85", "--no-rms-match",
                "--lr", str(best_lr), "--wd", str(best_wd),
            ],
        },
        {
            "run_name": "sweep_s6_sagion_c75_hot",
            "family": "sagion",
            "label": f"SAGION (c=0.75, K=6, lr={hot_lr:.3f}, wd={best_wd:.2f})",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed",
                "--c-min", "0.75", "--c-max", "0.75", "--no-rms-match",
                "--lr", str(hot_lr), "--wd", str(best_wd),
            ],
        },
        {
            "run_name": "sweep_s7_sagion_c50_rms",
            "family": "sagion",
            "label": f"SAGION (c=0.50, K=6, lr={rms_c50_lr:.4f}, wd={best_wd:.2f})",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed",
                "--c-min", "0.50", "--c-max", "0.50", "--no-rms-match",
                "--lr", str(rms_c50_lr), "--wd", str(best_wd),
            ],
        },
        {
            "run_name": "sweep_s8_sagion_late_anneal",
            "family": "sagion",
            "label": f"SAGION (c=0.95->0.40, K=6, lr={best_lr:.3f}, wd={best_wd:.2f})",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "late_anneal",
                "--c-min", "0.40", "--c-max", "0.95", "--c-anneal-start-frac", "0.60",
                "--lr", str(best_lr), "--wd", str(best_wd),
            ],
        },
    ]

    for arm in sagion_arms:
        _run_arm(arm, completed_rows, status_path)
        with open(summary_path, "w") as f:
            json.dump({"arms": completed_rows, "muon_anchor": best_muon_row}, f, indent=2)

    all_arms = initial_sweep["arms"] + completed_rows
    muon_all = sorted([r for r in all_arms if r["family"] == "muon"], key=lambda r: r["final_val_loss"])
    sagion_all = sorted([r for r in all_arms if r["family"] == "sagion"], key=lambda r: r["final_val_loss"])

    combined = {
        "followup_wall_sec": time.perf_counter() - t_all,
        "arms": all_arms,
        "best_muon": muon_all[0],
        "best_sagion": sagion_all[0],
    }
    with open(summary_path, "w") as f:
        json.dump({"followup_wall_sec": combined["followup_wall_sec"], "arms": completed_rows, "muon_anchor": best_muon_row}, f, indent=2)
    with open(combined_path, "w") as f:
        json.dump(combined, f, indent=2)
    with open(status_path, "w") as f:
        json.dump({"state": "completed", **combined}, f, indent=2)

    try:
        plot_sweep(summary_filename="combined_sweep_summary.json")
    except Exception as exc:
        print(f"[followup] Warning: plot_sweep failed: {exc}", flush=True)

    print("\n=== FOLLOW-UP SWEEP COMPLETE ===", flush=True)
    print(json.dumps({"best_muon": combined["best_muon"], "best_sagion": combined["best_sagion"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
