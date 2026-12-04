"""Step A (Single-Polar B_fans 2-arm 1B verification) + 3B split prep + Step B (3-way 3B-token showdown on 32 TPUs)."""

from __future__ import annotations

import argparse
import json
import os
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
from llm.run_sweep import _summarize_arm

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR_A = REPO_ROOT / "logs" / "stepA"
LOGS_DIR_3B = REPO_ROOT / "logs" / "main_3b"
DATA_DIR = REPO_ROOT / "data"

REF_1B_MUON = 2.870411489158869
REF_1B_SEL_VAL = 2.8481817185878754   # r4_d4b_lr015
REF_1B_SEL_MS = 98.58
REF_1B_UNI_VAL = 2.856655817478895    # r5_d3_bandpass_lr015
REF_1B_UNI_MS = 97.24


def ensure_3b_split() -> None:
    meta_3b = DATA_DIR / "train_3b" / "meta.json"
    if meta_3b.exists():
        print("[3B-prep] train_3b already present.", flush=True)
        return
    print("[3B-prep] Downloading & tokenizing non-overlapping 3B-token FineWeb-Edu split...", flush=True)
    subprocess.run(
        [VENV_PYTHON, "-u", "-m", "llm.prepare_data", "--splits", "3b", "--num-workers", "128"],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        check=True,
    )


def _run_arm(
    arm: dict[str, Any],
    split: str,
    total_steps: int,
    warmup_steps: int,
    eval_every: int,
    log_dir: Path,
    save_ckpt: bool = False,
    ckpt_every: int = 3820,
    skip_existing: bool = True,
) -> dict[str, Any]:
    run_name = arm["run_name"]
    run_dir = RESULTS_DIR / run_name
    summary_file = run_dir / "summary.json"
    check_worker_disk(min_free_gb=15.0)

    if skip_existing and summary_file.exists():
        print(f"[runner] Reusing existing {summary_file}", flush=True)
        with open(summary_file, "r") as f:
            s = json.load(f)
    else:
        cleanup_checkpoints_everywhere()
        cli = [
            "--run-name", run_name,
            "--split", split,
            "--seed", "42",
            "--seq-len", "2048",
            "--batch-per-chip", "4",
            "--total-steps", str(total_steps),
            "--warmup-steps", str(warmup_steps),
            "--log-every", "80",
            "--eval-every", str(eval_every),
            "--eval-steps", "64",
            "--aux-lr", "0.0008",
            "--min-lr-ratio", "0.1",
            *arm["extra_args"],
        ]
        if save_ckpt:
            cli.extend(["--ckpt-every", str(ckpt_every), "--save-ckpt", "--delete-ckpt-on-finish"])
        launch_32tpu_job("llm.train", cli, log_dir / run_name, timeout=18000, stream_all_workers=False)
        host_written = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
        if host_written is None:
            raise RuntimeError(f"Missing summary.json after {run_name}")
        with open(summary_file, "r") as f:
            s = json.load(f)
        cleanup_checkpoints_everywhere()
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--step-a-only", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR_A.mkdir(parents=True, exist_ok=True)
    LOGS_DIR_3B.mkdir(parents=True, exist_ok=True)

    # Load exact verified 1B ref values from disk
    r4 = json.load(open(RESULTS_DIR / "r4_d4b_lr015" / "summary.json"))
    r5 = json.load(open(RESULTS_DIR / "r5_d3_bandpass_lr015" / "summary.json"))
    ref_sel_val, ref_sel_ms = float(r4["final_val_loss"]), float(r4["steady_ms_per_step"])
    ref_uni_val, ref_uni_ms = float(r5["final_val_loss"]), float(r5["steady_ms_per_step"])

    print(f"=== STEP A: Single-Polar B_fans 1B Verification (refs: sel={ref_sel_val:.5f}/{ref_sel_ms:.2f}ms, uni={ref_uni_val:.5f}/{ref_uni_ms:.2f}ms) ===", flush=True)
    stepA_arms = [
        {
            "run_name": "stepA_sp_selective_lr015",
            "family": "stepA_sp",
            "label": "StepA: Single-Polar B_fans BP-SAGION Selective (lr=0.015, wd=0.05)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass_sp", "--layer-mode", "step1_selective",
                "--lr", "0.015", "--wd", "0.05",
            ],
        },
        {
            "run_name": "stepA_sp_uniform_lr015",
            "family": "stepA_sp",
            "label": "StepA: Single-Polar B_fans BP-SAGION Uniform (c=0.90, p=0.25, lr=0.015, wd=0.05)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.90", "--c-max", "0.90",
                "--spec-mode", "bandpass_sp", "--tilt-power", "0.25",
                "--lr", "0.015", "--wd", "0.05",
            ],
        },
    ]

    stepA_rows: dict[str, Any] = {}
    for arm in stepA_arms:
        s = _run_arm(arm, "1b", 3840, 192, 240, LOGS_DIR_A, save_ckpt=False, skip_existing=args.skip_existing)
        row = _summarize_arm(arm, s)
        row["delta_vs_muon_pe5"] = row["final_val_loss"] - REF_1B_MUON
        stepA_rows[arm["run_name"]] = row
        print(
            f"<<< [Step A] {arm['run_name']}: val={row['final_val_loss']:.5f} (delta={row['delta_vs_muon_pe5']:+.5f}), "
            f"step={row['steady_ms_per_step']:.2f}ms, MFU={row['mfu_pct_exact_causal']:.2f}%",
            flush=True,
        )

    sp_sel = stepA_rows["stepA_sp_selective_lr015"]
    sp_uni = stepA_rows["stepA_sp_uniform_lr015"]

    sel_pass = (sp_sel["final_val_loss"] <= ref_sel_val + 0.0005) and (sp_sel["steady_ms_per_step"] < ref_sel_ms)
    uni_pass = (sp_uni["final_val_loss"] <= ref_uni_val + 0.0005) and (sp_uni["steady_ms_per_step"] < ref_uni_ms)

    spec_sel = "bandpass_sp" if sel_pass else "bandpass"
    spec_uni = "bandpass_sp" if uni_pass else "bandpass"

    stepA_summary = {
        "ref_selective": {"val_loss": ref_sel_val, "ms_per_step": ref_sel_ms},
        "ref_uniform": {"val_loss": ref_uni_val, "ms_per_step": ref_uni_ms},
        "sp_selective": sp_sel,
        "sp_uniform": sp_uni,
        "sel_pass": sel_pass,
        "uni_pass": uni_pass,
        "selected_spec_mode_selective": spec_sel,
        "selected_spec_mode_uniform": spec_uni,
    }
    with open(RESULTS_DIR / "stepA_summary.json", "w") as f:
        json.dump(stepA_summary, f, indent=2)
    print(f"\n[Selection Rule] Selective -> {spec_sel} (pass={sel_pass}) | Uniform -> {spec_uni} (pass={uni_pass})", flush=True)

    if args.step_a_only:
        return

    print("\n=== Preparing 3B Split ===", flush=True)
    ensure_3b_split()
    check_worker_disk(min_free_gb=15.0)

    # 3-Way 3B-Token Showdown (exact cadence from llm/run_main.py: 11460 steps = 3.004B tokens)
    total_steps_3b = 11460
    warmup_3b = 573
    eval_every_3b = 477
    ckpt_every_3b = 3820

    arms_3b = [
        {
            "run_name": "main_3b_muon_pe5",
            "family": "muon",
            "label": "Baseline Anchor: Muon-PE5 (lr=0.025, wd=0.05)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "main_3b_bp_sagion_uniform",
            "family": "bp_sagion_uniform",
            "label": f"Candidate B: BP-SAGION Uniform ({spec_uni}, c=0.90, p=0.25, lr=0.015, wd=0.05)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.90", "--c-max", "0.90",
                "--spec-mode", spec_uni, "--tilt-power", "0.25",
                "--lr", "0.015", "--wd", "0.05",
            ],
        },
        {
            "run_name": "main_3b_bp_sagion_selective",
            "family": "bp_sagion_selective",
            "label": f"Candidate A: BP-SAGION Selective + MLP NorMuon ({spec_sel}, lr=0.015, wd=0.05)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", spec_sel, "--layer-mode", "step1_selective",
                "--lr", "0.015", "--wd", "0.05",
            ],
        },
    ]

    main_3b_summary: dict[str, Any] = {
        "stepA_selection": {"selective": spec_sel, "uniform": spec_uni},
        "runs": [],
    }
    t_3b = time.perf_counter()
    for idx, arm in enumerate(arms_3b):
        print(f"\n>>> [3B {idx + 1}/3] {arm['run_name']} ({arm['label']})", flush=True)
        s = _run_arm(
            arm, "3b", total_steps_3b, warmup_3b, eval_every_3b, LOGS_DIR_3B,
            save_ckpt=True, ckpt_every=ckpt_every_3b, skip_existing=args.skip_existing,
        )
        row = _summarize_arm(arm, s)
        row["val_history"] = s["val_history"]
        main_3b_summary["runs"].append(row)
        main_3b_summary["total_3b_wall_sec"] = time.perf_counter() - t_3b
        with open(RESULTS_DIR / "main_3b_summary.json", "w") as f:
            json.dump(main_3b_summary, f, indent=2)
        print(
            f"<<< [3B] {arm['run_name']}: final_val={row['final_val_loss']:.5f}, "
            f"ppl={row['final_val_ppl']:.3f}, step={row['steady_ms_per_step']:.2f}ms, "
            f"wall={row['total_train_wall_sec']:.1f}s, MFU={row['mfu_pct_exact_causal']:.2f}%",
            flush=True,
        )

    print("\n=== 3-WAY 3B SHOWDOWN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
