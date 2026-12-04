"""Stage 3C Sweep: Lean 1B-token LR (+ conditional boundary & WD) sweep for 350M across 32 TPUs.

Tests each of the 4 optimizers independently at fixed 350M architecture
(d_model=1024, n_layers=24, n_heads=8, head_dim=128, d_ff=2688, bpc=4)
on the distributed 10B FineWeb-Edu split (`--split 10b`, 3,816 steps = 1.000B tok).

BP-SAGION geometric parameters (`K=6`, Uniform `c=0.90, p=0.25`; Selective `c in [0.88, 0.96]`,
`step1_selective`) remain strictly unchanged from 125M (Zero-Retuning Geometry Test).
Only base LR and WD are tuned per optimizer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from llm.cluster import (
    REPO_ROOT,
    WORKERS,
    check_worker_disk,
    cleanup_checkpoints_everywhere,
    fetch_dir_from_any_worker,
    launch_32tpu_job,
    run_on_all_workers,
    run_on_worker,
    sync_code_to_workers,
)
from llm.run_sweep import _summarize_arm

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "stage3c_sweep"

# Locked 350M architecture (27.1-27.7% hardware MFU on TPU v4-64)
MODEL_ARGS_350M = [
    "--d-model", "1024",
    "--n-layers", "24",
    "--n-heads", "8",
    "--head-dim", "128",
    "--d-ff", "2688",
    "--seq-len", "2048",
    "--batch-per-chip", "4",
]

# 3,816 steps * 262,144 tok/step = 1,000,341,504 tokens (~1.000B)
SWEEP_TOTAL_STEPS = 3816
SWEEP_WARMUP_STEPS = 191
SWEEP_EVAL_EVERY = 318
SWEEP_EVAL_STEPS = 48

CORE_LRS = [0.012, 0.008, 0.018]
LOW_BOUNDARY_LR = 0.0055
HIGH_BOUNDARY_LR = 0.025
DEFAULT_WD = 0.05
ALT_WD = 0.03


OPTIMIZER_SPECS: list[dict[str, Any]] = [
    {
        "optimizer": "muon_pe5",
        "display": "Muon-PE5",
        "opt_args": ["--opt-type", "muon", "--muon-poly", "polar_express_5"],
    },
    {
        "optimizer": "normuon_pe5",
        "display": "NorMuon-PE5",
        "opt_args": [
            "--opt-type", "muon", "--muon-poly", "polar_express_5",
            "--post-norm-mode", "normuon_row", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.50",
        ],
    },
    {
        "optimizer": "bp_sagion_uniform",
        "display": "BP-SAGION Uniform (c=0.90, p=0.25)",
        "opt_args": [
            "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed",
            "--c-min", "0.90", "--c-max", "0.90", "--spec-mode", "bandpass", "--tilt-power", "0.25",
        ],
    },
    {
        "optimizer": "bp_sagion_selective",
        "display": "BP-SAGION Selective + MLP NorMuon",
        "opt_args": [
            "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed",
            "--c-min", "0.88", "--c-max", "0.96", "--spec-mode", "bandpass", "--layer-mode", "step1_selective",
        ],
    },
]


def _fmt_tag(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".").replace(".", "")


def _arm_run_name(opt_name: str, lr: float, wd: float) -> str:
    lr_tag = f"lr{lr:.4f}".rstrip("0").rstrip(".").replace("0.", "")
    wd_tag = f"wd{wd:.2f}".replace("0.", "")
    return f"stage3c_sw_{opt_name}_{lr_tag}_{wd_tag}"


def _cleanup_remote_result_dir(run_dir: Path) -> None:
    for w in WORKERS:
        if not w["is_local"]:
            run_on_worker(w, f"rm -rf {run_dir}")


def _write_status(payload: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "stage3c_sweep_status.json", "w") as f:
        json.dump(payload, f, indent=2)


def _run_arm(spec: dict[str, Any], lr: float, wd: float, skip_existing: bool = True) -> dict[str, Any]:
    run_name = _arm_run_name(spec["optimizer"], lr, wd)
    run_dir = RESULTS_DIR / run_name
    summary_file = run_dir / "summary.json"
    label = f"{spec['display']} (lr={lr}, wd={wd})"

    if skip_existing and summary_file.exists():
        print(f"[stage3c_sweep] Reusing completed {run_name}", flush=True)
        with open(summary_file, "r") as f:
            s = json.load(f)
    else:
        check_worker_disk(min_free_gb=15.0)
        cleanup_checkpoints_everywhere()
        run_on_all_workers(f"rm -rf {run_dir}")

        cli = [
            "--run-name", run_name,
            "--split", "10b",
            "--seed", "42",
            *MODEL_ARGS_350M,
            "--total-steps", str(SWEEP_TOTAL_STEPS),
            "--warmup-steps", str(SWEEP_WARMUP_STEPS),
            "--log-every", "80",
            "--eval-every", str(SWEEP_EVAL_EVERY),
            "--eval-steps", str(SWEEP_EVAL_STEPS),
            "--aux-lr", "0.0008",
            "--min-lr-ratio", "0.1",
            "--lr", str(lr),
            "--wd", str(wd),
            "--delete-ckpt-on-finish",
            *spec["opt_args"],
        ]
        launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=3600, stream_all_workers=True)
        host = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
        if host is None:
            raise RuntimeError(f"Missing summary.json after {run_name}")
        _cleanup_remote_result_dir(run_dir)
        cleanup_checkpoints_everywhere()
        disk = check_worker_disk(min_free_gb=15.0)
        print(f"[stage3c_sweep] Post-{run_name} free GB min={min(v['avail_gb'] for v in disk.values())}", flush=True)
        with open(summary_file, "r") as f:
            s = json.load(f)

    arm_meta = {
        "run_name": run_name,
        "family": spec["optimizer"],
        "label": label,
    }
    rec = _summarize_arm(arm_meta, s)
    rec["optimizer"] = spec["optimizer"]
    rec["lr"] = lr
    rec["wd"] = wd
    rec["val_history"] = s.get("val_history", [])
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false", default=True)
    parser.add_argument("--no-wd-check", dest="run_wd_check", action="store_false", default=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    sync_code_to_workers()

    records: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}
    estimated_core = len(OPTIMIZER_SPECS) * len(CORE_LRS) + (len(OPTIMIZER_SPECS) if args.run_wd_check else 0)

    def _checkpoint_status(phase: str, current_arm: str | None = None) -> None:
        elapsed = time.perf_counter() - t_start
        avg_arm = elapsed / len(records) if records else 970.0
        rem = max(0, estimated_core - len(records))
        _write_status({
            "stage": "stage3c_sweep",
            "phase": phase,
            "current_arm": current_arm,
            "completed_arms": len(records),
            "estimated_total_arms": estimated_core,
            "elapsed_sec": elapsed,
            "eta_sec": rem * avg_arm,
            "selected_so_far": selected,
            "records": [{k: v for k, v in r.items() if k != "val_history"} for r in records],
        })

    # Phase A: Independent LR bracket (+ conditional boundary extension) per optimizer at wd=0.05
    for spec in OPTIMIZER_SPECS:
        opt_name = spec["optimizer"]
        opt_runs: list[dict[str, Any]] = []
        for lr in CORE_LRS:
            _checkpoint_status("lr_bracket", _arm_run_name(opt_name, lr, DEFAULT_WD))
            rec = _run_arm(spec, lr, DEFAULT_WD, skip_existing=args.skip_existing)
            records.append(rec)
            opt_runs.append(rec)

        best_lr_run = min(opt_runs, key=lambda r: r["final_val_loss"])
        if abs(best_lr_run["lr"] - min(CORE_LRS)) < 1e-9:
            estimated_core += 1
            _checkpoint_status("boundary_low", _arm_run_name(opt_name, LOW_BOUNDARY_LR, DEFAULT_WD))
            rec_b = _run_arm(spec, LOW_BOUNDARY_LR, DEFAULT_WD, skip_existing=args.skip_existing)
            records.append(rec_b)
            opt_runs.append(rec_b)
        elif abs(best_lr_run["lr"] - max(CORE_LRS)) < 1e-9:
            estimated_core += 1
            _checkpoint_status("boundary_high", _arm_run_name(opt_name, HIGH_BOUNDARY_LR, DEFAULT_WD))
            rec_b = _run_arm(spec, HIGH_BOUNDARY_LR, DEFAULT_WD, skip_existing=args.skip_existing)
            records.append(rec_b)
            opt_runs.append(rec_b)

        best_lr_run = min(opt_runs, key=lambda r: r["final_val_loss"])
        selected[opt_name] = {
            "lr": best_lr_run["lr"],
            "wd": best_lr_run["wd"],
            "val_loss": best_lr_run["final_val_loss"],
            "val_ppl": best_lr_run["final_val_ppl"],
            "run_name": best_lr_run["run_name"],
        }
        _checkpoint_status("lr_selected")

    # Phase B: WD ablation (wd=0.03 vs wd=0.05) on each optimizer's selected LR
    if args.run_wd_check:
        for spec in OPTIMIZER_SPECS:
            opt_name = spec["optimizer"]
            best_lr = float(selected[opt_name]["lr"])
            _checkpoint_status("wd_check", _arm_run_name(opt_name, best_lr, ALT_WD))
            rec_wd = _run_arm(spec, best_lr, ALT_WD, skip_existing=args.skip_existing)
            records.append(rec_wd)
            if rec_wd["final_val_loss"] < selected[opt_name]["val_loss"]:
                selected[opt_name] = {
                    "lr": rec_wd["lr"],
                    "wd": rec_wd["wd"],
                    "val_loss": rec_wd["final_val_loss"],
                    "val_ppl": rec_wd["final_val_ppl"],
                    "run_name": rec_wd["run_name"],
                }
            _checkpoint_status("wd_selected")

    summary_payload = {
        "stage": "stage3c_sweep",
        "model_args": MODEL_ARGS_350M,
        "sweep_steps": SWEEP_TOTAL_STEPS,
        "sweep_tokens_per_arm": SWEEP_TOTAL_STEPS * 32 * 4 * 2048,
        "total_wall_sec": time.perf_counter() - t_start,
        "selected_hyperparams": selected,
        "records": records,
    }
    with open(RESULTS_DIR / "stage3c_sweep_summary.json", "w") as f:
        json.dump(summary_payload, f, indent=2)
    _checkpoint_status("complete")

    print("\n=== STAGE 3C 350M SWEEP COMPLETE ===", flush=True)
    for opt_name, sel in selected.items():
        print(f"  {opt_name:22s}: lr={sel['lr']}, wd={sel['wd']} -> val={sel['val_loss']:.5f} (ppl={sel['val_ppl']:.3f})", flush=True)


if __name__ == "__main__":
    main()
