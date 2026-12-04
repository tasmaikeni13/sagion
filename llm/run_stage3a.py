"""Stage 3A: 125M Pre-Flight Controls (NorMuon-PE5 1B LR calibration + Muon-PE5 3B LR control)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from llm.cluster import (
    REPO_ROOT,
    check_worker_disk,
    cleanup_checkpoints_everywhere,
    fetch_dir_from_any_worker,
    launch_32tpu_job,
    run_on_all_workers,
)
from llm.run_sweep import _summarize_arm

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "stage3a"
CKPT_ROOT = REPO_ROOT / "checkpoints"
EVAL_PYTHON = "/home/tasma/.venv_eval/bin/python"
CACHE_ZEROSHOT9 = REPO_ROOT / "data" / "eval_cache" / "eval_cache_zeroshot9.npz"
CACHE_ZEROSHOT9_LIM20 = REPO_ROOT / "data" / "eval_cache" / "eval_cache_zeroshot9_lim20.npz"

REF_1B_MUON = 2.870411489158869
REF_3B_MUON_LR025 = 2.733278304338455  # main_3b_muon_pe5 (lr=0.025, wd=0.05)


def _log_cluster_df(tag: str) -> dict[str, Any]:
    res = run_on_all_workers("df -h / | tail -n 1")
    out = {w["name"]: r.stdout.strip() for w, r in res}
    print(f"[df -h | {tag}] {out}", flush=True)
    return out


def _write_status(payload: dict[str, Any]) -> None:
    with open(RESULTS_DIR / "stage3a_status.json", "w") as f:
        json.dump(payload, f, indent=2)


def _score_zeroshot9(run_dir: Path) -> dict[str, Any] | None:
    raw_npz = run_dir / "eval_raw_zeroshot9.npz"
    if not raw_npz.exists():
        return None
    out_json = run_dir / "zeroshot9_eval.json"
    subprocess.run(
        [
            EVAL_PYTHON, "-u", "-m", "llm.eval_tasks_lm", "score",
            "--suite", "zeroshot9",
            "--raw-scores", str(raw_npz),
            "--out", str(out_json),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    with open(out_json, "r") as f:
        return json.load(f)


def _verify_hf_on_ckpt(run_name: str, run_dir: Path) -> None:
    """Cross-check 32-TPU evaluator against official HFLM (float32 & bfloat16) and delete checkpoint immediately."""
    ckpt_dir = CKPT_ROOT / run_name
    try:
        host = fetch_dir_from_any_worker(ckpt_dir, ckpt_dir, "eval_params.npz")
        if host is None:
            raise RuntimeError(f"Missing eval_params.npz for HF verification of {run_name}")
        ckpt_npz = ckpt_dir / "eval_params.npz"
        summary_json = run_dir / "summary.json"
        raw_lim20 = run_dir / "eval_raw_zeroshot9_lim20.npz"
        for dtype, tag in [("float32", "f32"), ("bfloat16", "bf16")]:
            out_json = RESULTS_DIR / f"stage3a_eval_verify_hf_{tag}.json"
            subprocess.run(
                [
                    EVAL_PYTHON, "-u", "-m", "llm.eval_tasks_lm", "verify-hf",
                    "--ckpt", str(ckpt_npz),
                    "--model-cfg-json", str(summary_json),
                    "--raw-scores", str(raw_lim20),
                    "--suite", "zeroshot9",
                    "--limit", "20",
                    "--dtype", dtype,
                    "--out", str(out_json),
                ],
                cwd=str(REPO_ROOT),
                check=True,
            )
    finally:
        cleanup_checkpoints_everywhere()
        _log_cluster_df(f"post-verify-hf-{run_name}")


def _run_32tpu_arm(
    arm: dict[str, Any],
    split: str,
    total_steps: int,
    warmup_steps: int,
    eval_every: int,
    eval_zeroshot: bool = False,
    verify_hf: bool = False,
    skip_existing: bool = True,
) -> dict[str, Any]:
    run_name = arm["run_name"]
    run_dir = RESULTS_DIR / run_name
    summary_file = run_dir / "summary.json"
    check_worker_disk(min_free_gb=15.0)

    if skip_existing and summary_file.exists():
        print(f"[stage3a] Reusing existing {summary_file}", flush=True)
        with open(summary_file, "r") as f:
            s = json.load(f)
    else:
        cleanup_checkpoints_everywhere()
        run_on_all_workers(f"rm -rf {run_dir}")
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
        caches: list[str] = []
        if eval_zeroshot:
            caches.append(str(CACHE_ZEROSHOT9))
        if verify_hf:
            caches.append(str(CACHE_ZEROSHOT9_LIM20))
            cli.append("--save-eval-params")
        else:
            cli.append("--delete-ckpt-on-finish")
        if caches:
            cli.extend(["--eval-caches", *caches])

        launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=18000, stream_all_workers=False)
        host_written = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
        if host_written is None:
            raise RuntimeError(f"Missing summary.json after {run_name}")
        with open(summary_file, "r") as f:
            s = json.load(f)
        if eval_zeroshot:
            _score_zeroshot9(run_dir)
        if verify_hf:
            _verify_hf_on_ckpt(run_name, run_dir)
        else:
            cleanup_checkpoints_everywhere()
            _log_cluster_df(f"post-{run_name}")
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    _log_cluster_df("stage3a-start")
    t_all = time.perf_counter()

    # 1. Quick NorMuon-PE5 1B LR calibration (lr in {0.015, 0.025 (existing exp_d2a_normuon), 0.035})
    print("\n=== Stage 3A.1: NorMuon-PE5 1B LR Calibration ===", flush=True)
    normuon_arms = [
        {
            "run_name": "stage3a_normuon_pe5_1b_lr015_wd05",
            "family": "normuon_calib",
            "lr": 0.015,
            "label": "NorMuon-PE5 1B Calib (lr=0.015, wd=0.05)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--post-norm-mode", "normuon_row", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.50",
                "--lr", "0.015", "--wd", "0.05",
            ],
        },
        {
            "run_name": "exp_d2a_normuon",
            "family": "normuon_calib",
            "lr": 0.025,
            "label": "NorMuon-PE5 1B Calib (lr=0.025, wd=0.05) [Phase 2 Verified]",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--post-norm-mode", "normuon_row", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.50",
                "--lr", "0.025", "--wd", "0.05",
            ],
        },
        {
            "run_name": "stage3a_normuon_pe5_1b_lr035_wd05",
            "family": "normuon_calib",
            "lr": 0.035,
            "label": "NorMuon-PE5 1B Calib (lr=0.035, wd=0.05)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--post-norm-mode", "normuon_row", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.50",
                "--lr", "0.035", "--wd", "0.05",
            ],
        },
    ]

    normuon_rows: list[dict[str, Any]] = []
    for idx, arm in enumerate(normuon_arms):
        _write_status({
            "state": "running",
            "phase": "3A.1_normuon_1b_calib",
            "current_run_name": arm["run_name"],
            "normuon_completed": normuon_rows,
            "muon_3b_completed": [],
        })
        do_verify = (idx == 0)
        s = _run_32tpu_arm(
            arm,
            "1b",
            3840,
            192,
            240,
            eval_zeroshot=do_verify,
            verify_hf=do_verify,
            skip_existing=args.skip_existing,
        )
        row = _summarize_arm(arm, s)
        row["lr"] = arm["lr"]
        row["delta_vs_1b_muon"] = row["final_val_loss"] - REF_1B_MUON
        normuon_rows.append(row)
        print(
            f"<<< [NorMuon Calib] {arm['run_name']}: val={row['final_val_loss']:.5f} "
            f"(delta={row['delta_vs_1b_muon']:+.5f}), step={row['steady_ms_per_step']:.2f}ms",
            flush=True,
        )

    normuon_ranked = sorted(normuon_rows, key=lambda r: r["final_val_loss"])
    best_nm = normuon_ranked[0]
    # If boundary (0.035 or 0.015) won, probe one step outward to ensure peak is cleanly bracketed
    if best_nm["lr"] == 0.035:
        extra_arm = {
            "run_name": "stage3a_normuon_pe5_1b_lr045_wd05",
            "family": "normuon_calib",
            "lr": 0.045,
            "label": "NorMuon-PE5 1B Calib (lr=0.045, wd=0.05)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--post-norm-mode", "normuon_row", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.50",
                "--lr", "0.045", "--wd", "0.05",
            ],
        }
        _write_status({
            "state": "running",
            "phase": "3A.1_normuon_1b_probe",
            "current_run_name": extra_arm["run_name"],
            "normuon_completed": normuon_rows,
            "muon_3b_completed": [],
        })
        s = _run_32tpu_arm(extra_arm, "1b", 3840, 192, 240, eval_zeroshot=False, skip_existing=args.skip_existing)
        row = _summarize_arm(extra_arm, s)
        row["lr"] = extra_arm["lr"]
        row["delta_vs_1b_muon"] = row["final_val_loss"] - REF_1B_MUON
        normuon_rows.append(row)
        print(
            f"<<< [NorMuon Probe] {extra_arm['run_name']}: val={row['final_val_loss']:.5f} "
            f"(delta={row['delta_vs_1b_muon']:+.5f}), step={row['steady_ms_per_step']:.2f}ms",
            flush=True,
        )
    elif best_nm["lr"] == 0.015:
        extra_arm = {
            "run_name": "stage3a_normuon_pe5_1b_lr010_wd05",
            "family": "normuon_calib",
            "lr": 0.010,
            "label": "NorMuon-PE5 1B Calib (lr=0.010, wd=0.05)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--post-norm-mode", "normuon_row", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.50",
                "--lr", "0.010", "--wd", "0.05",
            ],
        }
        _write_status({
            "state": "running",
            "phase": "3A.1_normuon_1b_probe",
            "current_run_name": extra_arm["run_name"],
            "normuon_completed": normuon_rows,
            "muon_3b_completed": [],
        })
        s = _run_32tpu_arm(extra_arm, "1b", 3840, 192, 240, eval_zeroshot=False, skip_existing=args.skip_existing)
        row = _summarize_arm(extra_arm, s)
        row["lr"] = extra_arm["lr"]
        row["delta_vs_1b_muon"] = row["final_val_loss"] - REF_1B_MUON
        normuon_rows.append(row)
        print(
            f"<<< [NorMuon Probe] {extra_arm['run_name']}: val={row['final_val_loss']:.5f} "
            f"(delta={row['delta_vs_1b_muon']:+.5f}), step={row['steady_ms_per_step']:.2f}ms",
            flush=True,
        )

    normuon_ranked = sorted(normuon_rows, key=lambda r: r["final_val_loss"])
    best_normuon_lr = normuon_ranked[0]["lr"]
    print(f"\n[Stage 3A.1 Winner] NorMuon-PE5 peak LR = {best_normuon_lr} (val={normuon_ranked[0]['final_val_loss']:.5f})", flush=True)

    # 2. Muon-PE5 3B Horizon LR Control
    print("\n=== Stage 3A.2: Muon-PE5 3B Horizon LR Control ===", flush=True)
    muon_3b_lr015_arm = {
        "run_name": "stage3a_muon_pe5_3b_lr015_wd05",
        "family": "muon_3b_ctrl",
        "lr": 0.015,
        "label": "Muon-PE5 3B Horizon Control (lr=0.015, wd=0.05)",
        "extra_args": [
            "--opt-type", "muon", "--muon-poly", "polar_express_5",
            "--lr", "0.015", "--wd", "0.05",
        ],
    }
    _write_status({
        "state": "running",
        "phase": "3A.2_muon_3b_ctrl",
        "current_run_name": muon_3b_lr015_arm["run_name"],
        "normuon_completed": normuon_ranked,
        "selected_normuon_lr": best_normuon_lr,
        "muon_3b_completed": [],
    })
    s_m15 = _run_32tpu_arm(muon_3b_lr015_arm, "3b", 11460, 573, 477, eval_zeroshot=True, skip_existing=args.skip_existing)
    row_m15 = _summarize_arm(muon_3b_lr015_arm, s_m15)
    row_m15["lr"] = 0.015
    row_m15["delta_vs_3b_lr025"] = row_m15["final_val_loss"] - REF_3B_MUON_LR025

    muon_3b_rows = [
        {
            "run_name": "main_3b_muon_pe5",
            "lr": 0.025,
            "final_val_loss": REF_3B_MUON_LR025,
            "delta_vs_3b_lr025": 0.0,
        },
        row_m15,
    ]
    print(
        f"<<< [Muon 3B Ctrl] lr=0.015: val={row_m15['final_val_loss']:.5f} "
        f"(vs lr=0.025's {REF_3B_MUON_LR025:.5f}: delta={row_m15['delta_vs_3b_lr025']:+.5f})",
        flush=True,
    )

    if row_m15["final_val_loss"] < REF_3B_MUON_LR025:
        print("[Stage 3A.2] lr=0.015 beat lr=0.025 -> running conditional lr=0.020 3B control!", flush=True)
        muon_3b_lr020_arm = {
            "run_name": "stage3a_muon_pe5_3b_lr020_wd05",
            "family": "muon_3b_ctrl",
            "lr": 0.020,
            "label": "Muon-PE5 3B Horizon Control (lr=0.020, wd=0.05)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--lr", "0.020", "--wd", "0.05",
            ],
        }
        _write_status({
            "state": "running",
            "phase": "3A.2_muon_3b_ctrl_cond",
            "current_run_name": muon_3b_lr020_arm["run_name"],
            "normuon_completed": normuon_ranked,
            "selected_normuon_lr": best_normuon_lr,
            "muon_3b_completed": muon_3b_rows,
        })
        s_m20 = _run_32tpu_arm(muon_3b_lr020_arm, "3b", 11460, 573, 477, eval_zeroshot=True, skip_existing=args.skip_existing)
        row_m20 = _summarize_arm(muon_3b_lr020_arm, s_m20)
        row_m20["lr"] = 0.020
        row_m20["delta_vs_3b_lr025"] = row_m20["final_val_loss"] - REF_3B_MUON_LR025
        muon_3b_rows.append(row_m20)
        print(
            f"<<< [Muon 3B Ctrl] lr=0.020: val={row_m20['final_val_loss']:.5f} "
            f"(vs lr=0.025's {REF_3B_MUON_LR025:.5f}: delta={row_m20['delta_vs_3b_lr025']:+.5f})",
            flush=True,
        )
    else:
        print("[Stage 3A.2] lr=0.025 remains Muon-PE5 3B peak -> skipping lr=0.020 per protocol.", flush=True)

    muon_3b_ranked = sorted(muon_3b_rows, key=lambda r: r["final_val_loss"])
    best_muon_3b_lr = muon_3b_ranked[0]["lr"]

    summary = {
        "wall_sec": time.perf_counter() - t_all,
        "normuon_1b_calibration": normuon_ranked,
        "selected_normuon_lr": best_normuon_lr,
        "muon_3b_control": muon_3b_ranked,
        "selected_muon_3b_lr": best_muon_3b_lr,
    }
    _write_status({"state": "completed", **summary})
    with open(RESULTS_DIR / "stage3a_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== STAGE 3A COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
