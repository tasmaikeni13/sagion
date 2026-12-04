"""Stage 3C Main Showdown: 350M x 10B Tokens across Muon-PE5, NorMuon-PE5, BP-SAGION Uniform & Selective.

Reads independently tuned (lr, wd) per optimizer from `llm/results/stage3c_sweep_summary.json`
(keeping BP-SAGION geometry unchanged from 125M: Zero-Retuning Geometry Test),
trains each optimizer for 10.00B tokens (`38,148` steps @ 262,144 tok/step) across 32 TPUs,
evaluates `zeroshot9`, `mmlu0`, and `mmlu5`, deletes all checkpoints immediately after each run,
and writes `llm/results/stage3c_main_summary.json`.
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
    WORKERS,
    check_worker_disk,
    cleanup_checkpoints_everywhere,
    fetch_dir_from_any_worker,
    launch_32tpu_job,
    run_on_all_workers,
    run_on_worker,
    sync_code_to_workers,
)
from llm.run_stage3c_sweep import MODEL_ARGS_350M, OPTIMIZER_SPECS
from llm.run_sweep import _summarize_arm
from llm.summarize_3b import _interp_crossing

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "stage3c_main"
EVAL_PYTHON = "/home/tasma/.venv_eval/bin/python"

CACHE_ZEROSHOT9 = REPO_ROOT / "data" / "eval_cache" / "eval_cache_zeroshot9.npz"
CACHE_MMLU0 = REPO_ROOT / "data" / "eval_cache" / "eval_cache_mmlu0.npz"
CACHE_MMLU5 = REPO_ROOT / "data" / "eval_cache" / "eval_cache_mmlu5.npz"

# 38,148 * 262,144 = 10,000,273,408 tokens (< 38,528 max_steps on distributed 10.10B shards)
TOTAL_STEPS_10B = 38148
WARMUP_STEPS_10B = 1907
EVAL_EVERY_10B = 1525
EVAL_STEPS_10B = 64

ZEROSHOT9_TASKS = [
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "piqa",
    "winogrande",
    "sciq",
    "openbookqa",
    "boolq",
    "lambada_openai",
]


def _log_cluster_df(tag: str) -> dict[str, Any]:
    res = run_on_all_workers("df -h / | tail -n 1")
    out = {w["name"]: r.stdout.strip() for w, r in res}
    print(f"[df -h | {tag}] {out}", flush=True)
    return out


def _cleanup_remote_result_dir(run_dir: Path) -> None:
    for w in WORKERS:
        if not w["is_local"]:
            run_on_worker(w, f"rm -rf {run_dir}")


def _score_suite(run_dir: Path, suite: str) -> dict[str, Any]:
    out_json = run_dir / f"{suite}_eval.json"
    if out_json.exists():
        with open(out_json, "r") as f:
            return json.load(f)
    raw_npz = run_dir / f"eval_raw_{suite}.npz"
    if not raw_npz.exists():
        raise FileNotFoundError(f"Missing {raw_npz}")
    subprocess.run(
        [
            EVAL_PYTHON, "-u", "-m", "llm.eval_tasks_lm", "score",
            "--suite", suite,
            "--raw-scores", str(raw_npz),
            "--out", str(out_json),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    with open(out_json, "r") as f:
        return json.load(f)


def _write_status(payload: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "stage3c_main_status.json", "w") as f:
        json.dump(payload, f, indent=2)


def _run_or_load_arm(
    spec: dict[str, Any],
    lr: float,
    wd: float,
    seed: int,
    skip_existing: bool = True,
    run_name_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    opt = spec["optimizer"]
    run_name = run_name_override or f"stage3c_10b_{opt}_s{seed}"
    run_dir = RESULTS_DIR / run_name
    summary_file = run_dir / "summary.json"
    raw_files = [
        run_dir / "eval_raw_zeroshot9.npz",
        run_dir / "eval_raw_mmlu0.npz",
        run_dir / "eval_raw_mmlu5.npz",
    ]

    if skip_existing and summary_file.exists() and all(p.exists() for p in raw_files):
        print(f"[stage3c_main] Reusing completed training for {run_name}", flush=True)
    else:
        check_worker_disk(min_free_gb=15.0)
        cleanup_checkpoints_everywhere()
        run_on_all_workers(f"rm -rf {run_dir}")

        cli = [
            "--run-name", run_name,
            "--split", "10b",
            "--seed", str(seed),
            *MODEL_ARGS_350M,
            "--total-steps", str(TOTAL_STEPS_10B),
            "--warmup-steps", str(WARMUP_STEPS_10B),
            "--log-every", "120",
            "--eval-every", str(EVAL_EVERY_10B),
            "--eval-steps", str(EVAL_STEPS_10B),
            "--aux-lr", "0.0008",
            "--min-lr-ratio", "0.1",
            "--lr", str(lr),
            "--wd", str(wd),
            "--delete-ckpt-on-finish",
            "--eval-caches", str(CACHE_ZEROSHOT9), str(CACHE_MMLU0), str(CACHE_MMLU5),
            *spec["opt_args"],
        ]
        launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=21600, stream_all_workers=True)
        host = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
        if host is None:
            raise RuntimeError(f"Missing summary.json after {run_name}")
        _cleanup_remote_result_dir(run_dir)
        cleanup_checkpoints_everywhere()
        _log_cluster_df(f"post-{run_name}")
        check_worker_disk(min_free_gb=15.0)

    with open(summary_file, "r") as f:
        s = json.load(f)
    zs = _score_suite(run_dir, "zeroshot9")
    mmlu0 = _score_suite(run_dir, "mmlu0")
    mmlu5 = _score_suite(run_dir, "mmlu5")
    return s, zs, mmlu0, mmlu5


def build_stage3c_record(
    spec: dict[str, Any],
    run_name: str,
    lr: float,
    wd: float,
    seed: int,
    s: dict[str, Any],
    zs: dict[str, Any],
    mmlu0: dict[str, Any],
    mmlu5: dict[str, Any],
) -> dict[str, Any]:
    opt = spec["optimizer"]
    label = f"{spec['display']} (lr={lr}, wd={wd})"
    arm_meta = {
        "run_name": run_name,
        "family": opt,
        "label": label,
    }
    rec = _summarize_arm(arm_meta, s)
    rec["optimizer"] = opt
    rec["seed"] = seed
    rec["lr"] = lr
    rec["wd"] = wd
    rec["val_history"] = s.get("val_history", [])
    rec["zeroshot9"] = zs
    rec["zs9_8task_no_boolq_primary"] = sum(
        float(zs["tasks"][t]["primary"]) for t in ZEROSHOT9_TASKS if t != "boolq"
    ) / 8.0
    rec["mmlu0"] = {
        "mmlu_acc": float(mmlu0["mmlu_acc"]),
        "mmlu_acc_stderr": float(mmlu0["mmlu_acc_stderr"]),
        "groups": mmlu0.get("groups", {}),
        "num_subtasks": int(mmlu0.get("num_subtasks", 0)),
    }
    rec["mmlu5"] = {
        "mmlu_acc": float(mmlu5["mmlu_acc"]),
        "mmlu_acc_stderr": float(mmlu5["mmlu_acc_stderr"]),
        "groups": mmlu5.get("groups", {}),
        "num_subtasks": int(mmlu5.get("num_subtasks", 0)),
    }
    return rec


def attach_relative_savings(records: list[dict[str, Any]]) -> None:
    by_opt = {r["optimizer"]: r for r in records}
    m_rec = by_opt.get("muon_pe5")
    nm_rec = by_opt.get("normuon_pe5")
    for rec in records:
        vh = rec["val_history"]
        if m_rec is not None:
            m_loss = float(m_rec["final_val_loss"])
            m_tok = float(m_rec["total_tokens"])
            m_wall = float(m_rec["total_train_wall_sec"])
            cr = _interp_crossing(vh, m_loss)
            rec["delta_val_vs_muon"] = float(rec["final_val_loss"]) - m_loss
            rec["tok_save_vs_muon_pct"] = (1.0 - cr["tokens"] / m_tok) * 100.0 if cr else 0.0
            rec["wall_save_vs_muon_pct"] = (1.0 - cr["wall_sec"] / m_wall) * 100.0 if cr else 0.0
        if nm_rec is not None:
            nm_loss = float(nm_rec["final_val_loss"])
            nm_tok = float(nm_rec["total_tokens"])
            nm_wall = float(nm_rec["total_train_wall_sec"])
            cr_nm = _interp_crossing(vh, nm_loss)
            rec["delta_val_vs_normuon"] = float(rec["final_val_loss"]) - nm_loss
            rec["tok_save_vs_normuon_pct"] = (1.0 - cr_nm["tokens"] / nm_tok) * 100.0 if cr_nm else 0.0
            rec["wall_save_vs_normuon_pct"] = (1.0 - cr_nm["wall_sec"] / nm_wall) * 100.0 if cr_nm else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false", default=True)
    args = parser.parse_args()

    sweep_path = RESULTS_DIR / "stage3c_sweep_summary.json"
    if not sweep_path.exists():
        raise FileNotFoundError(f"Sweep summary missing: {sweep_path}")
    with open(sweep_path, "r") as f:
        sweep = json.load(f)
    sel = sweep["selected_hyperparams"]

    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    sync_code_to_workers()

    records: list[dict[str, Any]] = []
    for idx, spec in enumerate(OPTIMIZER_SPECS):
        opt = spec["optimizer"]
        hp = sel[opt]
        lr = float(hp["lr"])
        wd = float(hp["wd"])
        run_name = f"stage3c_10b_{opt}_s{args.seed}"

        elapsed = time.perf_counter() - t_start
        avg_arm = elapsed / idx if idx > 0 else 9800.0
        _write_status({
            "stage": "stage3c_main",
            "status": "running",
            "current_arm": run_name,
            "completed_arms": idx,
            "total_arms": len(OPTIMIZER_SPECS),
            "elapsed_sec": elapsed,
            "eta_sec": (len(OPTIMIZER_SPECS) - idx) * avg_arm,
            "records": [{k: v for k, v in r.items() if k != "val_history"} for r in records],
        })

        s, zs, mmlu0, mmlu5 = _run_or_load_arm(spec, lr=lr, wd=wd, seed=args.seed, skip_existing=args.skip_existing)
        records.append(build_stage3c_record(spec, run_name, lr, wd, args.seed, s, zs, mmlu0, mmlu5))

    attach_relative_savings(records)

    payload = {
        "stage": "stage3c_main",
        "seed": args.seed,
        "total_steps": TOTAL_STEPS_10B,
        "tokens_target": TOTAL_STEPS_10B * 32 * 4 * 2048,
        "total_wall_sec": time.perf_counter() - t_start,
        "selected_hyperparams": sel,
        "records": records,
    }
    with open(RESULTS_DIR / "stage3c_main_summary.json", "w") as f:
        json.dump(payload, f, indent=2)
    _write_status({
        "stage": "stage3c_main",
        "status": "complete",
        "current_arm": None,
        "completed_arms": len(records),
        "total_arms": len(OPTIMIZER_SPECS),
        "elapsed_sec": time.perf_counter() - t_start,
        "eta_sec": 0.0,
        "records": [{k: v for k, v in r.items() if k != "val_history"} for r in records],
    })

    print("\n=== STAGE 3C 350M x 10B SHOWDOWN COMPLETE ===", flush=True)
    for r in records:
        print(
            f"  {r['optimizer']:22s} | val={r['final_val_loss']:.5f} ppl={r['final_val_ppl']:.3f} | "
            f"ZS9_pri={r['zeroshot9']['macro_avg_primary']*100:.2f}% | "
            f"MMLU0={r['mmlu0']['mmlu_acc']*100:.2f}% | MMLU5={r['mmlu5']['mmlu_acc']*100:.2f}% | "
            f"tok_save_muon={r.get('tok_save_vs_muon_pct', 0.0):+.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
