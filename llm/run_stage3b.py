"""Stage 3B: 125M x 3B Tokens — 3-Seed Main Validation + 0-Shot Benchmarks + Go/No-Go Gate."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from llm.cluster import (
    REPO_ROOT,
    WORKERS,
    check_worker_disk,
    cleanup_checkpoints_everywhere,
    fetch_dir_from_any_worker,
    launch_32tpu_job,
    run_on_all_workers,
    run_on_worker,
)
from llm.run_sweep import _summarize_arm
from llm.summarize_3b import _interp_crossing

RESULTS_DIR = REPO_ROOT / "llm" / "results"
LOGS_DIR = REPO_ROOT / "logs" / "stage3b"
EVAL_PYTHON = "/home/tasma/.venv_eval/bin/python"
CACHE_ZEROSHOT9 = REPO_ROOT / "data" / "eval_cache" / "eval_cache_zeroshot9.npz"

SEEDS = [42, 1337, 2026]
TOTAL_STEPS_3B = 11460
WARMUP_STEPS_3B = 573
EVAL_EVERY_3B = 477

TASKS_ORDER = [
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
    """After fetching results to w-0, remove duplicate result files from w-1..w-7."""
    for w in WORKERS:
        if not w["is_local"]:
            run_on_worker(w, f"rm -rf {run_dir}")


def _score_zeroshot9(run_dir: Path) -> dict[str, Any]:
    out_json = run_dir / "zeroshot9_eval.json"
    if out_json.exists():
        with open(out_json, "r") as f:
            return json.load(f)
    raw_npz = run_dir / "eval_raw_zeroshot9.npz"
    if not raw_npz.exists():
        raise FileNotFoundError(f"Missing {raw_npz}")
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


def _write_status(payload: dict[str, Any]) -> None:
    with open(RESULTS_DIR / "stage3b_status.json", "w") as f:
        json.dump(payload, f, indent=2)


def _load_stage3a_lrs() -> tuple[float, float]:
    s3a_path = RESULTS_DIR / "stage3a_summary.json"
    if not s3a_path.exists():
        raise FileNotFoundError(f"Stage 3A summary not found at {s3a_path}")
    with open(s3a_path, "r") as f:
        s3a = json.load(f)
    return float(s3a["selected_muon_3b_lr"]), float(s3a["selected_normuon_lr"])


def _stage3a_reuse_source(muon_lr: float) -> Path | None:
    if abs(muon_lr - 0.015) < 1e-6:
        cand = RESULTS_DIR / "stage3a_muon_pe5_3b_lr015_wd05"
    elif abs(muon_lr - 0.020) < 1e-6:
        cand = RESULTS_DIR / "stage3a_muon_pe5_3b_lr020_wd05"
    else:
        return None
    if (cand / "summary.json").exists() and (cand / "zeroshot9_eval.json").exists():
        return cand
    return None


def _build_arms(muon_lr: float, normuon_lr: float) -> list[dict[str, Any]]:
    muon_lr_str = f"{muon_lr:.3f}"
    normuon_lr_str = f"{normuon_lr:.3f}"
    opt_specs = [
        {
            "optimizer": "muon_pe5",
            "display": f"Muon-PE5 (lr={muon_lr_str}, wd=0.05)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--lr", muon_lr_str, "--wd", "0.05",
            ],
        },
        {
            "optimizer": "normuon_pe5",
            "display": f"NorMuon-PE5 (lr={normuon_lr_str}, wd=0.05)",
            "extra_args": [
                "--opt-type", "muon", "--muon-poly", "polar_express_5",
                "--post-norm-mode", "normuon_row", "--post-norm-beta2", "0.95", "--post-norm-pow", "0.50",
                "--lr", normuon_lr_str, "--wd", "0.05",
            ],
        },
        {
            "optimizer": "bp_sagion_uniform",
            "display": "BP-SAGION Uniform (c=0.90, p=0.25, lr=0.015, wd=0.05)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.90", "--c-max", "0.90",
                "--spec-mode", "bandpass", "--tilt-power", "0.25",
                "--lr", "0.015", "--wd", "0.05",
            ],
        },
        {
            "optimizer": "bp_sagion_selective",
            "display": "BP-SAGION Selective + MLP NorMuon (lr=0.015, wd=0.05)",
            "extra_args": [
                "--opt-type", "sagion", "--K", "6", "--c-schedule", "fixed", "--c-min", "0.88", "--c-max", "0.96",
                "--spec-mode", "bandpass", "--layer-mode", "step1_selective",
                "--lr", "0.015", "--wd", "0.05",
            ],
        },
    ]

    arms: list[dict[str, Any]] = []
    for seed in SEEDS:
        for spec in opt_specs:
            arms.append({
                "run_name": f"stage3b_{spec['optimizer']}_s{seed}",
                "optimizer": spec["optimizer"],
                "family": spec["optimizer"],
                "seed": seed,
                "label": f"{spec['display']} [seed={seed}]",
                "extra_args": spec["extra_args"],
            })
    return arms


def _run_or_load_arm(arm: dict[str, Any], muon_lr: float, skip_existing: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    run_name = arm["run_name"]
    run_dir = RESULTS_DIR / run_name
    summary_file = run_dir / "summary.json"
    zs_file = run_dir / "zeroshot9_eval.json"

    # Check if Stage 3A already produced an exact seed=42 Muon-PE5 3B run + zeroshot9 eval
    if arm["optimizer"] == "muon_pe5" and arm["seed"] == 42 and not (summary_file.exists() and zs_file.exists()):
        src_dir = _stage3a_reuse_source(muon_lr)
        if src_dir is not None:
            print(f"[stage3b] Aliasing verified Stage 3A run {src_dir.name} -> {run_name}", flush=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            for fname in ["summary.json", "train_log.jsonl", "eval_raw_zeroshot9.npz", "zeroshot9_eval.json"]:
                src_f = src_dir / fname
                if src_f.exists():
                    shutil.copy2(src_f, run_dir / fname)

    if skip_existing and summary_file.exists() and zs_file.exists():
        print(f"[stage3b] Reusing completed {run_name}", flush=True)
        with open(summary_file, "r") as f:
            s = json.load(f)
        with open(zs_file, "r") as f:
            zs = json.load(f)
        return s, zs

    if skip_existing and summary_file.exists() and (run_dir / "eval_raw_zeroshot9.npz").exists():
        print(f"[stage3b] Scoring existing raw zeroshot9 for {run_name}", flush=True)
        with open(summary_file, "r") as f:
            s = json.load(f)
        zs = _score_zeroshot9(run_dir)
        return s, zs

    check_worker_disk(min_free_gb=15.0)
    cleanup_checkpoints_everywhere()
    run_on_all_workers(f"rm -rf {run_dir}")

    cli = [
        "--run-name", run_name,
        "--split", "3b",
        "--seed", str(arm["seed"]),
        "--seq-len", "2048",
        "--batch-per-chip", "4",
        "--total-steps", str(TOTAL_STEPS_3B),
        "--warmup-steps", str(WARMUP_STEPS_3B),
        "--log-every", "80",
        "--eval-every", str(EVAL_EVERY_3B),
        "--eval-steps", "64",
        "--aux-lr", "0.0008",
        "--min-lr-ratio", "0.1",
        "--delete-ckpt-on-finish",
        "--eval-caches", str(CACHE_ZEROSHOT9),
        *arm["extra_args"],
    ]
    launch_32tpu_job("llm.train", cli, LOGS_DIR / run_name, timeout=18000, stream_all_workers=False)

    host_written = fetch_dir_from_any_worker(run_dir, run_dir, "summary.json")
    if host_written is None:
        raise RuntimeError(f"Missing summary.json after {run_name}")
    _cleanup_remote_result_dir(run_dir)

    with open(summary_file, "r") as f:
        s = json.load(f)
    zs = _score_zeroshot9(run_dir)
    cleanup_checkpoints_everywhere()
    _log_cluster_df(f"post-{run_name}")
    check_worker_disk(min_free_gb=15.0)
    return s, zs


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in vals],
    }


def aggregate_and_check_gate(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_opt_seed: dict[tuple[str, int], dict[str, Any]] = {
        (r["optimizer"], r["seed"]): r for r in records
    }
    optimizers = ["muon_pe5", "normuon_pe5", "bp_sagion_uniform", "bp_sagion_selective"]

    # Compute per-seed savings vs Muon-PE5 and vs NorMuon-PE5
    for seed in SEEDS:
        m_rec = by_opt_seed.get(("muon_pe5", seed))
        nm_rec = by_opt_seed.get(("normuon_pe5", seed))
        for opt in optimizers:
            rec = by_opt_seed.get((opt, seed))
            if rec is None:
                continue
            vh = rec["val_history"]
            if m_rec is not None:
                m_loss = float(m_rec["final_val_loss"])
                m_tok = float(m_rec["total_tokens"])
                m_wall = float(m_rec["total_train_wall_sec"])
                rec["delta_val_vs_muon"] = float(rec["final_val_loss"]) - m_loss
                cr = _interp_crossing(vh, m_loss)
                rec["tok_save_vs_muon_pct"] = (1.0 - cr["tokens"] / m_tok) * 100.0 if cr else 0.0
                rec["wall_save_vs_muon_pct"] = (1.0 - cr["wall_sec"] / m_wall) * 100.0 if cr else 0.0
            if nm_rec is not None:
                nm_loss = float(nm_rec["final_val_loss"])
                nm_tok = float(nm_rec["total_tokens"])
                nm_wall = float(nm_rec["total_train_wall_sec"])
                rec["delta_val_vs_normuon"] = float(rec["final_val_loss"]) - nm_loss
                cr_nm = _interp_crossing(vh, nm_loss)
                rec["tok_save_vs_normuon_pct"] = (1.0 - cr_nm["tokens"] / nm_tok) * 100.0 if cr_nm else 0.0
                rec["wall_save_vs_normuon_pct"] = (1.0 - cr_nm["wall_sec"] / nm_wall) * 100.0 if cr_nm else 0.0

    summary_by_opt: dict[str, Any] = {}
    for opt in optimizers:
        recs = [by_opt_seed[(opt, s)] for s in SEEDS if (opt, s) in by_opt_seed]
        if not recs:
            continue
        task_stats: dict[str, Any] = {}
        for t in TASKS_ORDER:
            t_entry: dict[str, Any] = {
                "acc": _mean_std([float(r["zeroshot"]["tasks"][t]["acc"]) for r in recs]),
                "primary": _mean_std([float(r["zeroshot"]["tasks"][t]["primary"]) for r in recs]),
            }
            if recs[0]["zeroshot"]["tasks"][t]["acc_norm"] is not None:
                t_entry["acc_norm"] = _mean_std([float(r["zeroshot"]["tasks"][t]["acc_norm"]) for r in recs])
            if t == "lambada_openai":
                t_entry["perplexity"] = _mean_std([float(r["zeroshot"]["tasks"][t]["perplexity"]) for r in recs])
            task_stats[t] = t_entry

        summary_by_opt[opt] = {
            "n_seeds": len(recs),
            "seeds": [r["seed"] for r in recs],
            "final_val_loss": _mean_std([float(r["final_val_loss"]) for r in recs]),
            "final_val_ppl": _mean_std([float(r["final_val_ppl"]) for r in recs]),
            "best_val_loss": _mean_std([float(r["best_val_loss"]) for r in recs]),
            "total_train_wall_sec": _mean_std([float(r["total_train_wall_sec"]) for r in recs]),
            "steady_ms_per_step": _mean_std([float(r["steady_ms_per_step"]) for r in recs]),
            "mfu_pct_exact_causal": _mean_std([float(r["mfu_pct_exact_causal"]) for r in recs]),
            "tok_save_vs_muon_pct": _mean_std([float(r.get("tok_save_vs_muon_pct", 0.0)) for r in recs]),
            "wall_save_vs_muon_pct": _mean_std([float(r.get("wall_save_vs_muon_pct", 0.0)) for r in recs]),
            "tok_save_vs_normuon_pct": _mean_std([float(r.get("tok_save_vs_normuon_pct", 0.0)) for r in recs]),
            "wall_save_vs_normuon_pct": _mean_std([float(r.get("wall_save_vs_normuon_pct", 0.0)) for r in recs]),
            "macro_avg_acc": _mean_std([float(r["zeroshot"]["macro_avg_acc"]) for r in recs]),
            "macro_avg_primary": _mean_std([float(r["zeroshot"]["macro_avg_primary"]) for r in recs]),
            "tasks": task_stats,
        }

    # Paired seed-by-seed win counts & Gate check
    gate: dict[str, Any] = {"complete": len(records) == 12, "candidates": {}}
    if len(records) == 12:
        for cand in ["bp_sagion_uniform", "bp_sagion_selective"]:
            wins_val_muon = sum(
                by_opt_seed[(cand, s)]["final_val_loss"] < by_opt_seed[("muon_pe5", s)]["final_val_loss"]
                for s in SEEDS
            )
            wins_val_normuon = sum(
                by_opt_seed[(cand, s)]["final_val_loss"] < by_opt_seed[("normuon_pe5", s)]["final_val_loss"]
                for s in SEEDS
            )
            wins_wall_muon = sum(
                by_opt_seed[(cand, s)].get("wall_save_vs_muon_pct", 0.0) > 0.0
                for s in SEEDS
            )
            wins_wall_normuon = sum(
                by_opt_seed[(cand, s)].get("wall_save_vs_normuon_pct", 0.0) > 0.0
                for s in SEEDS
            )
            wins_zs_pri_muon = sum(
                by_opt_seed[(cand, s)]["zeroshot"]["macro_avg_primary"]
                >= by_opt_seed[("muon_pe5", s)]["zeroshot"]["macro_avg_primary"]
                for s in SEEDS
            )
            wins_zs_pri_normuon = sum(
                by_opt_seed[(cand, s)]["zeroshot"]["macro_avg_primary"]
                >= by_opt_seed[("normuon_pe5", s)]["zeroshot"]["macro_avg_primary"]
                for s in SEEDS
            )
            mean_zs_pri_cand = summary_by_opt[cand]["macro_avg_primary"]["mean"]
            mean_zs_pri_muon = summary_by_opt["muon_pe5"]["macro_avg_primary"]["mean"]
            mean_zs_pri_nm = summary_by_opt["normuon_pe5"]["macro_avg_primary"]["mean"]

            mean_zs_acc_cand = summary_by_opt[cand]["macro_avg_acc"]["mean"]
            mean_zs_acc_muon = summary_by_opt["muon_pe5"]["macro_avg_acc"]["mean"]
            mean_zs_acc_nm = summary_by_opt["normuon_pe5"]["macro_avg_acc"]["mean"]

            pass_cand = (
                wins_val_muon == 3
                and wins_val_normuon == 3
                and wins_wall_muon == 3
                and wins_wall_normuon == 3
                and (mean_zs_pri_cand >= max(mean_zs_pri_muon, mean_zs_pri_nm) - 0.002)
                and (mean_zs_acc_cand >= max(mean_zs_acc_muon, mean_zs_acc_nm) - 0.002)
            )
            gate["candidates"][cand] = {
                "wins_val_vs_muon": f"{wins_val_muon}/3",
                "wins_val_vs_normuon": f"{wins_val_normuon}/3",
                "wins_wall_vs_muon": f"{wins_wall_muon}/3",
                "wins_wall_vs_normuon": f"{wins_wall_normuon}/3",
                "wins_zeroshot_primary_vs_muon": f"{wins_zs_pri_muon}/3",
                "wins_zeroshot_primary_vs_normuon": f"{wins_zs_pri_normuon}/3",
                "mean_delta_val_vs_muon": summary_by_opt[cand]["final_val_loss"]["mean"] - summary_by_opt["muon_pe5"]["final_val_loss"]["mean"],
                "mean_delta_val_vs_normuon": summary_by_opt[cand]["final_val_loss"]["mean"] - summary_by_opt["normuon_pe5"]["final_val_loss"]["mean"],
                "mean_delta_zs_primary_vs_muon": mean_zs_pri_cand - mean_zs_pri_muon,
                "mean_delta_zs_primary_vs_normuon": mean_zs_pri_cand - mean_zs_pri_nm,
                "pass": pass_cand,
            }
        gate["go_to_350m"] = any(v["pass"] for v in gate["candidates"].values())

    return {
        "summary_by_optimizer": summary_by_opt,
        "per_run_records": [
            {k: v for k, v in r.items() if k != "val_history"} for r in records
        ],
        "gate": gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    _log_cluster_df("stage3b-start")

    muon_lr, normuon_lr = _load_stage3a_lrs()
    print(f"[stage3b] Using calibrated LRs from Stage 3A: Muon-PE5={muon_lr}, NorMuon-PE5={normuon_lr}", flush=True)
    arms = _build_arms(muon_lr, normuon_lr)

    t_all = time.perf_counter()
    records: list[dict[str, Any]] = []

    for idx, arm in enumerate(arms):
        _write_status({
            "state": "running",
            "completed_count": len(records),
            "total_runs": len(arms),
            "current_run_name": arm["run_name"],
            "muon_lr": muon_lr,
            "normuon_lr": normuon_lr,
            "completed": [
                {
                    "run_name": r["run_name"],
                    "optimizer": r["optimizer"],
                    "seed": r["seed"],
                    "final_val_loss": r["final_val_loss"],
                    "macro_avg_acc": r["zeroshot"]["macro_avg_acc"],
                    "macro_avg_primary": r["zeroshot"]["macro_avg_primary"],
                }
                for r in records
            ],
        })
        print(f"\n>>> [Stage 3B {idx + 1}/{len(arms)}] {arm['run_name']} ({arm['label']})", flush=True)
        s, zs = _run_or_load_arm(arm, muon_lr, skip_existing=args.skip_existing)
        row = _summarize_arm(arm, s)
        row["optimizer"] = arm["optimizer"]
        row["seed"] = arm["seed"]
        row["val_history"] = s["val_history"]
        row["zeroshot"] = {
            "macro_avg_acc": zs["macro_avg_acc"],
            "macro_avg_primary": zs["macro_avg_primary"],
            "tasks": zs["tasks"],
        }
        records.append(row)
        print(
            f"<<< [Stage 3B] {arm['run_name']}: val={row['final_val_loss']:.5f}, "
            f"ppl={row['final_val_ppl']:.3f}, ms={row['steady_ms_per_step']:.2f}, "
            f"MFU={row['mfu_pct_exact_causal']:.2f}%, "
            f"ZS_acc={zs['macro_avg_acc']*100:.2f}%, ZS_pri={zs['macro_avg_primary']*100:.2f}%",
            flush=True,
        )

        # Save incremental aggregate after every run
        agg = aggregate_and_check_gate(records)
        agg["wall_sec"] = time.perf_counter() - t_all
        agg["muon_lr"] = muon_lr
        agg["normuon_lr"] = normuon_lr
        with open(RESULTS_DIR / "stage3b_summary.json", "w") as f:
            json.dump(agg, f, indent=2)

    final_agg = aggregate_and_check_gate(records)
    final_agg["wall_sec"] = time.perf_counter() - t_all
    final_agg["muon_lr"] = muon_lr
    final_agg["normuon_lr"] = normuon_lr
    with open(RESULTS_DIR / "stage3b_summary.json", "w") as f:
        json.dump(final_agg, f, indent=2)
    _write_status({"state": "completed", **final_agg})
    print("\n=== STAGE 3B COMPLETE ===", flush=True)
    print(json.dumps(final_agg["gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
