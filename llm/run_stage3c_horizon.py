"""Stage 3C Horizon-Controlled 10B Comparison (all 4 optimizers at matched lr=0.012, wd=0.05).

Because the 1B sweep's rapid cosine cooldown selected lr=0.018 (+50% over lr=0.012) for
NorMuon-PE5, BP-SAGION Uniform, and BP-SAGION Selective while Muon-PE5 landed at lr=0.012
(and lr=0.018 incurred a uniform ~28 mnat 10B-horizon overshoot across all three), this
script runs NorMuon-PE5, BP-SAGION Uniform, and BP-SAGION Selective at the exact horizon-
calibrated lr=0.012, wd=0.05 (reusing the completed Muon-PE5 lr=0.012 10B run) with
BP-SAGION geometric hyperparameters strictly unchanged from 125M.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from llm.cluster import REPO_ROOT, sync_code_to_workers
from llm.run_stage3c_main import (
    LOGS_DIR,
    RESULTS_DIR,
    TOTAL_STEPS_10B,
    _run_or_load_arm,
    attach_relative_savings,
    build_stage3c_record,
)
from llm.run_stage3c_sweep import OPTIMIZER_SPECS


def _write_horizon_status(payload: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "stage3c_horizon_status.json", "w") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.012)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false", default=True)
    args = parser.parse_args()

    by_opt_spec = {s["optimizer"]: s for s in OPTIMIZER_SPECS}
    run_order = [
        ("muon_pe5", f"stage3c_10b_muon_pe5_s{args.seed}"),
        ("bp_sagion_selective", f"stage3c_10b_hctrl_bp_sagion_selective_s{args.seed}"),
        ("normuon_pe5", f"stage3c_10b_hctrl_normuon_pe5_s{args.seed}"),
        ("bp_sagion_uniform", f"stage3c_10b_hctrl_bp_sagion_uniform_s{args.seed}"),
    ]

    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    sync_code_to_workers()

    records: list[dict[str, Any]] = []
    fresh_done = 0
    fresh_elapsed = 0.0

    for idx, (opt, run_name) in enumerate(run_order):
        spec = by_opt_spec[opt]
        rem_arms = len(run_order) - idx
        avg_arm = (fresh_elapsed / fresh_done) if fresh_done > 0 else 9800.0
        _write_horizon_status({
            "stage": "stage3c_horizon",
            "status": "running",
            "lr": args.lr,
            "wd": args.wd,
            "current_arm": run_name,
            "completed_arms": idx,
            "total_arms": len(run_order),
            "elapsed_sec": time.perf_counter() - t_start,
            "eta_sec": rem_arms * avg_arm if idx > 0 else 3 * 9800.0,
            "records": [{k: v for k, v in r.items() if k != "val_history"} for r in records],
        })

        t_arm = time.perf_counter()
        s, zs, mmlu0, mmlu5 = _run_or_load_arm(
            spec,
            lr=args.lr,
            wd=args.wd,
            seed=args.seed,
            skip_existing=args.skip_existing,
            run_name_override=run_name,
        )
        dt_arm = time.perf_counter() - t_arm
        if dt_arm > 120.0:
            fresh_done += 1
            fresh_elapsed += dt_arm
        records.append(build_stage3c_record(spec, run_name, args.lr, args.wd, args.seed, s, zs, mmlu0, mmlu5))

    attach_relative_savings(records)

    payload = {
        "stage": "stage3c_horizon",
        "lr": args.lr,
        "wd": args.wd,
        "seed": args.seed,
        "total_steps": TOTAL_STEPS_10B,
        "tokens_target": TOTAL_STEPS_10B * 32 * 4 * 2048,
        "total_wall_sec": time.perf_counter() - t_start,
        "records": records,
    }
    with open(RESULTS_DIR / "stage3c_horizon_summary.json", "w") as f:
        json.dump(payload, f, indent=2)
    _write_horizon_status({
        "stage": "stage3c_horizon",
        "status": "complete",
        "lr": args.lr,
        "wd": args.wd,
        "current_arm": None,
        "completed_arms": len(records),
        "total_arms": len(run_order),
        "elapsed_sec": time.perf_counter() - t_start,
        "eta_sec": 0.0,
        "records": [{k: v for k, v in r.items() if k != "val_history"} for r in records],
    })

    print("\n=== STAGE 3C HORIZON-CONTROLLED (lr=0.012, wd=0.05) 350M x 10B COMPLETE ===", flush=True)
    for r in records:
        print(
            f"  {r['optimizer']:22s} | val={r['final_val_loss']:.5f} ppl={r['final_val_ppl']:.3f} | "
            f"ZS9_pri={r['zeroshot9']['macro_avg_primary']*100:.2f}% | "
            f"MMLU0={r['mmlu0']['mmlu_acc']*100:.2f}% | MMLU5={r['mmlu5']['mmlu_acc']*100:.2f}% | "
            f"tok_save_muon={r.get('tok_save_vs_muon_pct', 0.0):+.2f}% | "
            f"wall_save_muon={r.get('wall_save_vs_muon_pct', 0.0):+.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
