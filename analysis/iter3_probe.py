"""Quick 4-8 chip probe for Stage 1B Iter 3 design hypotheses."""
import argparse, json, time
from analysis.cluster_runner import RESULTS_DIR, run_32chip_shards
from analysis.stage1b_iter2 import run_quadratics_iter2, run_mlp_iter2, run_transformer_iter2, _fine_lr_grid

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--output")
    p.add_argument("--run-all", action="store_true")
    args = p.parse_args()
    if args.run_all:
        fine = [0.002, 0.0035, 0.006, 0.01, 0.018, 0.032, 0.056, 0.1, 0.18]
        shards = []
        # 1. T1 pure small c + norm_sgd + omega check
        for reg in ["stationary_low_snr", "annealing_snr"]:
            for oname, ocfg in [
                ("norm_sgd", {}),
                ("fans_v1", {"c_budget": 0.03, "K": 4, "omega": 0.0}),
                ("fans_v1", {"c_budget": 0.06, "K": 4, "omega": 0.0}),
                ("fans_v1", {"c_budget": 0.15, "K": 4, "omega": 0.20}),
                ("fans_v1", {"c_budget": 0.15, "K": 3, "omega": 0.0}),
            ]:
                shards.append({
                    "mode": "task1_quadratics", "d": 512, "steps": 500, "regime": reg,
                    "opt_name": oname, "opt_cfg": ocfg,
                    "lr_grid": _fine_lr_grid(oname, ocfg, fine),
                    "tune_seeds": [1, 2], "eval_seeds": list(range(101, 109)),
                })
        # 2. T2 deep_linear high c + K=3 check
        for oname, ocfg in [
            ("fans_v1", {"c_budget": 0.85, "K": 4, "omega": 0.0}),
            ("fans_v1", {"c_budget": 0.92, "K": 4, "omega": 0.0}),
            ("norm_sgd", {}),
        ]:
            shards.append({
                "mode": "task2_mlp_mup", "d": 512, "aspect": 1, "arch": "deep_linear",
                "steps": 350, "batch_size": 64, "label_noise": 0.35,
                "opt_name": oname, "opt_cfg": ocfg,
                "lr_grid": _fine_lr_grid(oname, ocfg, fine),
                "tune_seeds": [11, 12], "eval_seeds": list(range(201, 209)),
            })
        # 3. T3 noise sweep (noise=0.4 vs 2.0) + high c + K=3
        for noise in [0.40, 2.00]:
            for oname, ocfg in [
                ("muon_ns5", {}),
                ("muon_pe5", {}),
                ("fans_v1", {"c_budget": 0.25, "K": 3, "omega": 0.0}),
                ("fans_v1", {"c_budget": 0.35, "K": 4, "omega": 0.0}),
                ("fans_v1", {"c_budget": 0.85, "K": 4, "omega": 0.0}),
                ("fans_v1", {"c_budget": 0.15, "K": 4, "omega": 0.20}),
                ("norm_sgd", {}),
            ]:
                shards.append({
                    "mode": "task3_transformer", "d": 256, "steps": 350, "label_noise": noise,
                    "opt_name": oname, "opt_cfg": ocfg,
                    "lr_grid": _fine_lr_grid(oname, ocfg, fine),
                    "tune_seeds": [21, 22], "eval_seeds": list(range(301, 309)),
                })
        t0 = time.perf_counter()
        res = run_32chip_shards("analysis/iter3_probe.py", shards, job_tag="i3_probe", chips_per_slot=1, skip_existing=True)
        print(f"Probe done in {time.perf_counter()-t0:.1f}s ({len(res)} shards)")
        for r in res:
            st = r.get("final_loss_stats") or r.get("final_val_stats")
            tag = f"{r['mode']}:{r.get('regime', r.get('arch', r.get('label_noise','')))}"
            if r["mode"] == "task3_transformer":
                # print noise from cfg by matching or inspect output
                pass
            print(f"  {tag:36s} {r['opt_name']:10s} {str(r['opt_cfg']):32s} mean={st['mean']:.5f} [{st['ci_lo']:.5f},{st['ci_hi']:.5f}] lr={r['best_lr']}")
        return

    with open(args.config) as f:
        cfg = json.load(f)
    m = cfg["mode"]
    if m == "task1_quadratics":
        res = run_quadratics_iter2(cfg)
    elif m == "task2_mlp_mup":
        res = run_mlp_iter2(cfg)
    else:
        res = run_transformer_iter2(cfg)
        res["label_noise"] = cfg["label_noise"]
    with open(args.output, "w") as f:
        json.dump(res, f)

if __name__ == "__main__":
    main()
