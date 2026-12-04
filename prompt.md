# Mission: Phase 3 — Multi-Seed 125M Validation, Zero-Shot Benchmarks, 350M×10B Scale-Up & Final Theory/Lean 4 Formalization

You are the Lead ML Research & Systems Engineer executing the final validation, scale-up, and formalization phase of **BP-SAGION** on our **Google Cloud TPU v4-64 pod (32 TPU v4 chips across 8 workers)**.

**Starting Point:** Inspect the workspace and load the finalized Phase 2 results (`125M` 1B sweeps, 3B showdown results, `sagion.md`, `formal/`, and the JAX + Pallas TPU v4-64 training harness).

**Autonomy, Sub-Agents & Research Freedom:**
- You are explicitly encouraged to **deploy parallel sub-agents** (e.g., for evaluation harness integration, data preparation, theory writing, and Lean 4 formalization) and **search the internet** whenever helpful (for `lm-evaluation-harness` / JAX TPU zero-shot evaluation tooling, NorMuon-PE5 exact implementation details, 350M Llama architecture/$\mu$P scaling conventions, and Lean 4 / Mathlib references).
- You have full ownership over code structure, scripts, and configs, subject to the strict scientific, hardware, and storage rules below.

---

## Mandatory Hardware & Disk-Hygiene Rules (NON-NEGOTIABLE)

1. **Use all 32 TPU v4 chips (all 8 workers)** for every training run and sweep arm.
2. **Strict Train → Benchmark → Delete-Checkpoint Lifecycle (Prevent Disk-Full Crashes):**
   - **Never accumulate checkpoints on disk.** For *every* main training run (both 125M and 350M):
     1. Train the run to completion (saving only the minimal final checkpoint needed for evaluation, or evaluating in-memory/from a single final checkpoint).
     2. Immediately run the full held-out validation + zero-shot downstream benchmark suite on that model.
     3. Verify that all metrics, trajectories, and per-task benchmark JSON results are safely written and persisted (and check disk integrity).
     4. **Immediately delete the model & optimizer checkpoint files across ALL 8 workers** (and any temporary converted HuggingFace weight exports), then log `df -h` to confirm disk space is reclaimed *before* launching the next run.
   - **Hyperparameter Sweep Arms:** Do not retain checkpoints from sweep arms; delete any temporary artifacts across all 8 workers immediately after each arm finishes.
   - Monitor disk usage on all 8 workers before downloading the 10B FineWeb-Edu split to ensure plenty of headroom for tokenized data + one active checkpoint at a time.

---

## Optimizer Lineup (4 Contenders, Strict Parity)

Keep identical initialization (per seed), identical token stream, identical auxiliary AdamW (embeddings, LM head, 1D norms), identical schedule shape, and identical held-out/zero-shot evaluation across all 4 optimizers:
1. **`Muon-PE5`** (strongest Polar-Express Muon baseline).
2. **`NorMuon-PE5`** (Polar-Express Muon + neuron/row-wise second-moment normalization—strongest modern Muon successor in literature, so we prove BP-SAGION beats *both* Muon and NorMuon).
3. **`BP-SAGION Uniform`** (pure Band-Pass FANS with uniform `c=0.90, p=0.25`, zero per-role multipliers, no NorMuon).
4. **`BP-SAGION Selective`** (Band-Pass FANS + layer-selective role geometry + MLP NorMuon).

---

## Stage 3A: Fast Pre-Flight Controls at 125M (Only What's Needed)

Before launching the 3-seed 125M matrix, resolve two quick fairness gaps (deleting any temporary checkpoints immediately after each run):
1. **3B Horizon LR Control for `Muon-PE5`:** Run `Muon-PE5` at `lr=0.015, wd=0.05` on 125M × 3B (and `lr=0.020, wd=0.05` only if `0.015` beats `lr=0.025`'s `2.73328`) so Muon's true 3B-horizon peak LR is 100% verified and unassailable.
2. **Quick `NorMuon-PE5` LR Calibration:** Run a minimal 2–3 arm 1B check (e.g., `lr ∈ {0.015, 0.025, 0.035}` with `wd=0.05`, or match literature scaling) so `NorMuon-PE5` enters the 3B multi-seed run at its true peak rather than an uncalibrated default.
3. **Verify Zero-Shot Evaluation Pipeline:** Build and sanity-check a fast, reproducible **0-shot downstream benchmark evaluator** (using `lm-evaluation-harness` or a verified TPU-batched JAX log-likelihood evaluator cross-checked against `lm-eval` on a test checkpoint so results match standard published conventions). Standard 0-shot suite:
   - `ARC-Easy`, `ARC-Challenge`, `HellaSwag`, `PIQA`, `WinoGrande`, `SciQ`, `OpenBookQA`, `BoolQ`, and `LAMBADA (OpenAI)` (both accuracy and perplexity).
   - Report standard `acc` and length-normalized `acc_norm` (where applicable), plus macro average across tasks.

---

## Stage 3B: 125M × 3B Tokens — 3-Seed Main Validation + Zero-Shot Benchmarks

Run **3 paired random seeds** (e.g., `seed ∈ {42, 1337, 2026}`) for each of the **4 optimizers** (**12 runs total**, 3B FineWeb-Edu tokens per run, across all 32 TPUs).
- For every single `(optimizer, seed)` run:
  1. Train to 3.0B tokens (logging periodic held-out val loss, wall-clock time, ms/step, MFU, and internal optimizer health diagnostics).
  2. Immediately evaluate the finished model on the full **0-shot downstream benchmark suite**.
  3. Save all JSON logs/results and **immediately delete the checkpoint across all 8 workers** before moving to the next run.
- After all 12 runs finish, compute **mean ± std** across the 3 seeds for validation loss, validation PPL, token savings, TPU v4 wall-clock savings, every individual 0-shot task, and overall 0-shot average, plus paired seed-by-seed win counts.

### Mandatory Go / No-Go Gate Before 350M × 10B
Evaluate the 125M 3-seed summary rigorously:
- **PROCEED automatically to Stage 3C (350M × 10B)** IF `BP-SAGION` (Uniform and/or Selective) consistently beats both `Muon-PE5` and `NorMuon-PE5` across all 3 seeds on 3B validation loss AND wall-clock efficiency, AND shows competitive or superior average 0-shot downstream accuracy without instability.
- **STOP and report to me before starting 350M** IF `Muon-PE5` (at its 3B-tuned LR) or `NorMuon-PE5` closes the gap to noise-level, if results are inconsistent across seeds, or if 0-shot downstream tasks show a surprising regression despite lower validation loss.

---

## Stage 3C: 350M × 10B Tokens Scale-Up (1 Seed per Optimizer + Zero-Shot Benchmarks)

*(Execute only if Stage 3B passes the Go/No-Go Gate.)*

### 1. Data & Architecture
- **10B-Token FineWeb-Edu Dataset:** Download and tokenize a full **10.0B-token** FineWeb-Edu training split (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) while keeping a strictly non-overlapping held-out validation split. Verify disk availability across workers before/after tokenization.
- **Modern ~350M Llama-Style Transformer:** Scale cleanly using modern TPU-friendly dimensions (e.g., `d_model=1024`, `n_layers=24`, `n_heads=16`, `head_dim=64`, SwiGLU FFN aligned to multiples of 128, RoPE, RMSNorm, QK-Norm, split Q/K/V/O and split gate/up/down, Pallas SplashAttention/FlashAttention). Choose an efficient global batch size for 10B tokens (e.g., 524,288 tokens/step $\implies \sim 19,073$ steps) that maximizes TPU v4-64 MFU.

### 2. Principled, Compute-Efficient 350M Hyperparameter Sweep
Plan and execute a lean, rigorous **350M hyperparameter sweep** (using short screening runs, e.g., ~1B tokens per arm across all 32 TPUs, deleting all temporary checkpoints immediately after each arm):
- Ground the grid in $\mu$P width-scaling transfer from 125M (`d=768 → 1024`) and literature defaults.
- Sweep LR (and WD if warranted) independently for each of the 4 optimizers so every contender—especially `Muon-PE5` and `NorMuon-PE5`—is cleanly bracketed at 350M.
- **Zero-Retuning Geometry Test:** Keep BP-SAGION's core geometric parameters (`c`, `p`, and Selective role multipliers) **unchanged from 125M** (only tuning base LR/WD cleanly) to test whether BP-SAGION's spectral geometry transfers zero-shot to larger width and depth.

### 3. 350M × 10B Main Showdown (1 Seed per Optimizer)
Run **1 identical paired seed** for each of the **4 optimizers** on **350M × 10B tokens** across all 32 TPU v4 chips:
- Follow the exact same **Train → Full Zero-Shot Benchmarks → Save JSON → Delete Checkpoints on All 8 Workers** pipeline for each optimizer.
- Include **MMLU (0-shot and/or 5-shot)** alongside the full Stage 3A zero-shot suite (`ARC-Easy`, `ARC-Challenge`, `HellaSwag`, `PIQA`, `WinoGrande`, `SciQ`, `OpenBookQA`, `BoolQ`, `LAMBADA`), since 350M / 10B FineWeb-Edu models begin showing meaningful MMLU separation.

---

## Stage 3D: Final Theory Refresh (`sagion.md`) & Lean 4 Formalization (`formal/`)

Once Stage 3B and Stage 3C are complete, synthesize everything into publication-grade theory and machine-checked proofs:

1. **Update `sagion.md` → Complete Unified BP-SAGION Paper:**
   - Preserve the verified Sagitta Spectral Ball, Spectral Pseudo-Huber dual norm, Augmented Polar Identity, Schatten-8 FANS solver, and log-Newton curvature proofs.
   - Replace the superseded static-only / `rho_bar` adaptive claims with the finalized **Band-Pass Spectral Operator (BP-SAGION)** theory:
     - Formalize the two-sided spectral mechanism: FANS smooth tail-zeroing $X_{\text{tail}} = M(\lambda^2 I + M^\top M)^{-1/2}$ composed with the linear-$\sigma$ symmetric factor $B = \frac{1}{2}(P_{\text{ref}}^\top M + M^\top P_{\text{ref}})$, its certified Schatten-4 spectral envelope, minimax inverse-root tilt $(B + \delta I)^{-p}$, rotational equivariance, non-monotone band-pass transfer bounds, and the formal explanation of the **2.5× non-additive Band-Pass synergy** (why tail-zeroing unlocks inverse curvature tilting without tail-noise blowup).
     - Incorporate the complete, exact empirical tables and scaling analysis from our 125M (1B sweep + 3B × 3-seed + 0-shot benchmarks) and 350M (10B + 0-shot benchmarks) results—including honest reporting of Single-Polar `B_fans` ablation trade-offs and TPU v4 wall-clock savings.
2. **Update & Verify Lean 4 Proofs (`formal/`):**
   - Keep all valid existing Lean 4 proofs intact and add complete formal proofs for all new BP-SAGION definitions, lemmas, and theorems (certified Schatten-4 envelope on $B$, non-monotone band-pass transfer peak/asymptotic bounds, inverse-root contraction/positivity, rotational equivariance, and updated convergence/feasibility bounds).
   - Enforce **ZERO `sorry`, ZERO `admit`, ZERO custom `axiom`**, verify `lake build` exits `0` cleanly, and update `formal/THEOREM_MAP.md` to map every theorem in the finalized `sagion.md` to its exact Lean 4 declaration.

---

## Final Deliverables

Present a concise, brutally honest executive report pointing to saved logs, plots, `sagion.md`, and `formal/` summarizing:
1. **125M × 3B (3-Seed) Master Table:** Mean ± std val loss, PPL, token savings, TPU v4 wall-clock savings, and full 0-shot downstream benchmark table across all 4 optimizers.
2. **350M × 10B (1-Seed) Master Table:** Final val loss, PPL, 0B $\to$ 10B scaling gap, token & wall-clock savings, and full 0-shot downstream benchmark table (including MMLU) across all 4 optimizers.
3. **Scaling Verdict:** Whether BP-SAGION's advantage over `Muon-PE5` and `NorMuon-PE5` holds or widens from 125M/3B to 350M/10B—both in validation loss and real downstream capabilities—and whether **BP-SAGION Uniform** (zero per-layer knobs) is strong enough to serve as a clean drop-in Muon replacement.
4. **Verification Audit:** Confirmation that all temporary checkpoints were cleaned across all 8 workers, `sagion.md` is fully synchronized with empirical reality, and `formal/` passes `lake build` with zero `sorry`s.

Begin now with Stage 3A (checking disk space across all 8 workers, setting up and verifying the zero-shot evaluation harness, and running the quick 125M pre-flight controls for `Muon-PE5` 3B LR and `NorMuon-PE5`).
