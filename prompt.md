# Mission: Post-Sweep Theory & Algorithm Exploration — Finding What Decisively Beats Muon on TPU v4-64

You are picking up an ongoing optimizer research project in a fresh session on our **Google Cloud TPU v4-64 pod (32 TPU v4 chips across 8 workers)**.

**First Action:** Inspect the workspace to locate and read:
- The Phase 1 theory and analysis outputs (e.g., `sagion.md`, `analysis/REPORT.md`).
- The Phase 2 JAX + Pallas TPU v4-64 training harness (`125M` modern Llama-style Transformer on FineWeb-Edu, `seq_len=2048`, `262,144` tok/step across all 32 TPUs) and the completed 13-arm 1B-token sweep results (e.g., `phase2/results/sweep_summary.json` and plots).

**Autonomy & Research Freedom:** You have full freedom over experiment design, code organization, and mathematical derivations. You are explicitly encouraged to **search the internet** for the latest 2025–2026 matrix-optimizer literature (e.g., curvature anatomy of Muon, spectral tilting, NorMuon / neuron-wise adaptive orthogonalization, variance-preconditioned LMOs, Schatten-1 / nuclear weight decay, layer-selective geometries) to inform, sharpen, and cross-verify your hypotheses.

---

## Where We Stand Right Now (Ground Truth from the 13-Arm 1B Sweep)

Do **not** re-run the completed 1B sweep—reuse its verified baseline and harness directly:
- **Verified Strong Baseline:** `Muon-PE5 (lr=0.025, wd=0.05)` achieved **2.87041 val loss (17.644 PPL)** at 1.007B tokens in **~365s (~6.1 min)** on all 32 TPUs (`95.2 ms/step`), with its LR peak cleanly bracketed (`0.015 -> 2.8812`, `0.025 -> 2.8704`, `0.035 -> 2.8719`).
- **What SAGION Proved So Far:**
  - Engineering is rock-solid: `FANS` ran with `0` NaNs, `0.989–0.999` polar accuracy, and `<0.5%` wall-clock overhead (`95.6 ms/step` vs `95.2 ms/step`).
  - However, static SAGION hit a clear scientific ceiling: `c=0.85` technically finished #1 (**2.87015** vs **2.87041**, `-0.00026` nats), which is parity/noise-level rather than a decisive win.
  - Pushing `c` lower monotonically hurt performance even with exact RMS learning-rate matching (`c=0.50 -> 2.8751`; late annealing `c=0.95 -> 0.40 -> 2.8743`, dropping behind right after `c` fell below ~0.65).
  - The signed gradient-momentum coherence adaptive rule (`rho_bar`) failed on real Transformer training because Edge-of-Stability curvature bounce kept `rho_bar < 0` from ~30M tokens onward.

### Why Static SAGION Hit a Ceiling
Any **static unitarily invariant LMO** is constrained by von Neumann's trace inequality to preserve singular-value order ($s_1 \ge s_2 \ge \dots \ge s_r$), making Muon ($s_i \equiv 1$) the flattest possible boundary—every other static unitarily invariant norm can *only* shrink small singular values relative to large ones. On real Zipfian LLMs, however:
1. Small singular values carry productive **long-tail / rare-feature associative memory** that shouldn't be aggressively compressed.
2. The **top singular directions** sit in much sharper Hessian curvature (driving Edge-of-Stability bounce), meaning Muon actually *over-steps the top of its spectrum* relative to the mid/tail spectrum.

---

## Your Mission: Explore, Iterate, and Identify the Truly Superior Optimizer

Using our fast **~6-minute-per-arm 1B-token FineWeb-Edu harness across all 32 TPU v4 chips**, systematically test distinct, mathematically principled ways to **break past Muon's static LMO ceiling**, iterate on what works, and reach an honest, rigorous conclusion on **what is genuinely superior and what we should adopt**.

**Target Bar:** We are looking for a **decisive, compute-adjusted win over `Muon-PE5 (2.87041)`**—ideally **`>= 0.005` to `0.015+` nats** at 1B tokens with minimal TPU v4 wall-clock overhead (so it wins on *both* tokens and wall-clock time).

### Step 1: Fast Curvature & Spectral Diagnostic on Our Exact 125M Checkpoint
Before launching new arms, run a quick diagnostic on an existing 125M checkpoint/trajectory (using held-out batches / Hessian-vector products or layerwise gradient-variance decompositions) to measure:
- Actual curvature/sharpness across singular-value bands (top vs. mid vs. tail) on our exact Llama model.
- Differences across layer families (`Q, K` vs. `V, O` vs. `MLP gate/up/down`) and variance vs. magnitude structure.
Use these measurements to sharpen the candidate designs below rather than guessing blindly.

### Step 2: Systematic Exploration of Distinct Directions (1B Tokens Each, All 32 TPUs)
Maintain strict experimental parity with `sweep_m3_pe5_lr025_wd05` (same seed, identical init, identical 1B token stream, identical auxiliary AdamW, identical held-out val set, RMS-matched or fairly tuned LR, and tracked step latency):

1. **Direction 1 — Top-Damped / Inverse-Tilted Spectral Polar (Curvature Tilt):**
   Instead of shrinking small singular values, shift step energy *away from the high-curvature top singular modes* toward mid/tail modes using a clean, matrix-free, rotationally equivariant filter (e.g., matrix-product Chebyshev/polynomial tilt or multi-scale augmented-polar combinations via our FANS machinery—testing both full-run and cooldown-focused activation).
2. **Direction 2 — Data-Dependent / Variance-Preconditioned Polar (Breaking Unitary Invariance):**
   Track cheap second-moment or gradient-disagreement statistics (e.g., neuron/row-wise second-moment normalization like NorMuon, or EMA-vs-instantaneous variance preconditioning) so genuinely noisy/high-curvature directions are scaled down without blindly shrinking rare low-magnitude features.
3. **Direction 3 — Band-Pass Augmented Polar (Top-Damped + Extreme-Tail SAGION):**
   Combine top-end curvature damping with SAGION's smooth extreme-tail regularization (high `c` trimming only extreme tail noise while damping top-end EoS bounce) to test whether a non-monotone band-pass spectral filter built on augmented polar blocks outperforms pure one-sided filters.
4. **Direction 4 — Layer-Selective Geometry & Spectral Regularization:**
   Test whether separating layer roles (`Q, K` vs. `V, O, MLP`) and/or pairing the update with curvature-aware/spectral regularization (e.g., energy-matched Schatten-1 / nuclear weight decay or tailored per-group geometry) delivers meaningful gains.
5. **Any Stronger Idea You Discover:** If your literature search or Step 1 diagnostics point to an even cleaner, stronger matrix-free formulation, test it as well.

### Step 3: Focused Iteration & Synthesis
- Inspect trajectories, validation loss, `upd_rms`, `w_rms`, and TPU step time after the first round of exploration.
- Take the strongest individual mechanisms and run a focused follow-up round to:
  - Test whether the top winners **combine additively** (e.g., spectral curvature tilt + variance normalization + regularization).
  - Verify the winning candidate isn't just winning due to an uncompensated LR shift (check LR/WD centering cleanly against `Muon-PE5`, and if a new regularization helps, check whether giving `Muon-PE5` the same regularization closes the gap—no unfair baselines!).
  - Confirm wall-clock overhead stays small on all 32 TPU v4 chips.

### Step 4: Stop & Deliver a Definitive Decision Report
**Do NOT launch the 3B-token main run or rewrite `sagion.md` / Lean proofs yet.** Pause once your exploration and synthesis are complete and present a brutally honest report covering:
1. **Master Leaderboard (1B Tokens):** Every candidate vs. `Muon-PE5 (2.87041)` and `SAGION c=0.85 (2.87015)`—reporting final val loss, PPL, delta vs. Muon-PE5, 63M$\to$1007M trajectories, TPU v4 ms/step, MFU, and wall-clock time.
2. **Causal Breakdown:** What actually moved the needle (and by how many nats), what failed or only looked good until fairly controlled, and how well Step 1's curvature diagnostics predicted the results.
3. **Final Recommendation — What Is Superior & What to Use:**
   - Clearly declare the **winning optimizer formulation** (with its clean mathematical structure, whether it is an evolved non-monotone/preconditioned successor to SAGION or another superior design).
   - State honestly whether the margin is large enough to justify (a) formalizing the new theory + updating the paper/Lean proofs, and (b) running the **3B-token head-to-head showdown** against `Muon-PE5`.
   - Give the exact recommended configuration for the 3B showdown awaiting our approval.

Begin now by auditing the workspace, loading the 1B sweep results and checkpoints, running the Step 1 curvature/spectral diagnostic, and designing your exploration suite.
