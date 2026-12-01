# SAGION Theory & Algorithm Changelog

This changelog tracks every revision made to `sagion.md` during Phase 1 (comparing against the untouched baseline `sagion.md.original`).

---

## v0.0 — Original Baseline (`sagion.md.original`)
- Initial specification of the Sagitta Spectral Ball $\mathcal{B}_\kappa$, Spectral Pseudo-Huber dual norm $\|\cdot\|_\kappa^*$, Augmented Polar Identity, Factored Augmented Newton–Schulz (`FANS-v0` Algorithm 1 with Frobenius normalization $\alpha = \sqrt{\lambda^2 + \|G\|_F^2}$, uniform quintic NS coefficients, unspecified mixed precision, and scalar denominator $\operatorname{tr}(C_K - C_K^3)$), Log-Newton dual tracker, non-convex convergence theorems (Theorems 6–8), SNR amplification bound (Theorem 9), and $\mu$P width-scaling rules (Proposition 3).

---

## v1.0 (Stage 1B Iteration 1) — `FANS-v1` Numerics, Precision & Schatten-8 Normalization
- **Red-Team Trigger (Pillar 1 & Pillar 4):**
  - `FANS-v0` suffered catastrophic static LMO relative errors of `80.9%` ($K=3$), `65.8%` ($K=4$), `42.8%` ($K=5$) and online $\lambda$-tracking errors of `137%–322%` due to $\mathcal{O}(\sqrt{\mathrm{srank}})$ Frobenius compression ($\mu_0 \sim 1/\sqrt{r}$), `bf16` dual state collapse, uncalibrated minimax overshoot in $\operatorname{tr}(C_K)$, and potential negative sign flips in $\operatorname{tr}(C_K - C_K^3)$.
  - A naive 1-step power-iteration lower bound (`power1`) produced `NaN` divergences on spiked matrices whenever $\|G\|_{\mathrm{op}}$ was underestimated ($\tilde{\sigma}_1/\alpha > 1$).
  - Naive `Precision.HIGHEST` `fp32` matmuls in FANS incurred a `2.22x–4.76x` TPU v4 latency penalty over 5-step Muon.
- **Changes Applied to `sagion.md` (`Algorithm 1`, `Theorem 4`, `Theorems 10–11`):**
  1. Added scale-invariant Frobenius pre-normalization $G_n = G / \|G\|_F$ and derived **Theorem 10 (Schatten-8 Certified Spectral Envelope)** using Step 0's already-computed Gram squares $S_0 = G_n^\top G_n, S_2 = S_0^2$: $\|G_n\|_{\mathrm{op}}^2 \le U_8 = \min(1, \|S_2\|_F^{1/2})$ with tight inflation bound $\sqrt{U_8}/\|G_n\|_{\mathrm{op}} \le \min(r^{1/8}, \operatorname{srank}(G)^{1/8})$ and zero extra matmuls.
  2. Added 2-tier $\mu_0$-adaptive minimax odd-quintic polynomials, polar-calibrated residual offset $\operatorname{tr}(C_K) / \sqrt{\overline{u^2}}$, `fp32` $r \times r$ dual state + trace reductions with native `bf16->fp32` MXU matmuls, and proved **Theorem 11 ($\operatorname{tr}(C_K X_K^\top X_K) \ge 0$ unconditional non-negativity & derivative equivalence)**.
  3. Updated Theorem 4 Part 3 with exact `K_S=3` / `K_S=4` compute accounting and verified TPU v4 performance.
- **Verified Before/After Impact (`pillar1_summary.json` -> `stage1b_iter1_fast_summary.json` & `stage1b_iter3_summary.json`):**
  - Static median LMO error: `65.8%` ($K=4$) / `42.8%` ($K=5$) $\to$ **`0.55%` ($K=4$) / `0.58%` ($K=5$)** (`0` NaNs across all 230 cases).
  - Online 2,000-step $\lambda$ error: `137%–322%` $\to$ **`0.04%–0.59%`** (`stage1b_iter1_summary.json`, `0.97%–1.42%` online LMO error).
  - TPU v4 end-to-end training step (`SwiGLU d=2048`): `FANS-v1 (K=3)` measured **`8.20–8.21 ms/step`**, **16.5% faster** than 5-step Muon (`9.82–9.83 ms/step`), and `FANS-v1 (K=4)` measured `10.37 ms/step` (`1.055x`).

---

## v2.0 (Stage 1B Iteration 2) — Initial Dynamic Budget & F-Blend Diagnosis
- **Red-Team Trigger (Pillars 2 & 3):**
  - Fixed-budget `fans_v1 (c=0.35)` outperformed Muon on noisy Task 1 (`2.44–2.85` vs `5.62–6.46` in Pillar 2/3; `2.74–3.12` on noisy quadratics) and wide SwiGLU (`d=1024, 2048`), but lagged tuned `muon_ns5`/`fmuon` on `deep_linear (d=512)` and clean `Transformer`.
- **Iteration 2 Experiment & Failure Mode Discovered (`stage1b_iter2_summary.json`):**
  - Tested dynamic $c_t \in [0.12, 0.85]$ via `clip(cos(G_t, M_{t-1}), 0, 1)` with `rho_lo=0.12, rho_hi=0.78` and Minkowski blending `omega=0.20`.
  - While `sagion_f_adapt` crushed Task 1 (`2.03–2.38`), gradient diagnostics revealed why `sagion_adapt` lagged on Task 2 (`0.06315` vs `0.06063` at `d=256`; `0.08865` vs `0.08789` at `d=2048`): in wide rank-$B$ mini-batches ($B=64 \ll d=2048$), raw gradient-momentum cosine is $\rho \approx 0.014 < \rho_{\mathrm{lo}}=0.12$, pinning $c_t \equiv 0.12$, while Edge-of-Stability curvature bounce causes negative $\rho_t$.

---

## v3.0 (Stage 1B Iteration 3) — Calibrated `Ada-SAGION` & Honest Pareto Regime Bounds
- **Algorithmic & Theoretical Refinement (`Algorithm 2`, `Theorem 12`, `Section 7`):**
  1. Replaced clipped quadratic correlation map with **signed EMA coherence + calibrated rational ramp**:
     $$\rho_t = \operatorname{clip}_{[-1,1]}\!\left(\frac{\langle G_t, M_{t-1}\rangle_F}{\|G_t\|_F \|M_{t-1}\|_F}\right), \quad \bar{\rho}_t = 0.95\bar{\rho}_{t-1} + 0.05\rho_t, \quad c_t = c_{\min} + (c_{\max} - c_{\min})\frac{(\bar{\rho}_t)_+}{(\bar{\rho}_t)_+ + \rho_{1/2}},$$
     with $\rho_{1/2} = 0.025$ calibrated to wide-matrix mini-batches and **pure $\omega = 0$ SAGION geometry** (preserving Theorem 9 Part 3 $O(1)$ vs $O(r)$ separation without Minkowski noise floors).
  2. Added **Theorem 12 (Stochastic Coherence Identity & Lipschitz Adaptive Feasibility)** proving $\mathbb{E}[\langle G_t, M_{t-1}\rangle_F] = \|\bar{g}\|_F^2$, exact SNR persistence law $\frac{\mathrm{SNR} + \alpha/(2-\alpha)}{\mathrm{SNR} + 1}$, Lipschitz constant $(c_{\max}-c_{\min})/\rho_{1/2}$, and Theorem 1–8 preservation.
  3. Updated **Section 7** with verified empirical Pareto boundaries (low/heavy-tail/annealing/shifting SNR, MLPs `256..2048`, TPU wall-matched $K=3$, vs Transformer EoS `c_min >= 0.25` and axis-aligned diagonal scaling).
- **Verified Before/After Impact (`stage1b_iter2_summary.json` -> `stage1b_iter3_summary.json`):**
  - **Task 1 (`annealing`, `heavy_tailed`, `shifting`, `stationary`):** `fans_v1(c=0.05)` achieved **`2.572, 2.718, 2.508, 2.727`** and `ada_sagion_wide` achieved **`2.653, 3.065, 2.701, 3.060`** vs `muon_ns5` **`4.237, 4.009, 3.254, 4.025`** (`1.3x–1.7x` lower loss).
  - **Task 2 (`Deep Linear 512`, `SwiGLU 256, 512, 1024, 2048`):** `ada_sagion_wide` / `ada_sagion_bal` ranked **#1 among ALL matrix optimizers on ALL 5 architectures/widths**:
    - `deep_linear 512`: `0.01540` (Iter 2) $\to$ **`0.01205`** (Iter 3, beating `muon_ns5` `0.01230` & `muon_pe5` `0.01262`, non-overlapping 95% CIs).
    - `swiglu 256`: `0.06315` $\to$ **`0.06021`** (beating `muon_ns5` `0.06063`, `muon_pe5` `0.06096`).
    - `swiglu 512`: `0.07294` $\to$ **`0.07062`** (`ada_sagion_bal`, beating `adamw` `0.07100` & `muon_ns5` `0.07107`).
    - `swiglu 1024`: `0.08136` $\to$ **`0.07958`** (beating `muon_pe5` `0.08043`, `muon_ns5` `0.08084`).
    - `swiglu 2048` (same-step 350): `0.08865` $\to$ **`0.08744`** (beating `muon_ns5` `0.08833` with non-overlapping CIs); and **wall-clock-matched `fans_v1 (K=3, c=0.80, 400 steps <= 95.5% Muon TPU time)`** hit **`0.08575`**.
  - **Task 3 (`Transformer Zipfian d=256 n=0.4/2.0`, `d=512 n=0.4`):** `fans_v1(c=0.85, K=4)` hit `0.03698 / 0.06503 / 0.03940` and faster `fans_v1(c=0.80, K=3)` hit `0.03953` (`d=512`, beating `muon_pe5` `0.04074` at 16.5% lower step time), while `ada_sagion_bal (c_min=0.25)` hit `0.03971` at `d=512` (beating `muon_pe5`).
