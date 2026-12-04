import Formal.AugmentedPolar
import Formal.SNRSeparation
import Formal.Convergence
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

/-!
# Two-Sided Band-Pass SAGION Theory and Layer-Selective Conditioning (Theorems 13–16)

This module formalizes the unified Stage 2 / Stage 3 mathematical theory of Band-Pass SAGION
(`BP-SAGION`) implemented in `llm/optimizers.py`:

* **Theorem 13 (`bpFilter` Two-Sided Band-Pass Filter)**:
  Exact closed-form singular response `g(σ) = (σ / √(σ² + λ²)) · (σ + δ)^(-p)` has `g(0) = 0`,
  strict two-sided upper envelope `g(σ) ≤ min(σ / (λ δ^p), (σ + δ)^(-p))`, exact derivative
  factorization via `bpScorePoly`, unique strict global interior maximum `σ* > 0`, strict ascent
  on `[0, σ*]` (suppressing tail noise), and strict descent on `[σ*, ∞)` (damping dominant outliers).
* **Theorem 14 (Matrix-Free Symmetrized Gram, Single-Polar Augmented Identity, Equivariance, Feasibility)**:
  Exact SVD identities `½(PᵀM + MᵀP) = VΣVᵀ` and
  `½(X_λᵀM + MᵀX_λ) + λC_λ = V diag(√(σᵢ² + λ²)) Vᵀ`, left-right orthogonal equivariance
  of symmetrized Grams and right-acting spectral operators, RMS step-norm matching, and preservation
  of the Sagitta unit ball under contractive diagonal tilts.
* **Theorem 15 (Three-Band Spiked SNR Separation vs. Flat Muon and Monotone FANS)**:
  Around the interior peak `σ*` (and for any noise `ε < σ* < Σ_hi`), BP-SAGION strictly
  attenuates **both** ends simultaneously (`g(ε) < g(σ*)` and `g(Σ_hi) < g(σ*)`) with inverse-power
  gain over dominant modes (`g(mid)/g(Σ_hi) > 1`), whereas Muon (`= 1`) damps neither end and
  monotone FANS (`φ_λ(mid)/φ_λ(Σ_hi) < 1`) cannot emphasize mid-band directions over outliers.
* **Theorem 16 (Layer-Selective Geometry, Norm-Preserving MLP NorMuon Rescaling & Smoothness)**:
  Exact Frobenius-norm invariance under positive row-wise NorMuon rescaling (`rmsMatch` and
  `norMuonRowRescale`) and strictly tightened layer-group Sagitta smoothness bounds
  `c_QK = 0.88, c_VO = 0.92, c_MLP = 0.96`.
-/

noncomputable section

open scoped BigOperators
open Matrix

namespace Sagion

/-! ### Core Band-Pass Singular Response & Derivative Polynomial -/

/-- Exact scalar band-pass singular response `g(σ) = (σ / √(σ² + λ²)) · (σ + δ)^(-p)`. -/
def bpFilter (lam delta p σ : ℝ) : ℝ :=
  (σ / Real.sqrt (σ ^ 2 + lam ^ 2)) * (σ + delta) ^ (-p)

/-- Exact cubic numerator polynomial governing monotonicity of `bpFilter`:
`Q(σ) = λ² (σ + δ) - p σ (σ² + λ²) = -p σ³ + λ² (1 - p) σ + λ² δ`. -/
def bpScorePoly (lam delta p σ : ℝ) : ℝ :=
  lam ^ 2 * (σ + delta) - p * σ * (σ ^ 2 + lam ^ 2)

/-- Exact derivative formula for `bpFilter lam delta p` at `σ > 0`. -/
def bpDerivFormula (lam delta p σ : ℝ) : ℝ :=
  bpFilter lam delta p σ * bpScorePoly lam delta p σ /
    (σ * (σ ^ 2 + lam ^ 2) * (σ + delta))

/-! ### Theorem 13: Two-Sided Band-Pass Filter Properties, Derivative & Unique Interior Peak -/

theorem bpFilter_zero (lam delta p : ℝ) : bpFilter lam delta p 0 = 0 := by
  simp [bpFilter]

theorem bpFilter_pos {lam delta p σ : ℝ} (hlam : 0 < lam) (hdel : 0 < delta) (hσ : 0 < σ) :
    0 < bpFilter lam delta p σ := by
  unfold bpFilter
  have hs_pos : 0 < Real.sqrt (σ ^ 2 + lam ^ 2) :=
    Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (sq_nonneg σ) (sq_pos_of_pos hlam))
  have hd_pos : 0 < (σ + delta) ^ (-p) := Real.rpow_pos_of_pos (add_pos hσ hdel) (-p)
  exact mul_pos (div_pos hσ hs_pos) hd_pos

theorem bpFilter_nonneg {lam delta p σ : ℝ} (hlam : 0 < lam) (hdel : 0 < delta) (hσ : 0 ≤ σ) :
    0 ≤ bpFilter lam delta p σ := by
  rcases eq_or_lt_of_le hσ with rfl | hpos
  · simp [bpFilter_zero]
  · exact (bpFilter_pos hlam hdel hpos).le

/-- **Theorem 13 Part 1 (Two-Sided Envelope Bounds):**
`bpFilter` vanishes linearly in `σ / (λ δ^p)` near `0` and decays as `(σ + δ)^(-p)` at high `σ`. -/
theorem bpFilter_two_sided_envelope {lam delta p σ : ℝ}
    (hlam : 0 < lam) (hdel : 0 < delta) (hp : 0 ≤ p) (hσ : 0 ≤ σ) :
    bpFilter lam delta p σ ≤ σ / (lam * delta ^ p) ∧
    bpFilter lam delta p σ ≤ (σ + delta) ^ (-p) := by
  have hs_sq_ge_lam : lam ≤ Real.sqrt (σ ^ 2 + lam ^ 2) := by
    calc
      lam = Real.sqrt (lam ^ 2) := (Real.sqrt_sq hlam.le).symm
      _ ≤ Real.sqrt (σ ^ 2 + lam ^ 2) := Real.sqrt_le_sqrt (le_add_of_nonneg_left (sq_nonneg σ))
  have hs_sq_ge_sig : σ ≤ Real.sqrt (σ ^ 2 + lam ^ 2) := by
    calc
      σ = Real.sqrt (σ ^ 2) := (Real.sqrt_sq hσ).symm
      _ ≤ Real.sqrt (σ ^ 2 + lam ^ 2) := Real.sqrt_le_sqrt (le_add_of_nonneg_right (sq_nonneg lam))
  have hr_pos : 0 < Real.sqrt (σ ^ 2 + lam ^ 2) := lt_of_lt_of_le hlam hs_sq_ge_lam
  have hsd_pos : 0 < σ + delta := add_pos_of_nonneg_of_pos hσ hdel
  have hrpow_pos : 0 < (σ + delta) ^ (-p) := Real.rpow_pos_of_pos hsd_pos (-p)
  have h_rpow_le : (σ + delta) ^ (-p) ≤ delta ^ (-p) := by
    rw [Real.rpow_neg hsd_pos.le, Real.rpow_neg hdel.le]
    exact inv_anti₀ (Real.rpow_pos_of_pos hdel p)
      (Real.rpow_le_rpow hdel.le (le_add_of_nonneg_left hσ) hp)
  have h_part1 : bpFilter lam delta p σ ≤ σ / (lam * delta ^ p) := by
    unfold bpFilter
    have h1 : σ / Real.sqrt (σ ^ 2 + lam ^ 2) ≤ σ / lam := by
      rcases eq_or_lt_of_le hσ with rfl | hpos
      · simp
      · exact div_le_div_of_nonneg_left hσ hlam hs_sq_ge_lam
    have h2 : (σ / Real.sqrt (σ ^ 2 + lam ^ 2)) * (σ + delta) ^ (-p) ≤
        (σ / lam) * delta ^ (-p) :=
      mul_le_mul h1 h_rpow_le hrpow_pos.le (div_nonneg hσ hlam.le)
    calc
      bpFilter lam delta p σ ≤ (σ / lam) * delta ^ (-p) := h2
      _ = σ / (lam * delta ^ p) := by
        rw [Real.rpow_neg hdel.le]
        ring
  have h_part2 : bpFilter lam delta p σ ≤ (σ + delta) ^ (-p) := by
    unfold bpFilter
    have h1 : σ / Real.sqrt (σ ^ 2 + lam ^ 2) ≤ 1 := (div_le_one hr_pos).2 hs_sq_ge_sig
    exact mul_le_of_le_one_left hrpow_pos.le h1
  exact ⟨h_part1, h_part2⟩

/-- **Theorem 13 Part 2 (Exact Derivative Identity for `bpFilter`):**
For every `σ > 0`, `bpFilter'(σ) = bpFilter(σ) * bpScorePoly(σ) / (σ (σ² + λ²) (σ + δ))`. -/
theorem hasDerivAt_bpFilter {lam delta p σ : ℝ}
    (hlam : 0 < lam) (hdel : 0 < delta) (hσ : 0 < σ) :
    HasDerivAt (bpFilter lam delta p) (bpDerivFormula lam delta p σ) σ := by
  have hs2_pos : 0 < σ ^ 2 + lam ^ 2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg σ) (sq_pos_of_pos hlam)
  have hsqrt_pos : 0 < Real.sqrt (σ ^ 2 + lam ^ 2) := Real.sqrt_pos.mpr hs2_pos
  have hsd_pos : 0 < σ + delta := add_pos hσ hdel
  -- Derivative of σ / √(σ² + λ²)
  have h_sq_add : HasDerivAt (fun x : ℝ => x ^ 2 + lam ^ 2) (2 * σ) σ := by
    have hpow : HasDerivAt (fun x : ℝ => x ^ 2) (2 * σ ^ 1) σ := hasDerivAt_pow 2 σ
    convert hpow.add_const (lam ^ 2) using 1
    ring
  have h_sqrt : HasDerivAt (fun x : ℝ => Real.sqrt (x ^ 2 + lam ^ 2))
      ((2 * σ) / (2 * Real.sqrt (σ ^ 2 + lam ^ 2))) σ :=
    h_sq_add.sqrt hs2_pos.ne'
  have h_rat : HasDerivAt (fun x : ℝ => x / Real.sqrt (x ^ 2 + lam ^ 2))
      ((1 * Real.sqrt (σ ^ 2 + lam ^ 2) - σ * ((2 * σ) / (2 * Real.sqrt (σ ^ 2 + lam ^ 2)))) /
        (Real.sqrt (σ ^ 2 + lam ^ 2)) ^ 2) σ :=
    (hasDerivAt_id σ).div h_sqrt hsqrt_pos.ne'
  have h_rat_simp : HasDerivAt (fun x : ℝ => x / Real.sqrt (x ^ 2 + lam ^ 2))
      (lam ^ 2 / ((σ ^ 2 + lam ^ 2) * Real.sqrt (σ ^ 2 + lam ^ 2))) σ := by
    convert h_rat using 1
    have hsq : Real.sqrt (σ ^ 2 + lam ^ 2) ^ 2 = σ ^ 2 + lam ^ 2 := Real.sq_sqrt hs2_pos.le
    field_simp [hsqrt_pos.ne', hs2_pos.ne']
    nlinarith [hsq]
  -- Derivative of (σ + δ)^(-p)
  have h_add_d : HasDerivAt (fun x : ℝ => x + delta) 1 σ := (hasDerivAt_id σ).add_const delta
  have h_rpow : HasDerivAt (fun x : ℝ => (x + delta) ^ (-p)) _ σ :=
    h_add_d.rpow_const (Or.inl hsd_pos.ne')
  -- Product rule via congr_deriv
  refine (h_rat_simp.mul h_rpow).congr_deriv ?_
  have hrpow_split : (σ + delta) ^ (-p - 1) = (σ + delta) ^ (-p) / (σ + delta) := by
    rw [sub_eq_add_neg, Real.rpow_add hsd_pos, Real.rpow_neg_one, div_eq_mul_inv]
  unfold bpDerivFormula bpFilter bpScorePoly
  rw [hrpow_split]
  have hsq : Real.sqrt (σ ^ 2 + lam ^ 2) ^ 2 = σ ^ 2 + lam ^ 2 := Real.sq_sqrt hs2_pos.le
  field_simp [hσ.ne', hs2_pos.ne', hsqrt_pos.ne', hsd_pos.ne']
  ring

theorem bpScorePoly_alt (lam delta p σ : ℝ) :
    bpScorePoly lam delta p σ = -p * σ ^ 3 + lam ^ 2 * (1 - p) * σ + lam ^ 2 * delta := by
  unfold bpScorePoly
  ring

theorem hasDerivAt_bpScorePoly (lam delta p σ : ℝ) :
    HasDerivAt (bpScorePoly lam delta p) (lam ^ 2 * (1 - p) - 3 * p * σ ^ 2) σ := by
  have h1 : HasDerivAt (fun x : ℝ => lam ^ 2 * (x + delta)) (lam ^ 2 * 1) σ :=
    ((hasDerivAt_id σ).add_const delta).const_mul (lam ^ 2)
  have hpx : HasDerivAt (fun x : ℝ => p * x) (p * 1) σ := (hasDerivAt_id σ).const_mul p
  have hq : HasDerivAt (fun x : ℝ => x ^ 2 + lam ^ 2) (2 * σ) σ := by
    have hpow : HasDerivAt (fun x : ℝ => x ^ 2) (2 * σ ^ 1) σ := hasDerivAt_pow 2 σ
    exact (hpow.add_const (lam ^ 2)).congr_deriv (by ring)
  show HasDerivAt (fun x => lam ^ 2 * (x + delta) - (p * x) * (x ^ 2 + lam ^ 2)) _ σ
  refine (h1.sub (hpx.mul hq)).congr_deriv ?_
  ring

/-- Helper: `bpScorePoly` is strictly positive on `[0, λ √((1 - p) / p)]` whenever `0 < p < 1`. -/
theorem bpScorePoly_pos_on_low {lam delta p σ : ℝ}
    (hlam : 0 < lam) (hdel : 0 < delta) (hp0 : 0 < p) (hp1 : p < 1)
    (hσ0 : 0 ≤ σ) (hσ_hi : σ ≤ lam * Real.sqrt ((1 - p) / p)) :
    0 < bpScorePoly lam delta p σ := by
  rw [bpScorePoly_alt]
  have h1p_nonneg : 0 ≤ (1 - p) / p := div_nonneg (sub_pos.mpr hp1).le hp0.le
  have hsq : σ ^ 2 ≤ lam ^ 2 * ((1 - p) / p) := by
    calc
      σ ^ 2 ≤ (lam * Real.sqrt ((1 - p) / p)) ^ 2 := by nlinarith
      _ = lam ^ 2 * (Real.sqrt ((1 - p) / p)) ^ 2 := by ring
      _ = lam ^ 2 * ((1 - p) / p) := by rw [Real.sq_sqrt h1p_nonneg]
  have hlin : 0 ≤ lam ^ 2 * (1 - p) * σ - p * σ ^ 3 := by
    have hps : p * σ ^ 2 ≤ lam ^ 2 * (1 - p) := by
      have hp_mul := mul_le_mul_of_nonneg_left hsq hp0.le
      calc
        p * σ ^ 2 ≤ p * (lam ^ 2 * ((1 - p) / p)) := hp_mul
        _ = lam ^ 2 * (1 - p) := by field_simp [hp0.ne']
    nlinarith [mul_nonneg hσ0 (sub_nonneg.mpr hps)]
  have hdel_term : 0 < lam ^ 2 * delta := mul_pos (sq_pos_of_pos hlam) hdel
  linarith

/-- Helper: Above `s_hi := max (lam * √(2*(1-p)/p)) (lam * δ / (p * ...) + ... )`,
specifically for any `σ` satisfying `p * σ ^ 3 > lam ^ 2 * (1 - p) * σ + lam ^ 2 * δ`,
`bpScorePoly` is strictly negative. We give an explicit closed-form sufficient threshold `bpHighThresh`. -/
def bpHighThresh (lam delta p : ℝ) : ℝ :=
  lam * Real.sqrt (2 * (1 - p) / p) + (2 * lam ^ 2 * delta / p) ^ (1 / 3 : ℝ) + 1

theorem bpHighThresh_gt_low {lam delta p : ℝ}
    (hlam : 0 < lam) (hdel : 0 < delta) (hp0 : 0 < p) (hp1 : p < 1) :
    lam * Real.sqrt ((1 - p) / p) < bpHighThresh lam delta p := by
  unfold bpHighThresh
  have h1p : 0 ≤ (1 - p) / p := div_nonneg (sub_pos.mpr hp1).le hp0.le
  have hsq1 : Real.sqrt ((1 - p) / p) ≤ Real.sqrt (2 * (1 - p) / p) :=
    Real.sqrt_le_sqrt (by rw [mul_div_assoc]; exact le_mul_of_one_le_left h1p (by norm_num))
  have hpos2 : 0 ≤ (2 * lam ^ 2 * delta / p) ^ (1 / 3 : ℝ) :=
    Real.rpow_nonneg (div_nonneg (mul_nonneg (by positivity) hdel.le) hp0.le) _
  nlinarith

theorem bpScorePoly_neg_at_high {lam delta p σ : ℝ}
    (hlam : 0 < lam) (hdel : 0 < delta) (hp0 : 0 < p) (hp1 : p < 1)
    (hσ : bpHighThresh lam delta p ≤ σ) :
    bpScorePoly lam delta p σ < 0 := by
  rw [bpScorePoly_alt]
  have hA_nonneg : 0 ≤ lam * Real.sqrt (2 * (1 - p) / p) := by positivity
  have hbase_pos : 0 < 2 * lam ^ 2 * delta / p := by positivity
  have hB_nonneg : 0 ≤ (2 * lam ^ 2 * delta / p) ^ (1 / 3 : ℝ) := (Real.rpow_pos_of_pos hbase_pos _).le
  have hσ_pos : 0 < σ := by
    unfold bpHighThresh at hσ
    linarith
  have h1 : lam * Real.sqrt (2 * (1 - p) / p) ≤ σ := by unfold bpHighThresh at hσ; linarith
  have h2 : (2 * lam ^ 2 * delta / p) ^ (1 / 3 : ℝ) ≤ σ := by unfold bpHighThresh at hσ; linarith
  have h1_sq : (lam * Real.sqrt (2 * (1 - p) / p)) ^ 2 ≤ σ ^ 2 := by nlinarith
  have hsq_val : (lam * Real.sqrt (2 * (1 - p) / p)) ^ 2 = lam ^ 2 * (2 * (1 - p) / p) := by
    rw [mul_pow, Real.sq_sqrt (div_nonneg (mul_nonneg (by norm_num) (sub_pos.mpr hp1).le) hp0.le)]
  have hterm1 : lam ^ 2 * (1 - p) * σ ≤ (1 / 2 : ℝ) * p * σ ^ 3 := by
    have hps2 : 2 * lam ^ 2 * (1 - p) ≤ p * σ ^ 2 := by
      rw [hsq_val] at h1_sq
      have hm := mul_le_mul_of_nonneg_left h1_sq hp0.le
      calc
        2 * lam ^ 2 * (1 - p) = p * (lam ^ 2 * (2 * (1 - p) / p)) := by field_simp [hp0.ne']
        _ ≤ p * σ ^ 2 := hm
    nlinarith [hσ_pos]
  have h2_cube : ((2 * lam ^ 2 * delta / p) ^ (1 / 3 : ℝ)) ^ 3 ≤ σ ^ 3 :=
    pow_le_pow_left₀ hB_nonneg h2 3
  have hcube_val : ((2 * lam ^ 2 * delta / p) ^ (1 / 3 : ℝ)) ^ 3 = 2 * lam ^ 2 * delta / p := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hbase_pos.le]
    norm_num
  have hterm2 : lam ^ 2 * delta ≤ (1 / 2 : ℝ) * p * σ ^ 3 := by
    rw [hcube_val] at h2_cube
    have hm := mul_le_mul_of_nonneg_left h2_cube hp0.le
    have h_eq : 2 * lam ^ 2 * delta = p * (2 * lam ^ 2 * delta / p) := by field_simp [hp0.ne']
    linarith
  -- Strictly < because σ > bpHighThresh ≥ B + 1 > max(A, B), specifically 1 > 0 boosts σ
  have hσ_strict : (2 * lam ^ 2 * delta / p) ^ (1 / 3 : ℝ) < σ := by
    unfold bpHighThresh at hσ; linarith
  have hterm2_strict : lam ^ 2 * delta < (1 / 2 : ℝ) * p * σ ^ 3 := by
    have hpow_lt : ((2 * lam ^ 2 * delta / p) ^ (1 / 3 : ℝ)) ^ 3 < σ ^ 3 := by
      gcongr
    rw [hcube_val] at hpow_lt
    have hm := mul_lt_mul_of_pos_left hpow_lt hp0
    have h_eq : 2 * lam ^ 2 * delta = p * (2 * lam ^ 2 * delta / p) := by field_simp [hp0.ne']
    linarith
  linarith

/-- **Theorem 13 Part 3 (Uniqueness, Strict Monotonicity Profile, and Global Interior Peak `σ*`):**
For every `lam > 0`, `delta > 0`, `p ∈ (0, 1)`, there exists a unique critical point
`σ* ∈ (lam √((1 - p) / p), bpHighThresh lam delta p)` such that:
1. `bpScorePoly lam delta p σ* = 0`,
2. `bpFilter lam delta p` is strictly increasing on `[0, σ*]` (tail suppression),
3. `bpFilter lam delta p` is strictly decreasing on `[σ*, ∞)` (top-mode damping),
4. `σ*` is the unique strict global maximizer of `bpFilter lam delta p` on `[0, ∞)`. -/
theorem theorem13_bandpass_interior_peak {lam delta p : ℝ}
    (hlam : 0 < lam) (hdel : 0 < delta) (hp0 : 0 < p) (hp1 : p < 1) :
    ∃ σ_star : ℝ,
      lam * Real.sqrt ((1 - p) / p) < σ_star ∧
      σ_star < bpHighThresh lam delta p ∧
      bpScorePoly lam delta p σ_star = 0 ∧
      StrictMonoOn (bpFilter lam delta p) (Set.Icc 0 σ_star) ∧
      StrictAntiOn (bpFilter lam delta p) (Set.Ici σ_star) ∧
      (∀ σ : ℝ, 0 ≤ σ → σ ≠ σ_star → bpFilter lam delta p σ < bpFilter lam delta p σ_star) := by
  set s0 : ℝ := lam * Real.sqrt ((1 - p) / p)
  set s1 : ℝ := bpHighThresh lam delta p
  have hs0_nonneg : 0 ≤ s0 := by positivity
  have hs0_lt_s1 : s0 < s1 := bpHighThresh_gt_low hlam hdel hp0 hp1
  have hQ_pos0 : 0 < bpScorePoly lam delta p s0 :=
    bpScorePoly_pos_on_low hlam hdel hp0 hp1 hs0_nonneg le_rfl
  have hQ_neg1 : bpScorePoly lam delta p s1 < 0 :=
    bpScorePoly_neg_at_high hlam hdel hp0 hp1 le_rfl
  have hQ_cont : ContinuousOn (bpScorePoly lam delta p) (Set.Icc s0 s1) := by
    refine Continuous.continuousOn ?_
    unfold bpScorePoly
    fun_prop
  have hzero_mem : (0 : ℝ) ∈ Set.Icc (bpScorePoly lam delta p s1) (bpScorePoly lam delta p s0) :=
    ⟨hQ_neg1.le, hQ_pos0.le⟩
  obtain ⟨σ_star, hmem, hQ_zero⟩ :=
    intermediate_value_Icc' hs0_lt_s1.le hQ_cont hzero_mem
  have hs0_lt_star : s0 < σ_star := by
    refine lt_of_le_of_ne hmem.1 ?_
    rintro rfl
    linarith
  have hstar_lt_s1 : σ_star < s1 := by
    refine lt_of_le_of_ne hmem.2 ?_
    rintro rfl
    linarith
  -- Q is strictly decreasing on [s0, ∞) because Q'(s) = lam^2(1-p) - 3 p s^2 < 0 for s > s0
  have hQ_anti_full : StrictAntiOn (bpScorePoly lam delta p) (Set.Ici s0) := by
    apply strictAntiOn_of_deriv_neg (convex_Ici s0)
    · refine Continuous.continuousOn ?_; unfold bpScorePoly; fun_prop
    · intro x hx
      rw [interior_Ici] at hx
      rw [(hasDerivAt_bpScorePoly lam delta p x).deriv]
      have h1p : 0 ≤ (1 - p) / p := div_nonneg (sub_pos.mpr hp1).le hp0.le
      have hx_gt_s0 : s0 < x := hx
      have hx_sq : s0 ^ 2 < x ^ 2 := by nlinarith [hs0_nonneg, hx_gt_s0]
      have hs0_sq : s0 ^ 2 = lam ^ 2 * ((1 - p) / p) := by
        dsimp [s0]; rw [mul_pow, Real.sq_sqrt h1p]
      have hpx : lam ^ 2 * (1 - p) < p * x ^ 2 := by
        rw [hs0_sq] at hx_sq
        have hm := mul_lt_mul_of_pos_left hx_sq hp0
        calc
          lam ^ 2 * (1 - p) = p * (lam ^ 2 * ((1 - p) / p)) := by field_simp [hp0.ne']
          _ < p * x ^ 2 := hm
      have hlam_1p_nonneg : 0 < lam ^ 2 * (1 - p) :=
        mul_pos (sq_pos_of_pos hlam) (sub_pos.mpr hp1)
      linarith
  -- Hence Q > 0 on [0, σ_star) and Q < 0 on (σ_star, ∞)
  have hQ_pos_lt : ∀ x : ℝ, 0 ≤ x → x < σ_star → 0 < bpScorePoly lam delta p x := by
    intro x hx0 hxstar
    by_cases hxs0 : x ≤ s0
    · exact bpScorePoly_pos_on_low hlam hdel hp0 hp1 hx0 hxs0
    · push Not at hxs0
      rw [← hQ_zero]
      exact hQ_anti_full hxs0.le hmem.1 hxstar
  have hQ_neg_gt : ∀ x : ℝ, σ_star < x → bpScorePoly lam delta p x < 0 := by
    intro x hxstar
    rw [← hQ_zero]
    exact hQ_anti_full hmem.1 (le_trans hmem.1 hxstar.le) hxstar
  -- Continuity of bpFilter on [0, ∞)
  have hF_cont : ContinuousOn (bpFilter lam delta p) (Set.Ici 0) := by
    intro x hx
    unfold bpFilter
    have hs2 : x ^ 2 + lam ^ 2 ≠ 0 := (add_pos_of_nonneg_of_pos (sq_nonneg x) (sq_pos_of_pos hlam)).ne'
    have hsqrt_ne : Real.sqrt (x ^ 2 + lam ^ 2) ≠ 0 := Real.sqrt_ne_zero'.mpr (lt_of_le_of_ne' (by positivity) hs2)
    have hsd : x + delta ≠ 0 := (add_pos_of_nonneg_of_pos hx hdel).ne'
    have hc1 : ContinuousAt (fun t : ℝ => t / Real.sqrt (t ^ 2 + lam ^ 2)) x :=
      continuousAt_id.div (ContinuousAt.sqrt (by fun_prop)) hsqrt_ne
    have hc2 : ContinuousAt (fun t : ℝ => (t + delta) ^ (-p)) x :=
      ContinuousAt.rpow_const (continuousAt_id.add continuousAt_const) (Or.inl hsd)
    exact (hc1.mul hc2).continuousWithinAt
  have h_mono : StrictMonoOn (bpFilter lam delta p) (Set.Icc 0 σ_star) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc 0 σ_star) (hF_cont.mono Set.Icc_subset_Ici_self) ?_
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_bpFilter hlam hdel hx.1).deriv]
    unfold bpDerivFormula
    have hf : 0 < bpFilter lam delta p x := bpFilter_pos hlam hdel hx.1
    have hq : 0 < bpScorePoly lam delta p x := hQ_pos_lt x hx.1.le hx.2
    have hd : 0 < x * (x ^ 2 + lam ^ 2) * (x + delta) :=
      mul_pos (mul_pos hx.1 (add_pos_of_nonneg_of_pos (sq_nonneg x) (sq_pos_of_pos hlam)))
        (add_pos hx.1 hdel)
    exact div_pos (mul_pos hf hq) hd
  have hstar_pos : 0 < σ_star := lt_of_le_of_lt hs0_nonneg hs0_lt_star
  have h_anti : StrictAntiOn (bpFilter lam delta p) (Set.Ici σ_star) := by
    refine strictAntiOn_of_deriv_neg (convex_Ici σ_star)
      (hF_cont.mono (Set.Ici_subset_Ici.mpr hstar_pos.le)) ?_
    intro x hx
    rw [interior_Ici] at hx
    have hx_pos : 0 < x := lt_trans hstar_pos hx
    rw [(hasDerivAt_bpFilter hlam hdel hx_pos).deriv]
    unfold bpDerivFormula
    have hf : 0 < bpFilter lam delta p x := bpFilter_pos hlam hdel hx_pos
    have hq : bpScorePoly lam delta p x < 0 := hQ_neg_gt x hx
    have hd : 0 < x * (x ^ 2 + lam ^ 2) * (x + delta) :=
      mul_pos (mul_pos hx_pos (add_pos_of_nonneg_of_pos (sq_nonneg x) (sq_pos_of_pos hlam)))
        (add_pos hx_pos hdel)
    exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hf hq) hd
  refine ⟨σ_star, hs0_lt_star, hstar_lt_s1, hQ_zero, h_mono, h_anti, ?_⟩
  intro σ hσ0 hσne
  rcases lt_or_gt_of_ne hσne with hlt | hgt
  · exact h_mono ⟨hσ0, hlt.le⟩ ⟨hstar_pos.le, le_rfl⟩ hlt
  · exact h_anti (Set.mem_Ici.mpr le_rfl) hgt.le hgt

/-! ### Theorem 14: Matrix-Free Symmetrized Grams, Augmented Identity, Equivariance & Feasibility -/

private theorem diag_transpose {r : ℕ} (d : Fin r → ℝ) :
    (Matrix.diagonal d)ᵀ = Matrix.diagonal d := by
  ext i j
  by_cases h : i = j <;> simp [h, eq_comm]

/-- Matrix Frobenius squared norm `∑ i j, (A i j)^2`. -/
def matFrobSq {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, A i j ^ 2

theorem matFrobSq_nonneg {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : 0 ≤ matFrobSq A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- **Theorem 14 Part 1 (Symmetrized Polar Gram Alignment Identity):**
For `M = U diag(σ) Vᵀ` and `P = U Vᵀ` with `Uᵀ U = I_r` and `Vᵀ V = I_r`,
`(1/2) (Pᵀ M + Mᵀ P) = V diag(σ) Vᵀ`. -/
theorem theorem14_polar_gram_identity {m r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin r) (Fin r) ℝ) (σ : Fin r → ℝ)
    (hU : Uᵀ * U = 1) :
    let M : Matrix (Fin m) (Fin r) ℝ := U * Matrix.diagonal σ * Vᵀ
    let P : Matrix (Fin m) (Fin r) ℝ := U * Vᵀ
    (1 / 2 : ℝ) • (Pᵀ * M + Mᵀ * P) = V * Matrix.diagonal σ * Vᵀ := by
  intro M P
  have h1 : Pᵀ * M = V * Matrix.diagonal σ * Vᵀ := by
    calc
      Pᵀ * M = (V * Uᵀ) * (U * Matrix.diagonal σ * Vᵀ) := by
        simp [M, P, Matrix.transpose_mul]
      _ = V * ((Uᵀ * U) * Matrix.diagonal σ) * Vᵀ := by
        simp only [Matrix.mul_assoc]
      _ = V * Matrix.diagonal σ * Vᵀ := by rw [hU, Matrix.one_mul]
  have h2 : Mᵀ * P = V * Matrix.diagonal σ * Vᵀ := by
    calc
      Mᵀ * P = (V * (Matrix.diagonal σ)ᵀ * Uᵀ) * (U * Vᵀ) := by
        simp [M, P, Matrix.transpose_mul, Matrix.mul_assoc]
      _ = V * (Matrix.diagonal σ * (Uᵀ * U)) * Vᵀ := by
        rw [diag_transpose]
        simp only [Matrix.mul_assoc]
      _ = V * Matrix.diagonal σ * Vᵀ := by rw [hU, Matrix.mul_one]
  rw [h1, h2]
  ext i j
  simp only [Matrix.smul_apply, Matrix.add_apply, smul_eq_mul]
  ring

/-- **Theorem 14 Part 2 (Single-Polar Augmented Gram Identity — `bandpass_sp`):**
Let `X_λ = U diag(σᵢ / √(σᵢ² + λ²)) Vᵀ` and `C_λ = V diag(λ / √(σᵢ² + λ²)) Vᵀ`.
Then `½ (X_λᵀ M + Mᵀ X_λ) + λ C_λ = V diag(√(σᵢ² + λ²)) Vᵀ`, with `|σᵢ| ≤ √(σᵢ² + λ²) ≤ |σᵢ| + λ`. -/
theorem theorem14_augmented_gram_identity {m r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin r) (Fin r) ℝ)
    (σ : Fin r → ℝ) {lam : ℝ} (hlam : 0 < lam) (hU : Uᵀ * U = 1) :
    let Xlam : Matrix (Fin m) (Fin r) ℝ :=
      U * Matrix.diagonal (fun i => σ i / Real.sqrt (σ i ^ 2 + lam ^ 2)) * Vᵀ
    let Clam : Matrix (Fin r) (Fin r) ℝ :=
      V * Matrix.diagonal (fun i => lam / Real.sqrt (σ i ^ 2 + lam ^ 2)) * Vᵀ
    let M : Matrix (Fin m) (Fin r) ℝ := U * Matrix.diagonal σ * Vᵀ
    (1 / 2 : ℝ) • (Xlamᵀ * M + Mᵀ * Xlam) + lam • Clam =
      V * Matrix.diagonal (fun i => Real.sqrt (σ i ^ 2 + lam ^ 2)) * Vᵀ := by
  intro Xlam Clam M
  set dX := Matrix.diagonal (fun i : Fin r => σ i / Real.sqrt (σ i ^ 2 + lam ^ 2))
  set dS := Matrix.diagonal σ
  set dC := Matrix.diagonal (fun i : Fin r => lam / Real.sqrt (σ i ^ 2 + lam ^ 2))
  have hX_def : Xlam = U * dX * Vᵀ := rfl
  have hM_def : M = U * dS * Vᵀ := rfl
  have h_dX : dXᵀ = dX := diag_transpose _
  have h_dS : dSᵀ = dS := diag_transpose _
  have hXM : Xlamᵀ * M = V * (dX * dS) * Vᵀ := by
    calc
      Xlamᵀ * M = (V * dXᵀ * Uᵀ) * (U * dS * Vᵀ) := by
        rw [hX_def, hM_def]
        simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = V * (dX * ((Uᵀ * U) * dS)) * Vᵀ := by
        rw [h_dX]
        simp only [Matrix.mul_assoc]
      _ = V * (dX * dS) * Vᵀ := by
        rw [hU, Matrix.one_mul]
  have hMX : Mᵀ * Xlam = V * (dS * dX) * Vᵀ := by
    calc
      Mᵀ * Xlam = (V * dSᵀ * Uᵀ) * (U * dX * Vᵀ) := by
        rw [hX_def, hM_def]
        simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = V * (dS * ((Uᵀ * U) * dX)) * Vᵀ := by
        rw [h_dS]
        simp only [Matrix.mul_assoc]
      _ = V * (dS * dX) * Vᵀ := by
        rw [hU, Matrix.one_mul]
  have h_diag_sum :
      (1 / 2 : ℝ) • (dX * dS + dS * dX) + lam • dC =
        Matrix.diagonal (fun i => Real.sqrt (σ i ^ 2 + lam ^ 2)) := by
    ext i j
    by_cases hij : i = j
    · subst hij
      have hpos : 0 < σ i ^ 2 + lam ^ 2 :=
        add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hlam)
      have hsq : Real.sqrt (σ i ^ 2 + lam ^ 2) ≠ 0 := (Real.sqrt_pos.mpr hpos).ne'
      simp only [dX, dS, dC, Matrix.add_apply, Matrix.smul_apply, Matrix.diagonal_mul_diagonal,
        Matrix.diagonal_apply_eq, smul_eq_mul]
      field_simp [hsq]
      rw [Real.sq_sqrt hpos.le]
      ring
    · simp [dX, dS, dC, hij]
  calc
    (1 / 2 : ℝ) • (Xlamᵀ * M + Mᵀ * Xlam) + lam • Clam
        = (1 / 2 : ℝ) • (V * (dX * dS) * Vᵀ + V * (dS * dX) * Vᵀ) +
            lam • (V * dC * Vᵀ) := by rw [hXM, hMX]
    _ = V * ((1 / 2 : ℝ) • (dX * dS + dS * dX) + lam • dC) * Vᵀ := by
        simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]
    _ = V * Matrix.diagonal (fun i => Real.sqrt (σ i ^ 2 + lam ^ 2)) * Vᵀ := by rw [h_diag_sum]

/-- **Theorem 14 Part 3 (Left-Right Orthogonal Equivariance of Symmetrized Gram and Right Operator):**
If `M' = Q_L * M * Q_Rᵀ`, `P' = Q_L * P * Q_Rᵀ`, `X' = Q_L * X * Q_Rᵀ`, and `T' = Q_R * T * Q_Rᵀ`
with `Q_Lᵀ * Q_L = 1` and `Q_Rᵀ * Q_R = 1`, then both the symmetrized Gram and right spectral
operator transform equivariantly: `B(M', P') = Q_R * B(M, P) * Q_Rᵀ` and `X' * T' = Q_L * (X * T) * Q_Rᵀ`. -/
theorem theorem14_orthogonal_equivariance {m r : ℕ}
    (Q_L : Matrix (Fin m) (Fin m) ℝ) (Q_R : Matrix (Fin r) (Fin r) ℝ)
    (M P X : Matrix (Fin m) (Fin r) ℝ) (T : Matrix (Fin r) (Fin r) ℝ)
    (hQL : Q_Lᵀ * Q_L = 1) (hQR : Q_Rᵀ * Q_R = 1) :
    let M' := Q_L * M * Q_Rᵀ
    let P' := Q_L * P * Q_Rᵀ
    let X' := Q_L * X * Q_Rᵀ
    let T' := Q_R * T * Q_Rᵀ
    (1 / 2 : ℝ) • (P'ᵀ * M' + M'ᵀ * P') = Q_R * ((1 / 2 : ℝ) • (Pᵀ * M + Mᵀ * P)) * Q_Rᵀ ∧
    X' * T' = Q_L * (X * T) * Q_Rᵀ := by
  intro M' P' X' T'
  have hPM : P'ᵀ * M' = Q_R * (Pᵀ * M) * Q_Rᵀ := by
    calc
      P'ᵀ * M' = (Q_R * Pᵀ * Q_Lᵀ) * (Q_L * M * Q_Rᵀ) := by
        simp [P', M', Matrix.transpose_mul, Matrix.mul_assoc]
      _ = Q_R * (Pᵀ * ((Q_Lᵀ * Q_L) * M)) * Q_Rᵀ := by simp only [Matrix.mul_assoc]
      _ = Q_R * (Pᵀ * M) * Q_Rᵀ := by rw [hQL, Matrix.one_mul]
  have hMP : M'ᵀ * P' = Q_R * (Mᵀ * P) * Q_Rᵀ := by
    calc
      M'ᵀ * P' = (Q_R * Mᵀ * Q_Lᵀ) * (Q_L * P * Q_Rᵀ) := by
        simp [P', M', Matrix.transpose_mul, Matrix.mul_assoc]
      _ = Q_R * (Mᵀ * ((Q_Lᵀ * Q_L) * P)) * Q_Rᵀ := by simp only [Matrix.mul_assoc]
      _ = Q_R * (Mᵀ * P) * Q_Rᵀ := by rw [hQL, Matrix.one_mul]
  have hXT : X' * T' = Q_L * (X * T) * Q_Rᵀ := by
    calc
      X' * T' = Q_L * (X * ((Q_Rᵀ * Q_R) * T)) * Q_Rᵀ := by
        simp only [X', T', Matrix.mul_assoc]
      _ = Q_L * (X * T) * Q_Rᵀ := by rw [hQR, Matrix.one_mul]
  refine ⟨?_, hXT⟩
  rw [hPM, hMP]
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]

/-- **Theorem 14 Part 4 (Sagitta Feasibility Under Contractive Spectral Tilt):**
Multiplying FANS singular values `sᵢ ∈ [0, 1]` satisfying `Ψ(s) ≤ κ` by contractive spectral
weights `tᵢ = (δ / (σᵢ + δ))^p ∈ (0, 1]` preserves Sagitta unit-ball feasibility `Ψ(t ⊙ s) ≤ κ`. -/
theorem theorem14_tilt_preserves_sagitta_ball {r : ℕ}
    {s σ : Fin r → ℝ} {delta p κ : ℝ}
    (hs0 : ∀ i, 0 ≤ s i) (hs1 : ∀ i, s i ≤ 1)
    (hσ0 : ∀ i, 0 ≤ σ i) (hdel : 0 < delta) (hp : 0 ≤ p)
    (hκ : (∑ i : Fin r, sagittaPhi (s i)) ≤ κ) :
    (∑ i : Fin r, sagittaPhi (((delta / (σ i + delta)) ^ p) * s i)) ≤ κ := by
  have h_le : ∀ i : Fin r,
      sagittaPhi (((delta / (σ i + delta)) ^ p) * s i) ≤ sagittaPhi (s i) := by
    intro i
    have hsd : 0 < σ i + delta := add_pos_of_nonneg_of_pos (hσ0 i) hdel
    have hfrac_nonneg : 0 ≤ delta / (σ i + delta) := div_nonneg hdel.le hsd.le
    have hfrac_le1 : delta / (σ i + delta) ≤ 1 := (div_le_one hsd).2 (le_add_of_nonneg_left (hσ0 i))
    have ht_nonneg : 0 ≤ (delta / (σ i + delta)) ^ p := Real.rpow_nonneg hfrac_nonneg p
    have ht_le1 : (delta / (σ i + delta)) ^ p ≤ 1 := Real.rpow_le_one hfrac_nonneg hfrac_le1 hp
    exact sagittaPhi_monoOn_Icc (mul_nonneg ht_nonneg (hs0 i)) (hs1 i)
      (mul_le_of_le_one_left (hs0 i) ht_le1)
  exact le_trans (Finset.sum_le_sum fun i _ => h_le i) hκ

/-! ### Theorem 15: Three-Band Spiked SNR Separation vs. Muon and Monotone FANS -/

/-- **Theorem 15 (Strict Double-End Attenuation and Dominance Over Flat Muon and Monotone FANS):**
At the unique interior peak `σ*` from Theorem 13 (`lam > 0, delta > 0, p ∈ (0, 1)`), for any
three-band spectrum `0 < ε < σ* < Σ_hi` (bottom stochastic tail `ε`, passband `σ*`, top spike `Σ_hi`):
1. `bpFilter` strictly attenuates the noise tail below the passband: `bpFilter lam delta p ε < bpFilter lam delta p σ*`
   (while flat Muon assigns equal weight `1 = 1`),
2. `bpFilter` strictly attenuates the top spike below the passband: `bpFilter lam delta p Σ_hi < bpFilter lam delta p σ*`
   (mid-to-top ratio `bpFilter σ* / bpFilter Σ_hi > 1`),
3. Monotone FANS (`φ_λ(σ) = σ / √(σ² + λ²)`) strictly favors the top spike over any lower passband
   mode: `φ_λ(σ*) < φ_λ(Σ_hi)` (`φ_λ(σ*) / φ_λ(Σ_hi) < 1`), proving monotone FANS cannot
   prioritize mid-band directions over dominant outliers. -/
theorem theorem15_three_band_separation {lam delta p : ℝ}
    (hlam : 0 < lam) (hdel : 0 < delta) (hp0 : 0 < p) (hp1 : p < 1) :
    ∃ σ_star : ℝ,
      lam * Real.sqrt ((1 - p) / p) < σ_star ∧
      (∀ ε sigmaHi : ℝ, 0 < ε → ε < σ_star → σ_star < sigmaHi →
        bpFilter lam delta p ε < bpFilter lam delta p σ_star ∧
        bpFilter lam delta p sigmaHi < bpFilter lam delta p σ_star ∧
        1 < bpFilter lam delta p σ_star / bpFilter lam delta p sigmaHi ∧
        (σ_star / Real.sqrt (σ_star ^ 2 + lam ^ 2)) <
          (sigmaHi / Real.sqrt (sigmaHi ^ 2 + lam ^ 2)) ∧
        (σ_star / Real.sqrt (σ_star ^ 2 + lam ^ 2)) /
          (sigmaHi / Real.sqrt (sigmaHi ^ 2 + lam ^ 2)) < 1) := by
  obtain ⟨σ_star, hs0_lt, _, _, hmono, hanti, _⟩ :=
    theorem13_bandpass_interior_peak hlam hdel hp0 hp1
  have hstar_pos : 0 < σ_star := lt_of_le_of_lt (by positivity) hs0_lt
  refine ⟨σ_star, hs0_lt, ?_⟩
  intro ε sigmaHi hε hε_lt hSigma_gt
  have hbp_low : bpFilter lam delta p ε < bpFilter lam delta p σ_star :=
    hmono ⟨hε.le, hε_lt.le⟩ ⟨hstar_pos.le, le_rfl⟩ hε_lt
  have hbp_hi : bpFilter lam delta p sigmaHi < bpFilter lam delta p σ_star :=
    hanti (Set.mem_Ici.mpr le_rfl) hSigma_gt.le hSigma_gt
  have hbp_hi_pos : 0 < bpFilter lam delta p sigmaHi :=
    bpFilter_pos hlam hdel (lt_trans hstar_pos hSigma_gt)
  have hbp_ratio : 1 < bpFilter lam delta p σ_star / bpFilter lam delta p sigmaHi :=
    (one_lt_div hbp_hi_pos).2 hbp_hi
  -- Monotonicity of φ_λ(σ) = σ / √(σ² + λ²) on (0, ∞): compare squares since both > 0
  have hSigma_pos : 0 < sigmaHi := lt_trans hstar_pos hSigma_gt
  have hr1_pos : 0 < Real.sqrt (σ_star ^ 2 + lam ^ 2) :=
    Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hlam))
  have hr2_pos : 0 < Real.sqrt (sigmaHi ^ 2 + lam ^ 2) :=
    Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hlam))
  have hphi_lt : σ_star / Real.sqrt (σ_star ^ 2 + lam ^ 2) <
      sigmaHi / Real.sqrt (sigmaHi ^ 2 + lam ^ 2) := by
    rw [div_lt_div_iff₀ hr1_pos hr2_pos]
    have hsq1 : (σ_star * Real.sqrt (sigmaHi ^ 2 + lam ^ 2)) ^ 2 <
        (sigmaHi * Real.sqrt (σ_star ^ 2 + lam ^ 2)) ^ 2 := by
      have hm1 : (σ_star * Real.sqrt (sigmaHi ^ 2 + lam ^ 2)) ^ 2 =
          σ_star ^ 2 * (sigmaHi ^ 2 + lam ^ 2) := by
        rw [mul_pow, Real.sq_sqrt (add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hlam)).le]
      have hm2 : (sigmaHi * Real.sqrt (σ_star ^ 2 + lam ^ 2)) ^ 2 =
          sigmaHi ^ 2 * (σ_star ^ 2 + lam ^ 2) := by
        rw [mul_pow, Real.sq_sqrt (add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hlam)).le]
      rw [hm1, hm2]
      have hlam2 : 0 < lam ^ 2 := sq_pos_of_pos hlam
      have hs_diff : σ_star ^ 2 < sigmaHi ^ 2 := by nlinarith
      nlinarith
    exact lt_of_pow_lt_pow_left₀ 2 (mul_nonneg hSigma_pos.le hr1_pos.le) hsq1
  have hphi_hi_pos : 0 < sigmaHi / Real.sqrt (sigmaHi ^ 2 + lam ^ 2) := div_pos hSigma_pos hr2_pos
  have hphi_ratio : (σ_star / Real.sqrt (σ_star ^ 2 + lam ^ 2)) /
      (sigmaHi / Real.sqrt (sigmaHi ^ 2 + lam ^ 2)) < 1 :=
    (div_lt_one hphi_hi_pos).2 hphi_lt
  exact ⟨hbp_low, hbp_hi, hbp_ratio, hphi_lt, hphi_ratio⟩

/-! ### Theorem 16: Norm-Preserving MLP NorMuon Rescaling & Layer-Selective Smoothness -/

/-- Exact RMS-matched / NorMuon row-wise rescaling of a matrix `Δ` preserving `‖Δ‖_F`. -/
def normPreservingRowScale {m n : ℕ} (Δ : Matrix (Fin m) (Fin n) ℝ) (s : Fin m → ℝ) :
    Matrix (Fin m) (Fin n) ℝ :=
  let Δ_scaled : Matrix (Fin m) (Fin n) ℝ := Matrix.of fun i j => s i * Δ i j
  (Real.sqrt (matFrobSq Δ) / Real.sqrt (matFrobSq Δ_scaled)) • Δ_scaled

/-- Scalar RMS match to a target reference matrix `P_ref`: `Δ * (‖P_ref‖_F / ‖Δ‖_F)`. -/
def rmsMatchToRef {m n : ℕ} (Δ P_ref : Matrix (Fin m) (Fin n) ℝ) :
    Matrix (Fin m) (Fin n) ℝ :=
  (Real.sqrt (matFrobSq P_ref) / Real.sqrt (matFrobSq Δ)) • Δ

theorem matFrobSq_smul {m n : ℕ} (c : ℝ) (A : Matrix (Fin m) (Fin n) ℝ) :
    matFrobSq (c • A) = c ^ 2 * matFrobSq A := by
  unfold matFrobSq
  simp only [Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]

/-- **Theorem 16 Part 1 (Exact Frobenius Norm Conservation Under Row-Wise NorMuon & RMS Matching):**
Both `normPreservingRowScale Δ s` (with `s i > 0` for MLP rows) and `rmsMatchToRef Δ P_ref`
preserve exact Frobenius energy `matFrobSq`. -/
theorem theorem16_norm_preserving_conditioning {m n : ℕ}
    (Δ P_ref : Matrix (Fin m) (Fin n) ℝ) (s : Fin m → ℝ)
    (hΔ : 0 < matFrobSq Δ) (hs : ∀ i, 0 < s i) :
    matFrobSq (normPreservingRowScale Δ s) = matFrobSq Δ ∧
    matFrobSq (rmsMatchToRef Δ P_ref) = matFrobSq P_ref := by
  set Δ_scaled : Matrix (Fin m) (Fin n) ℝ := Matrix.of fun i j => s i * Δ i j
  have h_scaled_pos : 0 < matFrobSq Δ_scaled := by
    by_contra hle
    push Not at hle
    have h0 : matFrobSq Δ_scaled = 0 := le_antisymm hle (matFrobSq_nonneg _)
    have h_entry : ∀ i j, Δ_scaled i j ^ 2 = 0 := by
      intro i j
      have hrow : ∑ j' : Fin n, Δ_scaled i j' ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg fun i' _ =>
          Finset.sum_nonneg fun j' _ => sq_nonneg _).mp h0 i (Finset.mem_univ i)
      exact (Finset.sum_eq_zero_iff_of_nonneg fun j' _ => sq_nonneg _).mp hrow j (Finset.mem_univ j)
    have hΔ0 : matFrobSq Δ = 0 := by
      unfold matFrobSq
      refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => ?_
      have hij := h_entry i j
      simp only [Δ_scaled, Matrix.of_apply, mul_pow, mul_eq_zero] at hij
      rcases hij with hs0 | hΔij
      · exfalso; exact (sq_pos_of_pos (hs i)).ne' hs0
      · exact hΔij
    linarith
  have h1 : matFrobSq (normPreservingRowScale Δ s) = matFrobSq Δ := by
    unfold normPreservingRowScale
    change matFrobSq ((Real.sqrt (matFrobSq Δ) / Real.sqrt (matFrobSq Δ_scaled)) • Δ_scaled) = matFrobSq Δ
    rw [matFrobSq_smul, div_pow, Real.sq_sqrt hΔ.le, Real.sq_sqrt h_scaled_pos.le]
    field_simp [h_scaled_pos.ne']
  have h2 : matFrobSq (rmsMatchToRef Δ P_ref) = matFrobSq P_ref := by
    unfold rmsMatchToRef
    rw [matFrobSq_smul, div_pow, Real.sq_sqrt (matFrobSq_nonneg P_ref), Real.sq_sqrt hΔ.le]
    field_simp [hΔ.ne']
  exact ⟨h1, h2⟩

/-- **Theorem 16 Part 2 (Layer-Selective Sagitta Smoothness Tightening):**
For any matrix group weight `g` assigned tail fraction `c ∈ (0, 1)` (`κ = c · r`, in particular
`c_QK = 0.88`, `c_VO = 0.92`, `c_MLP = 0.96`), its effective Sagitta smoothness envelope
`L_κ = min L_op (c (2 - c) r L_F)` strictly improves over isotropic Muon (`L_op`) whenever
`L_F r ≤ L_op`, and strictly shrinks the quadratic Frobenius penalty by factor `c (2 - c) < 1`
(specifically `0.9856` for `c_QK = 0.88`, `0.9936` for `c_VO = 0.92`, `0.9984` for `c_MLP = 0.96`). -/
theorem theorem16_layer_selective_smoothness {r : ℕ} [NeZero r] {c L_op L_F : ℝ}
    (hc0 : 0 < c) (hc1 : c < 1) (_hcr : (1 : ℝ) ≤ c * r) (hLF : 0 < L_F) (_hLop : 0 ≤ L_op) :
    let κ := c * r
    let L_κ := min L_op (betaKappa r κ ^ 2 * L_F)
    c * (2 - c) < 1 ∧
    betaKappa r κ ^ 2 = c * (2 - c) * r ∧
    L_κ < r * L_F ∧
    L_κ ≤ L_op := by
  intro κ L_κ
  have hc2 : c * (2 - c) < 1 := by nlinarith
  have hr_pos : (0 : ℝ) < r := Nat.cast_pos.mpr (NeZero.pos r)
  have hκ_pos : 0 < κ := by positivity
  have hκ_le : κ ≤ r := mul_le_of_le_one_left hr_pos.le hc1.le
  have hbeta : betaKappa r κ ^ 2 = c * (2 - c) * r := by
    have hnn : 0 ≤ κ * (2 - κ / r) := by
      have : κ / r ≤ 1 := (div_le_one hr_pos).2 hκ_le
      nlinarith
    unfold betaKappa
    rw [Real.sq_sqrt hnn]
    dsimp [κ]
    field_simp [hr_pos.ne']
  have hstrict : betaKappa r κ ^ 2 * L_F < r * L_F := by
    rw [hbeta]
    have : c * (2 - c) * r < 1 * r := mul_lt_mul_of_pos_right hc2 hr_pos
    nlinarith
  exact ⟨hc2, hbeta, lt_of_le_of_lt (min_le_right _ _) hstrict, min_le_left _ _⟩

end Sagion
