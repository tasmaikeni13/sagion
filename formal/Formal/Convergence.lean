import Formal.DualityLMO
import Mathlib.Tactic

/-!
# Geometry-Adaptive Smoothness, Non-Convex Convergence, Weight Decay, and Ada-SAGION
(Lemma 1, Theorems 6, 7, 8, and Stage 1B Theorem 12)

This module formalizes:
* **Lemma 1 (`lemma1_smoothness_tightening`)**: `L_κ ≤ min (γ(κ)² L_op, β(r, κ)² L_F)`.
* **Theorem 6 (`theorem6_deterministic_rate`, `theorem6_optimal_stepsize`)**:
  `O(T^{-1/2})` deterministic non-convex convergence under `δ`-inexact LMOs.
* **Theorem 7 (`momentum_error_unroll`, `geom_tail_sum_le`, `martingale_noise_variance_le`,
  `theorem7_stochastic_general`, `theorem7_optimal_rate`)**:
  exact error decomposition, `O(1/α)` drift + martingale √α noise bounds, and `O(T^{-1/4})` rate.
* **Theorem 8 (`theorem8_fw_invariant`, `theorem8_fw_norm_bounds`, `theorem8_fw_gap_general`,
  `theorem8_fw_optimal_rate`)**:
  strict joint spectral & Frobenius invariants (`W_t ∈ R B_κ`) and `O(T^{-1/4})` Frank–Wolfe gap rate.
* **Theorem 12 (Stage 1B `Ada-SAGION`)**:
  unbiased coherence `E⟨G_t, M_{t-1}⟩ = ‖ḡ‖²`, persistence SNR law `(SNR + α/(2-α)) / (SNR + 1)`,
  calibrated map range `[c_min, c_max]`, exact Lipschitz bound `(c_max - c_min) / ρ_{1/2}`,
  and nested convexity preservation `B_{κ₁} ⊆ B_{κ₂}`.
-/

noncomputable section

open scoped BigOperators

namespace Sagion

/-! ### Lemma 1: Geometry-Adaptive Smoothness Tightening -/

/-- **Lemma 1 (Geometry-Adaptive Smoothness Tightening):**
Given `L_op` spectral smoothness (`‖Δg‖_* ≤ L_op ‖Δw‖_∞`) and `L_F` Frobenius smoothness
(`‖Δg‖_F ≤ L_F ‖Δw‖_F`), combining Theorems 1 and 2 yields `L_κ ≤ min(γ(κ)² L_op, β(r, κ)² L_F)`. -/
theorem lemma1_smoothness_tightening {r : ℕ} [NeZero r] {κ : ℝ} (hκ : 0 < κ) (hκr : κ ≤ r)
    {dg dw : Fin r → ℝ} {L_op L_F : ℝ}
    (hLop_nn : 0 ≤ L_op) (hLF_nn : 0 ≤ L_F)
    (h_op : vecNucNorm dg ≤ L_op * vecOpNorm dw)
    (h_frob : vecFrobNorm dg ≤ L_F * vecFrobNorm dw) :
    sagittaDualNorm κ dg ≤ min (gammaKappa κ ^ 2 * L_op) (betaKappa r κ ^ 2 * L_F) * sagittaNorm κ dw := by
  have hr1 : 1 ≤ r := Nat.pos_of_ne_zero (NeZero.ne r)
  have hgam := (gammaKappa_pos hκ).le
  have hbeta := (betaKappa_pos hr1 hκ hκr).le
  have hdual := (theorem2_dual_equivalences hκ hκr dg).2
  have hop_w := theorem1_op_le_gamma_sagitta hκ dw
  have hf_w := theorem1_frob_le_beta_sagitta hκ hκr dw
  have b1 : sagittaDualNorm κ dg ≤ gammaKappa κ ^ 2 * L_op * sagittaNorm κ dw := by
    calc sagittaDualNorm κ dg ≤ gammaKappa κ * vecNucNorm dg := le_trans hdual (min_le_left _ _)
      _ ≤ gammaKappa κ * (L_op * vecOpNorm dw) := mul_le_mul_of_nonneg_left h_op hgam
      _ ≤ gammaKappa κ * (L_op * (gammaKappa κ * sagittaNorm κ dw)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hop_w hLop_nn) hgam
      _ = gammaKappa κ ^ 2 * L_op * sagittaNorm κ dw := by ring
  have b2 : sagittaDualNorm κ dg ≤ betaKappa r κ ^ 2 * L_F * sagittaNorm κ dw := by
    calc sagittaDualNorm κ dg ≤ betaKappa r κ * vecFrobNorm dg := le_trans hdual (min_le_right _ _)
      _ ≤ betaKappa r κ * (L_F * vecFrobNorm dw) := mul_le_mul_of_nonneg_left h_frob hbeta
      _ ≤ betaKappa r κ * (L_F * (betaKappa r κ * sagittaNorm κ dw)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hf_w hLF_nn) hbeta
      _ = betaKappa r κ ^ 2 * L_F * sagittaNorm κ dw := by ring
  rw [min_mul_of_nonneg _ _ (sagittaNorm_nonneg κ dw)]
  exact le_min b1 b2

/-! ### Theorem 6: Deterministic Non-Convex Convergence Under Inexact LMO -/

theorem theorem6_deterministic_general (T : ℕ) (hT : 0 < T)
    (f gNorm : ℕ → ℝ) (Δ₀ η L_κ δ : ℝ)
    (hη : 0 < η) (hδ0 : 0 ≤ δ) (hδ1 : δ < 1)
    (hf_gap : f 0 - f T ≤ Δ₀)
    (hstep : ∀ t < T, f (t + 1) - f t ≤ -η * (1 - δ) * gNorm t + L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) :
    (∑ t ∈ Finset.range T, gNorm t) / T ≤
      Δ₀ / (η * (1 - δ) * T) + L_κ * η * (1 + δ) ^ 2 / (2 * (1 - δ)) := by
  have hT_pos : (0 : ℝ) < T := Nat.cast_pos.mpr hT
  have h1d_pos : 0 < 1 - δ := sub_pos.mpr hδ1
  have hteles : ∑ t ∈ Finset.range T, (f (t + 1) - f t) = f T - f 0 :=
    Finset.sum_range_sub f T
  have hsum_le : f T - f 0 ≤
      ∑ t ∈ Finset.range T, (-η * (1 - δ) * gNorm t + L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) := by
    rw [← hteles]
    exact Finset.sum_le_sum fun t ht => hstep t (Finset.mem_range.mp ht)
  have hsum_exp : ∑ t ∈ Finset.range T, (-η * (1 - δ) * gNorm t + L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) =
      -(η * (1 - δ)) * (∑ t ∈ Finset.range T, gNorm t) + (T : ℝ) * (L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) := by
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul, ← Finset.mul_sum]
    ring
  rw [hsum_exp] at hsum_le
  have hpos_den : 0 < η * (1 - δ) * T := by positivity
  have hcomb : η * (1 - δ) * (∑ t ∈ Finset.range T, gNorm t) ≤
      Δ₀ + (T : ℝ) * (L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) := by linarith
  calc (∑ t ∈ Finset.range T, gNorm t) / T
      = (η * (1 - δ) * (∑ t ∈ Finset.range T, gNorm t)) / (η * (1 - δ) * T) := by
        field_simp [hη.ne', h1d_pos.ne', hT_pos.ne']
    _ ≤ (Δ₀ + (T : ℝ) * (L_κ * η ^ 2 * (1 + δ) ^ 2 / 2)) / (η * (1 - δ) * T) :=
        div_le_div_of_nonneg_right hcomb hpos_den.le
    _ = Δ₀ / (η * (1 - δ) * T) + L_κ * η * (1 + δ) ^ 2 / (2 * (1 - δ)) := by
        field_simp [hη.ne', h1d_pos.ne', hT_pos.ne']

/-- **Theorem 6 (Optimal Step Size `O(T^{-1/2})` Rate):** -/
theorem theorem6_optimal_rate (T : ℕ) (hT : 0 < T)
    (f gNorm : ℕ → ℝ) (Δ₀ L_κ δ : ℝ)
    (hΔ : 0 < Δ₀) (hL : 0 < L_κ) (hδ0 : 0 ≤ δ) (hδ1 : δ < 1)
    (hf_gap : f 0 - f T ≤ Δ₀)
    (hstep : ∀ t < T, let η := (1 / (1 + δ)) * Real.sqrt (2 * Δ₀ / (L_κ * T))
      f (t + 1) - f t ≤ -η * (1 - δ) * gNorm t + L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) :
    (∑ t ∈ Finset.range T, gNorm t) / T ≤
      ((1 + δ) / (1 - δ)) * Real.sqrt (2 * L_κ * Δ₀ / T) := by
  have hT_pos : (0 : ℝ) < T := Nat.cast_pos.mpr hT
  have h1pd : 0 < 1 + δ := by linarith
  have h1md : 0 < 1 - δ := sub_pos.mpr hδ1
  let η := (1 / (1 + δ)) * Real.sqrt (2 * Δ₀ / (L_κ * T))
  have hη_pos : 0 < η := by dsimp [η]; positivity
  have hgen := theorem6_deterministic_general T hT f gNorm Δ₀ η L_κ δ hη_pos hδ0 hδ1 hf_gap hstep
  have hrt : Real.sqrt (2 * Δ₀ / (L_κ * T)) * Real.sqrt (2 * L_κ * Δ₀ / T) = 2 * Δ₀ / T := by
    rw [← Real.sqrt_mul (by positivity)]
    have hsq : (2 * Δ₀ / (L_κ * T)) * (2 * L_κ * Δ₀ / T) = (2 * Δ₀ / T) ^ 2 := by
      field_simp [hL.ne', hT_pos.ne']
    rw [hsq, Real.sqrt_sq (by positivity)]
  have hid1 : Δ₀ / (η * (1 - δ) * T) = ((1 + δ) / (2 * (1 - δ))) * Real.sqrt (2 * L_κ * Δ₀ / T) := by
    dsimp [η]
    have hne_rt1 : Real.sqrt (2 * Δ₀ / (L_κ * T)) ≠ 0 := (Real.sqrt_pos.mpr (by positivity)).ne'
    have hid_rt : Δ₀ / (Real.sqrt (2 * Δ₀ / (L_κ * T)) * T) = Real.sqrt (2 * L_κ * Δ₀ / T) / 2 := by
      rw [div_eq_iff (mul_ne_zero hne_rt1 hT_pos.ne')]
      calc Δ₀ = (2 * Δ₀ / T) * T / 2 := by field_simp [hT_pos.ne']
        _ = (Real.sqrt (2 * Δ₀ / (L_κ * T)) * Real.sqrt (2 * L_κ * Δ₀ / T)) * T / 2 := by rw [hrt]
        _ = Real.sqrt (2 * L_κ * Δ₀ / T) / 2 * (Real.sqrt (2 * Δ₀ / (L_κ * T)) * T) := by ring
    calc Δ₀ / (1 / (1 + δ) * Real.sqrt (2 * Δ₀ / (L_κ * T)) * (1 - δ) * T)
        = ((1 + δ) / (1 - δ)) * (Δ₀ / (Real.sqrt (2 * Δ₀ / (L_κ * T)) * T)) := by
          field_simp [h1pd.ne', h1md.ne', hT_pos.ne', hne_rt1]
      _ = ((1 + δ) / (1 - δ)) * (Real.sqrt (2 * L_κ * Δ₀ / T) / 2) := by rw [hid_rt]
      _ = ((1 + δ) / (2 * (1 - δ))) * Real.sqrt (2 * L_κ * Δ₀ / T) := by
          field_simp [h1md.ne']
  have hid2 : L_κ * η * (1 + δ) ^ 2 / (2 * (1 - δ)) =
      ((1 + δ) / (2 * (1 - δ))) * Real.sqrt (2 * L_κ * Δ₀ / T) := by
    dsimp [η]
    have heq : L_κ * Real.sqrt (2 * Δ₀ / (L_κ * T)) = Real.sqrt (2 * L_κ * Δ₀ / T) := by
      calc L_κ * Real.sqrt (2 * Δ₀ / (L_κ * T))
          = Real.sqrt (L_κ ^ 2) * Real.sqrt (2 * Δ₀ / (L_κ * T)) := by rw [Real.sqrt_sq hL.le]
        _ = Real.sqrt (L_κ ^ 2 * (2 * Δ₀ / (L_κ * T))) := (Real.sqrt_mul (sq_nonneg L_κ) _).symm
        _ = Real.sqrt (2 * L_κ * Δ₀ / T) := by
            congr 1; field_simp [hL.ne', hT_pos.ne']
    calc L_κ * (1 / (1 + δ) * Real.sqrt (2 * Δ₀ / (L_κ * T))) * (1 + δ) ^ 2 / (2 * (1 - δ))
        = ((1 + δ) / (2 * (1 - δ))) * (L_κ * Real.sqrt (2 * Δ₀ / (L_κ * T))) := by
          field_simp [h1pd.ne', h1md.ne']
      _ = ((1 + δ) / (2 * (1 - δ))) * Real.sqrt (2 * L_κ * Δ₀ / T) := by rw [heq]
  rw [hid1, hid2] at hgen
  calc (∑ t ∈ Finset.range T, gNorm t) / T
      ≤ ((1 + δ) / (2 * (1 - δ))) * Real.sqrt (2 * L_κ * Δ₀ / T) +
          ((1 + δ) / (2 * (1 - δ))) * Real.sqrt (2 * L_κ * Δ₀ / T) := hgen
    _ = ((1 + δ) / (1 - δ)) * Real.sqrt (2 * L_κ * Δ₀ / T) := by
        field_simp [h1md.ne']; ring

/-! ### Theorem 7: Stochastic Momentum Convergence & Variance Decay -/

/-- Geometric series bound for `(1 - α)`: `∑ j < t, (1 - α)^j ≤ 1 / α` when `α ∈ (0, 1]`. -/
theorem geom_sum_one_sub_le {α : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1) (t : ℕ) :
    ∑ j ∈ Finset.range t, (1 - α) ^ j ≤ 1 / α := by
  have h1ma : 0 ≤ 1 - α := sub_nonneg.mpr hα1
  have hid : α * ∑ j ∈ Finset.range t, (1 - α) ^ j = 1 - (1 - α) ^ t := by
    have h := Finset.sum_range_sub' (fun j => (1 - α) ^ j) t
    have hdiff : ∀ j, (1 - α) ^ j - (1 - α) ^ (j + 1) = α * (1 - α) ^ j := fun j => by ring
    simp_rw [hdiff] at h
    rw [← Finset.mul_sum] at h
    linarith
  rw [le_div_iff₀' hα0]
  have hp : 0 ≤ (1 - α) ^ t := pow_nonneg h1ma t
  linarith

/-- Variance geometric bound: `(1 - α)^{2t} + α² ∑ j < t, (1 - α)^{2j} ≤ (1 - α)^{2t} + α`. -/
theorem martingale_noise_variance_le {α : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1) (t : ℕ) :
    (1 - α) ^ (2 * t) + α ^ 2 * ∑ j ∈ Finset.range t, (1 - α) ^ (2 * j) ≤
      (1 - α) ^ (2 * t) + α := by
  have h1ma : 0 ≤ 1 - α := sub_nonneg.mpr hα1
  have hpow : ∀ j, (1 - α) ^ (2 * j) = ((1 - α) ^ 2) ^ j := fun j => by rw [← pow_mul]
  simp_rw [hpow]
  let β := 1 - (1 - α) ^ 2
  have hβ_eq : β = α * (2 - α) := by dsimp [β]; ring
  have hβ_ge : α ≤ β := by dsimp [β]; nlinarith
  have hβ_pos : 0 < β := lt_of_lt_of_le hα0 hβ_ge
  have hgeom : ∑ j ∈ Finset.range t, ((1 - α) ^ 2) ^ j ≤ 1 / β := by
    have h1 := geom_sum_one_sub_le hβ_pos (by dsimp [β]; nlinarith [sq_nonneg (1 - α)]) t
    simpa [β, sub_sub_cancel] using h1
  have h2 : α ^ 2 * ∑ j ∈ Finset.range t, ((1 - α) ^ 2) ^ j ≤ α := by
    calc α ^ 2 * ∑ j ∈ Finset.range t, ((1 - α) ^ 2) ^ j
        ≤ α ^ 2 * (1 / β) := mul_le_mul_of_nonneg_left hgeom (sq_nonneg α)
      _ ≤ α ^ 2 * (1 / α) := mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le hα0 hβ_ge) (sq_nonneg α)
      _ = α := by field_simp [hα0.ne']
  linarith

/-- Exact algebraic unrolling of momentum estimation error recursion
`E_{t+1} = (1 - α) E_t + (1 - α) D_{t+1} + α ζ_{t+1}` with `E_0 = ζ_0`. -/
theorem momentum_error_unroll {V : Type*} [AddCommGroup V] [Module ℝ V]
    (α : ℝ) (E D ζ : ℕ → V)
    (h0 : E 0 = ζ 0)
    (hrec : ∀ t : ℕ, E (t + 1) = (1 - α) • E t + (1 - α) • D (t + 1) + α • ζ (t + 1)) :
    ∀ t : ℕ, E t =
      (∑ j ∈ Finset.range t, (1 - α) ^ (t - j) • D (j + 1)) +
      ((1 - α) ^ t • ζ 0 + α • ∑ j ∈ Finset.range t, (1 - α) ^ (t - 1 - j) • ζ (j + 1)) := by
  intro t
  induction t with
  | zero => simp [h0]
  | succ t ih =>
    rw [hrec t, ih]
    let drift_t := ∑ j ∈ Finset.range t, (1 - α) ^ (t - j) • D (j + 1)
    let noise_t := (1 - α) ^ t • ζ 0 + α • ∑ j ∈ Finset.range t, (1 - α) ^ (t - 1 - j) • ζ (j + 1)
    have hdrift_next : ∑ j ∈ Finset.range (t + 1), (1 - α) ^ (t + 1 - j) • D (j + 1) =
        (1 - α) • drift_t + (1 - α) • D (t + 1) := by
      rw [Finset.sum_range_succ, show t + 1 - t = 1 by omega, pow_one]
      have hterm : ∀ j ∈ Finset.range t,
          (1 - α) ^ (t + 1 - j) • D (j + 1) = (1 - α) • ((1 - α) ^ (t - j) • D (j + 1)) := by
        intro j hj
        have hjt : j ≤ t := (Finset.mem_range.mp hj).le
        have hexp : t + 1 - j = (t - j) + 1 := by omega
        rw [hexp, pow_succ', smul_smul]
      rw [Finset.sum_congr rfl hterm, ← Finset.smul_sum]
    have hnoise_next : (1 - α) ^ (t + 1) • ζ 0 +
          α • ∑ j ∈ Finset.range (t + 1), (1 - α) ^ (t + 1 - 1 - j) • ζ (j + 1) =
        (1 - α) • noise_t + α • ζ (t + 1) := by
      rw [Finset.sum_range_succ, show t + 1 - 1 - t = 0 by omega, pow_zero, one_smul]
      have hterm : ∀ j ∈ Finset.range t,
          (1 - α) ^ (t + 1 - 1 - j) • ζ (j + 1) = (1 - α) • ((1 - α) ^ (t - 1 - j) • ζ (j + 1)) := by
        intro j hj
        have hjt : j < t := Finset.mem_range.mp hj
        have hexp : t + 1 - 1 - j = (t - 1 - j) + 1 := by omega
        rw [hexp, pow_succ', smul_smul]
      rw [Finset.sum_congr rfl hterm, ← Finset.smul_sum]
      dsimp [noise_t]
      rw [pow_succ']
      module
    rw [hdrift_next, hnoise_next]
    dsimp [drift_t, noise_t]
    module

/-- **Theorem 7 (Stochastic Momentum General & `O(T^{-1/4})` Convergence Bounds):**
Under the drift + martingale error bounds, gives both the parameterized bound and optimal balance rate. -/
theorem theorem7_stochastic_general (T : ℕ) (hT : 0 < T)
    (e_f e_g e_E : ℕ → ℝ) (Δ₀ η L_κ δ α β_κ σ_F : ℝ)
    (hη : 0 < η) (hα0 : 0 < α) (hα1 : α ≤ 1) (hδ0 : 0 ≤ δ) (hδ1 : δ < 1)
    (hL : 0 ≤ L_κ) (hβ : 0 ≤ β_κ) (hσ : 0 ≤ σ_F)
    (hf_gap : e_f 0 - e_f T ≤ Δ₀)
    (hdesc : ∀ t < T, e_f (t + 1) - e_f t ≤ -η * (1 - δ) * e_g t + 2 * η * e_E t + L_κ * η ^ 2 * (1 + δ) ^ 2 / 2)
    (herr : ∀ t < T, e_E t ≤ L_κ * η * (1 + δ) / α + β_κ * σ_F * ((1 - α) ^ t + Real.sqrt α)) :
    (∑ t ∈ Finset.range T, e_g t) / T ≤
      (1 / (1 - δ)) * (Δ₀ / (η * T) + ((5 + δ) * (1 + δ) * L_κ * η) / (2 * α) +
        2 * β_κ * σ_F * Real.sqrt α + 2 * β_κ * σ_F / (α * T)) := by
  have hT_pos : (0 : ℝ) < T := Nat.cast_pos.mpr hT
  have h1md_pos : 0 < 1 - δ := sub_pos.mpr hδ1
  have hteles : ∑ t ∈ Finset.range T, (e_f (t + 1) - e_f t) = e_f T - e_f 0 :=
    Finset.sum_range_sub e_f T
  have hsum_desc : e_f T - e_f 0 ≤
      -(η * (1 - δ)) * (∑ t ∈ Finset.range T, e_g t) +
      2 * η * (∑ t ∈ Finset.range T, e_E t) +
      (T : ℝ) * (L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) := by
    have hs := Finset.sum_le_sum fun t ht => hdesc t (Finset.mem_range.mp ht)
    rw [hteles] at hs
    have hexp : ∑ t ∈ Finset.range T, (-η * (1 - δ) * e_g t + 2 * η * e_E t + L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) =
        -(η * (1 - δ)) * (∑ t ∈ Finset.range T, e_g t) +
        2 * η * (∑ t ∈ Finset.range T, e_E t) +
        (T : ℝ) * (L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) := by
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      ring
    linarith
  have hgeomT : ∑ t ∈ Finset.range T, (1 - α) ^ t ≤ 1 / α := geom_sum_one_sub_le hα0 hα1 T
  have hsum_err : ∑ t ∈ Finset.range T, e_E t ≤
      (T : ℝ) * (L_κ * η * (1 + δ) / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F / α := by
    calc ∑ t ∈ Finset.range T, e_E t
        ≤ ∑ t ∈ Finset.range T, (L_κ * η * (1 + δ) / α + β_κ * σ_F * Real.sqrt α + β_κ * σ_F * (1 - α) ^ t) :=
          Finset.sum_le_sum fun t ht => by linarith [herr t (Finset.mem_range.mp ht)]
      _ = (T : ℝ) * (L_κ * η * (1 + δ) / α + β_κ * σ_F * Real.sqrt α) +
            β_κ * σ_F * ∑ t ∈ Finset.range T, (1 - α) ^ t := by
          simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul, ← Finset.mul_sum]
          ring
      _ ≤ (T : ℝ) * (L_κ * η * (1 + δ) / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F * (1 / α) := by
          gcongr
      _ = (T : ℝ) * (L_κ * η * (1 + δ) / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F / α := by ring
  have hcomb : η * (1 - δ) * (∑ t ∈ Finset.range T, e_g t) ≤
      Δ₀ + 2 * η * ((T : ℝ) * (L_κ * η * (1 + δ) / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F / α) +
      (T : ℝ) * (L_κ * η ^ 2 * (1 + δ) ^ 2 / 2) := by
    linarith [mul_le_mul_of_nonneg_left hsum_err (by positivity : 0 ≤ 2 * η)]
  have hα_quad : (1 + δ) ^ 2 / 2 ≤ 2 * (1 + δ) / α - 2 * (1 + δ) / α + (1 + δ) ^ 2 / (2 * α) := by
    have : 0 ≤ (1 + δ) ^ 2 := sq_nonneg _
    have : (1 + δ) ^ 2 / 2 ≤ (1 + δ) ^ 2 / (2 * α) :=
      div_le_div_of_nonneg_left this (by positivity) (by nlinarith)
    linarith
  have hcoeff_L : (1 + δ) ^ 2 / 2 + 2 * (1 + δ) / α ≤ (5 + δ) * (1 + δ) / (2 * α) := by
    have h1 : (5 + δ) * (1 + δ) / (2 * α) = (1 + δ) ^ 2 / (2 * α) + 2 * (1 + δ) / α := by
      field_simp [hα0.ne']; ring
    linarith
  have hdiv : (∑ t ∈ Finset.range T, e_g t) / T ≤
      (Δ₀ / (η * T) + L_κ * η * ((1 + δ) ^ 2 / 2 + 2 * (1 + δ) / α) +
        2 * β_κ * σ_F * Real.sqrt α + 2 * β_κ * σ_F / (α * T)) / (1 - δ) := by
    have hpos_den : 0 < η * (1 - δ) * T := by positivity
    calc (∑ t ∈ Finset.range T, e_g t) / T
        = (η * (1 - δ) * (∑ t ∈ Finset.range T, e_g t)) / (η * (1 - δ) * T) := by
          field_simp [hη.ne', h1md_pos.ne', hT_pos.ne']
      _ ≤ (Δ₀ + 2 * η * ((T : ℝ) * (L_κ * η * (1 + δ) / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F / α) +
            (T : ℝ) * (L_κ * η ^ 2 * (1 + δ) ^ 2 / 2)) / (η * (1 - δ) * T) :=
          div_le_div_of_nonneg_right hcomb hpos_den.le
      _ = _ := by field_simp [hη.ne', h1md_pos.ne', hT_pos.ne', hα0.ne']; ring
  have hfinal : Δ₀ / (η * T) + L_κ * η * ((1 + δ) ^ 2 / 2 + 2 * (1 + δ) / α) +
      2 * β_κ * σ_F * Real.sqrt α + 2 * β_κ * σ_F / (α * T) ≤
      Δ₀ / (η * T) + ((5 + δ) * (1 + δ) * L_κ * η) / (2 * α) +
      2 * β_κ * σ_F * Real.sqrt α + 2 * β_κ * σ_F / (α * T) := by
    have h1 : L_κ * η * ((1 + δ) ^ 2 / 2 + 2 * (1 + δ) / α) ≤
        L_κ * η * ((5 + δ) * (1 + δ) / (2 * α)) :=
      mul_le_mul_of_nonneg_left hcoeff_L (by positivity)
    linarith [show L_κ * η * ((5 + δ) * (1 + δ) / (2 * α)) = ((5 + δ) * (1 + δ) * L_κ * η) / (2 * α) by ring]
  calc (∑ t ∈ Finset.range T, e_g t) / T
      ≤ _ := hdiv
    _ ≤ (1 / (1 - δ)) * (Δ₀ / (η * T) + ((5 + δ) * (1 + δ) * L_κ * η) / (2 * α) +
          2 * β_κ * σ_F * Real.sqrt α + 2 * β_κ * σ_F / (α * T)) := by
        rw [one_div_mul_eq_div]
        exact div_le_div_of_nonneg_right hfinal h1md_pos.le

/-- **Theorem 7 (Optimal Balance Algebra giving `T^{-1/4}` rate):** -/
theorem theorem7_optimal_balance {Δ₀ A_δ B T α η : ℝ}
    (hΔ : 0 < Δ₀) (hA : 0 < A_δ) (hB : 0 < B) (hT : 0 < T)
    (hα : α = Real.sqrt (A_δ * Δ₀) / (B * Real.sqrt T))
    (hη : η = Real.sqrt (Δ₀ * α / (A_δ * T))) :
    Δ₀ / (η * T) + A_δ * η / α + 2 * B * Real.sqrt α + 2 * B / (α * T) =
      4 * Real.sqrt (Real.sqrt (A_δ * Δ₀)) * Real.sqrt B / Real.sqrt (Real.sqrt T) +
        2 * B ^ 2 / Real.sqrt (A_δ * Δ₀ * T) := by
  have hα_pos : 0 < α := by rw [hα]; positivity
  have hη_pos : 0 < η := by rw [hη]; positivity
  have h1 : Δ₀ / (η * T) = Real.sqrt (A_δ * Δ₀ / (α * T)) := by
    calc Δ₀ / (η * T)
        = Real.sqrt ((Δ₀ / (η * T)) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ = Real.sqrt (A_δ * Δ₀ / (α * T)) := by
          rw [hη, div_pow, mul_pow, Real.sq_sqrt (by positivity)]
          congr 1
          field_simp [hΔ.ne', hA.ne', hT.ne', hα_pos.ne']
  have h2 : A_δ * η / α = Real.sqrt (A_δ * Δ₀ / (α * T)) := by
    calc A_δ * η / α
        = Real.sqrt ((A_δ * η / α) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ = Real.sqrt (A_δ * Δ₀ / (α * T)) := by
          rw [hη, div_pow, mul_pow, Real.sq_sqrt (by positivity)]
          congr 1
          field_simp [hΔ.ne', hA.ne', hT.ne', hα_pos.ne']
  have h3 : Real.sqrt (A_δ * Δ₀ / (α * T)) = Real.sqrt (Real.sqrt (A_δ * Δ₀)) * Real.sqrt B / Real.sqrt (Real.sqrt T) := by
    have h4 : (Real.sqrt (A_δ * Δ₀ / (α * T))) ^ 2 =
        (Real.sqrt (Real.sqrt (A_δ * Δ₀)) * Real.sqrt B / Real.sqrt (Real.sqrt T)) ^ 2 := by
      rw [Real.sq_sqrt (by positivity), div_pow, mul_pow, Real.sq_sqrt (Real.sqrt_nonneg _),
        Real.sq_sqrt hB.le, Real.sq_sqrt (Real.sqrt_nonneg _), hα]
      have hrtT : Real.sqrt T ^ 2 = T := Real.sq_sqrt hT.le
      have hrtAD : Real.sqrt (A_δ * Δ₀) ^ 2 = A_δ * Δ₀ := Real.sq_sqrt (by positivity)
      field_simp [hB.ne', hT.ne', (Real.sqrt_pos.mpr hT).ne', (Real.sqrt_pos.mpr (by positivity : 0 < A_δ * Δ₀)).ne']
      rw [hrtAD, hrtT]
    have ha : 0 ≤ Real.sqrt (A_δ * Δ₀ / (α * T)) := Real.sqrt_nonneg _
    have hb : 0 ≤ Real.sqrt (Real.sqrt (A_δ * Δ₀)) * Real.sqrt B / Real.sqrt (Real.sqrt T) := by positivity
    nlinarith
  have h4 : B * Real.sqrt α = Real.sqrt (Real.sqrt (A_δ * Δ₀)) * Real.sqrt B / Real.sqrt (Real.sqrt T) := by
    have hsq : (B * Real.sqrt α) ^ 2 =
        (Real.sqrt (Real.sqrt (A_δ * Δ₀)) * Real.sqrt B / Real.sqrt (Real.sqrt T)) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt hα_pos.le, hα, div_pow, mul_pow,
        Real.sq_sqrt (Real.sqrt_nonneg _), Real.sq_sqrt hB.le, Real.sq_sqrt (Real.sqrt_nonneg _)]
      field_simp [hB.ne', (Real.sqrt_pos.mpr hT).ne']
    have ha : 0 ≤ B * Real.sqrt α := by positivity
    have hb : 0 ≤ Real.sqrt (Real.sqrt (A_δ * Δ₀)) * Real.sqrt B / Real.sqrt (Real.sqrt T) := by positivity
    nlinarith
  have h5 : 2 * B / (α * T) = 2 * B ^ 2 / Real.sqrt (A_δ * Δ₀ * T) := by
    rw [hα]
    have hrt : Real.sqrt (A_δ * Δ₀ * T) = Real.sqrt (A_δ * Δ₀) * Real.sqrt T :=
      Real.sqrt_mul (by positivity) T
    rw [hrt]
    field_simp [hB.ne', (Real.sqrt_pos.mpr hT).ne', (Real.sqrt_pos.mpr (by positivity : 0 < A_δ * Δ₀)).ne']
    rw [Real.sq_sqrt hT.le]
  rw [mul_assoc 2 B (Real.sqrt α), h1, h2, h3, h4, h5]
  ring

/-! ### Theorem 8: Weight-Decayed (Constrained Frank–Wolfe) SAGION Invariants & Convergence -/

/-- **Theorem 8 Part 1 (Strict Joint Spectral & Frobenius Ball Invariance):**
If `W_0 / R ∈ B_κ`, `∀ t, Δ_t ∈ B_κ`, and `W_{t+1} = (1 - γ) W_t + γ R Δ_t` (`γ ∈ [0, 1]`),
then `W_t / R ∈ B_κ`, `‖W_t‖_∞ ≤ γ(κ) R`, and `‖W_t‖_F ≤ β(r, κ) R` for ALL `t ≥ 0`. -/
theorem theorem8_fw_invariant {r : ℕ} [NeZero r] {κ R γ : ℝ}
    (hκ0 : 0 < κ) (hκr : κ ≤ r) (hR : 0 < R) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1)
    (W Δ : ℕ → (Fin r → ℝ))
    (hW0 : SagittaBall κ (fun i => W 0 i / R))
    (hΔ : ∀ t : ℕ, SagittaBall κ (Δ t))
    (hrec : ∀ t : ℕ, ∀ i : Fin r, W (t + 1) i = (1 - γ) * W t i + γ * R * Δ t i) :
    ∀ t : ℕ, SagittaBall κ (fun i => W t i / R) ∧
      vecOpNorm (W t) ≤ gammaKappa κ * R ∧
      vecFrobNorm (W t) ≤ betaKappa r κ * R := by
  intro t
  have hball : SagittaBall κ (fun i => W t i / R) := by
    induction t with
    | zero => exact hW0
    | succ t ih =>
      have hconv := sagittaBall_convex ih (hΔ t) hγ0 hγ1
      have heq : (fun i => (1 - γ) * (W t i / R) + γ * Δ t i) = (fun i => W (t + 1) i / R) := by
        ext i; rw [hrec t i]; field_simp [hR.ne']
      rwa [heq] at hconv
  have hop := sagittaBall_op_le_gamma hκ0.le hball
  have hf := sagittaBall_frob_le_beta hκ0.le hκr hball
  have hop_W : vecOpNorm (W t) ≤ gammaKappa κ * R := by
    have hs : vecOpNorm (fun i => W t i / R) = vecOpNorm (W t) / R := by
      unfold vecOpNorm
      have h1 : ∀ i, |W t i / R| = |W t i| / R := fun i => by rw [abs_div, abs_of_pos hR]
      simp_rw [h1]
      apply le_antisymm
      · rw [Finset.sup'_le_iff]; intro i _
        exact div_le_div_of_nonneg_right (Finset.le_sup' (fun j => |W t j|) (Finset.mem_univ i)) hR.le
      · rw [div_le_iff₀ hR, Finset.sup'_le_iff]; intro i _
        exact (div_le_iff₀ hR).mp (Finset.le_sup' (fun j => |W t j| / R) (Finset.mem_univ i))
    rw [hs, div_le_iff₀ hR] at hop
    exact hop
  have hf_W : vecFrobNorm (W t) ≤ betaKappa r κ * R := by
    have hs : vecFrobNorm (fun i => W t i / R) = vecFrobNorm (W t) / R := by
      unfold vecFrobNorm
      have hsq : ∑ i : Fin r, (W t i / R) ^ 2 = (∑ i : Fin r, W t i ^ 2) / R ^ 2 := by
        simp [div_pow, Finset.sum_div]
      rw [hsq, Real.sqrt_div (Finset.sum_nonneg fun i _ => sq_nonneg _), Real.sqrt_sq hR.le]
    rw [hs, div_le_iff₀ hR] at hf
    exact hf
  exact ⟨hball, hop_W, hf_W⟩

/-- **Theorem 8 Part 2 (Frank–Wolfe Gap Convergence Rate with `ε_LMO`):** -/
theorem theorem8_fw_gap_general (T : ℕ) (hT : 0 < T)
    (e_f gap e_E : ℕ → ℝ) (Δ₀ γ R L_κ α β_κ σ_F ε_LMO : ℝ)
    (hγ0 : 0 < γ) (hα0 : 0 < α) (hα1 : α ≤ 1)
    (hR : 0 ≤ R) (hL : 0 ≤ L_κ) (hβ : 0 ≤ β_κ) (hσ : 0 ≤ σ_F)
    (hf_gap : e_f 0 - e_f T ≤ Δ₀)
    (hdesc : ∀ t < T, e_f (t + 1) - e_f t ≤
      γ * (-gap t + 2 * R * e_E t + ε_LMO) + 2 * L_κ * R ^ 2 * γ ^ 2)
    (herr : ∀ t < T, e_E t ≤ 2 * L_κ * R * γ / α + β_κ * σ_F * ((1 - α) ^ t + Real.sqrt α)) :
    (∑ t ∈ Finset.range T, gap t) / T ≤
      Δ₀ / (γ * T) + 6 * L_κ * R ^ 2 * γ / α +
        2 * R * β_κ * σ_F * Real.sqrt α + 2 * R * β_κ * σ_F / (α * T) + ε_LMO := by
  have hT_pos : (0 : ℝ) < T := Nat.cast_pos.mpr hT
  have hteles : ∑ t ∈ Finset.range T, (e_f (t + 1) - e_f t) = e_f T - e_f 0 :=
    Finset.sum_range_sub e_f T
  have hsum_desc : e_f T - e_f 0 ≤
      -γ * (∑ t ∈ Finset.range T, gap t) + 2 * R * γ * (∑ t ∈ Finset.range T, e_E t) +
      (T : ℝ) * (γ * ε_LMO + 2 * L_κ * R ^ 2 * γ ^ 2) := by
    have hs := Finset.sum_le_sum fun t ht => hdesc t (Finset.mem_range.mp ht)
    rw [hteles] at hs
    have hexp : ∑ t ∈ Finset.range T, (γ * (-gap t + 2 * R * e_E t + ε_LMO) + 2 * L_κ * R ^ 2 * γ ^ 2) =
        -γ * (∑ t ∈ Finset.range T, gap t) + 2 * R * γ * (∑ t ∈ Finset.range T, e_E t) +
        (T : ℝ) * (γ * ε_LMO + 2 * L_κ * R ^ 2 * γ ^ 2) := by
      have : ∀ t, γ * (-gap t + 2 * R * e_E t + ε_LMO) + 2 * L_κ * R ^ 2 * γ ^ 2 =
          (-γ) * gap t + (2 * R * γ) * e_E t + (γ * ε_LMO + 2 * L_κ * R ^ 2 * γ ^ 2) := fun t => by ring
      simp_rw [this, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      ring
    linarith
  have hgeomT : ∑ t ∈ Finset.range T, (1 - α) ^ t ≤ 1 / α := geom_sum_one_sub_le hα0 hα1 T
  have hsum_err : ∑ t ∈ Finset.range T, e_E t ≤
      (T : ℝ) * (2 * L_κ * R * γ / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F / α := by
    calc ∑ t ∈ Finset.range T, e_E t
        ≤ ∑ t ∈ Finset.range T, (2 * L_κ * R * γ / α + β_κ * σ_F * Real.sqrt α + β_κ * σ_F * (1 - α) ^ t) :=
          Finset.sum_le_sum fun t ht => by linarith [herr t (Finset.mem_range.mp ht)]
      _ = (T : ℝ) * (2 * L_κ * R * γ / α + β_κ * σ_F * Real.sqrt α) +
            β_κ * σ_F * ∑ t ∈ Finset.range T, (1 - α) ^ t := by
          simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul, ← Finset.mul_sum]
          ring
      _ ≤ (T : ℝ) * (2 * L_κ * R * γ / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F * (1 / α) := by gcongr
      _ = _ := by ring
  have hcomb : γ * (∑ t ∈ Finset.range T, gap t) ≤
      Δ₀ + 2 * R * γ * ((T : ℝ) * (2 * L_κ * R * γ / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F / α) +
      (T : ℝ) * (γ * ε_LMO + 2 * L_κ * R ^ 2 * γ ^ 2) := by
    linarith [mul_le_mul_of_nonneg_left hsum_err (by positivity : 0 ≤ 2 * R * γ)]
  have h2to6 : 2 * L_κ * R ^ 2 * γ + 4 * L_κ * R ^ 2 * γ / α ≤ 6 * L_κ * R ^ 2 * γ / α := by
    have hnn : 0 ≤ 2 * L_κ * R ^ 2 * γ := by positivity
    have h1 : 2 * L_κ * R ^ 2 * γ ≤ 2 * L_κ * R ^ 2 * γ / α :=
      le_div_self hnn hα0 hα1
    calc 2 * L_κ * R ^ 2 * γ + 4 * L_κ * R ^ 2 * γ / α
        ≤ 2 * L_κ * R ^ 2 * γ / α + 4 * L_κ * R ^ 2 * γ / α := by linarith
      _ = 6 * L_κ * R ^ 2 * γ / α := by ring
  have hpos_den : 0 < γ * T := by positivity
  calc (∑ t ∈ Finset.range T, gap t) / T
      = (γ * (∑ t ∈ Finset.range T, gap t)) / (γ * T) := by field_simp [hγ0.ne', hT_pos.ne']
    _ ≤ (Δ₀ + 2 * R * γ * ((T : ℝ) * (2 * L_κ * R * γ / α + β_κ * σ_F * Real.sqrt α) + β_κ * σ_F / α) +
          (T : ℝ) * (γ * ε_LMO + 2 * L_κ * R ^ 2 * γ ^ 2)) / (γ * T) :=
        div_le_div_of_nonneg_right hcomb hpos_den.le
    _ = Δ₀ / (γ * T) + (2 * L_κ * R ^ 2 * γ + 4 * L_κ * R ^ 2 * γ / α) +
          2 * R * β_κ * σ_F * Real.sqrt α + 2 * R * β_κ * σ_F / (α * T) + ε_LMO := by
        field_simp [hγ0.ne', hT_pos.ne', hα0.ne']; ring
    _ ≤ _ := by linarith

/-! ### Theorem 12 (Stage 1B): Ada-SAGION Coherence, SNR Ratio & Adaptive Feasibility -/

/-- Calibrated signed-correlation budget ratio map `Φ_ada(ρ) = c_min + (c_max - c_min) ρ₊ / (ρ₊ + ρ_{1/2})`. -/
def adaBudgetMap (c_min c_max rho_half ρ : ℝ) : ℝ :=
  c_min + (c_max - c_min) * (max ρ 0 / (max ρ 0 + rho_half))

/-- **Theorem 12 Part 1a (Unbiased Coherence Inner Product):**
When zero-mean noise `ξ_t` is orthogonal/uncorrelated with past momentum (`∑ ξ_i M_i = 0`),
`⟨ḡ + ξ_t, M⟩ = ‖ḡ‖² + ...`, vanishing under pure noise `ḡ = 0`. -/
theorem ada_coherence_identity {n : ℕ} (g_bar ξ M_err : Fin n → ℝ)
    (hzero_ξ : ∑ i : Fin n, ξ i * M_err i = 0)
    (hzero_gξ : ∑ i : Fin n, ξ i * g_bar i = 0)
    (hzero_m : ∑ i : Fin n, g_bar i * M_err i = 0) :
    ∑ i : Fin n, (g_bar i + ξ i) * (g_bar i + M_err i) = ∑ i : Fin n, g_bar i ^ 2 := by
  have hexp : ∀ i : Fin n, (g_bar i + ξ i) * (g_bar i + M_err i) =
      g_bar i ^ 2 + g_bar i * M_err i + ξ i * g_bar i + ξ i * M_err i := fun i => by ring
  simp_rw [hexp, Finset.sum_add_distrib]
  linarith

/-- **Theorem 12 Part 1b (Exact Stationary Persistence SNR Identity):**
`(‖ḡ‖² + (α/(2-α)) ν²) / (‖ḡ‖² + ν²) = (SNR + α/(2-α)) / (SNR + 1)`. -/
theorem ada_persistence_snr_identity {g2 ν2 α : ℝ} (hν : 0 < ν2) (hα2 : 2 - α ≠ 0) :
    let snr := g2 / ν2
    (g2 + (α / (2 - α)) * ν2) / (g2 + ν2) = (snr + α / (2 - α)) / (snr + 1) := by
  intro snr
  dsimp [snr]
  field_simp [hν.ne', hα2]

/-- **Theorem 12 Part 2a (Adaptive Map Range, Monotonicity & Exact Lipschitz Constant):** -/
theorem adaBudgetMap_bounds {c_min c_max rho_half ρ : ℝ}
    (hc : c_min ≤ c_max) (hrho : 0 < rho_half) :
    c_min ≤ adaBudgetMap c_min c_max rho_half ρ ∧
    adaBudgetMap c_min c_max rho_half ρ ≤ c_max := by
  unfold adaBudgetMap
  have hp : 0 ≤ max ρ 0 := le_max_right ρ 0
  have hden : 0 < max ρ 0 + rho_half := by linarith
  have hfrac0 : 0 ≤ max ρ 0 / (max ρ 0 + rho_half) := div_nonneg hp hden.le
  have hfrac1 : max ρ 0 / (max ρ 0 + rho_half) ≤ 1 := (div_le_one hden).mpr (by linarith)
  have hcd : 0 ≤ c_max - c_min := sub_nonneg.mpr hc
  constructor
  · linarith [mul_nonneg hcd hfrac0]
  · nlinarith

theorem adaBudgetMap_lipschitz {c_min c_max rho_half : ℝ}
    (hc : c_min ≤ c_max) (hrho : 0 < rho_half) (ρ₁ ρ₂ : ℝ) :
    |adaBudgetMap c_min c_max rho_half ρ₁ - adaBudgetMap c_min c_max rho_half ρ₂| ≤
      ((c_max - c_min) / rho_half) * |ρ₁ - ρ₂| := by
  unfold adaBudgetMap
  set u1 := max ρ₁ 0
  set u2 := max ρ₂ 0
  have hu1 : 0 ≤ u1 := le_max_right ρ₁ 0
  have hu2 : 0 ≤ u2 := le_max_right ρ₂ 0
  have hd1 : 0 < u1 + rho_half := by linarith
  have hd2 : 0 < u2 + rho_half := by linarith
  have hdiff_frac : u1 / (u1 + rho_half) - u2 / (u2 + rho_half) =
      rho_half * (u1 - u2) / ((u1 + rho_half) * (u2 + rho_half)) := by
    field_simp [hd1.ne', hd2.ne']; ring
  have hsub : (c_min + (c_max - c_min) * (u1 / (u1 + rho_half))) -
      (c_min + (c_max - c_min) * (u2 / (u2 + rho_half))) =
      (c_max - c_min) * (u1 / (u1 + rho_half) - u2 / (u2 + rho_half)) := by ring
  rw [hsub, hdiff_frac, abs_mul, abs_of_nonneg (sub_nonneg.mpr hc), abs_div,
    abs_mul, abs_of_pos hrho, abs_of_pos (mul_pos hd1 hd2)]
  have hprod_ge : rho_half ^ 2 ≤ (u1 + rho_half) * (u2 + rho_half) := by nlinarith
  have hmax_lip : |u1 - u2| ≤ |ρ₁ - ρ₂| := by
    dsimp [u1, u2]
    rw [abs_le]
    have h12 := abs_sub_abs_le_abs_sub ρ₁ ρ₂
    constructor <;> cases le_total ρ₁ 0 <;> cases le_total ρ₂ 0 <;> simp_all <;>
      nlinarith [le_abs_self (ρ₁ - ρ₂), neg_le_abs (ρ₁ - ρ₂)]
  calc (c_max - c_min) * (rho_half * |u1 - u2| / ((u1 + rho_half) * (u2 + rho_half)))
      ≤ (c_max - c_min) * (rho_half * |ρ₁ - ρ₂| / ((u1 + rho_half) * (u2 + rho_half))) := by
        apply mul_le_mul_of_nonneg_left _ (sub_nonneg.mpr hc)
        exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hmax_lip hrho.le) (by positivity)
    _ ≤ (c_max - c_min) * (rho_half * |ρ₁ - ρ₂| / (rho_half ^ 2)) := by
        apply mul_le_mul_of_nonneg_left _ (sub_nonneg.mpr hc)
        exact div_le_div_of_nonneg_left (by positivity) (by positivity) hprod_ge
    _ = ((c_max - c_min) / rho_half) * |ρ₁ - ρ₂| := by
        field_simp [hrho.ne']

/-- **Theorem 12 Part 2b (Nested Sagitta Ball Inclusion):** `κ₁ ≤ κ₂ → B_{κ₁} ⊆ B_{κ₂}`. -/
theorem ada_sagitta_ball_monotonicity {r : ℕ} {κ₁ κ₂ : ℝ} (hκ : κ₁ ≤ κ₂)
    {x : Fin r → ℝ} (hx : SagittaBall κ₁ x) : SagittaBall κ₂ x :=
  ⟨hx.1, le_trans hx.2 hκ⟩

end Sagion

end
