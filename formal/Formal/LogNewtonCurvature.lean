import Formal.SagittaPotential
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic

/-!
# Universal Relative Curvature Bound and Dimension-Free Quadratic Convergence (Theorem 5)

This module formalizes **Theorem 5**:
* `logThetaC σ θ := 1 / √(1 + σ² exp(-2θ))` and `logBudgetG σ κ θ := (∑ i, (1 - logThetaC (σ i) θ)) - κ`.
* Exact `HasDerivAt` formulas for `g'(θ)` and `g''(θ)`.
* **Part 1 (`theorem5_universal_curvature_bound`)**: `|g''(θ)| ≤ 2 |g'(θ)|` universally.
* **Part 2 (`theorem5_quadratic_integral_bound`, `theorem5_basin_062`, `theorem5_quadratic_04`)**:
  Exact integral contraction `|θ_next - θ*| ≤ (exp(2 e) - 1 - 2 e) / 2`, strict contraction
  on `e ∈ (0, 0.62]`, and `≤ 1.35 e²` on `[0, 0.4]`.
-/

noncomputable section

open scoped BigOperators

namespace Sagion

/-- `c_i(θ) = (1 + σ² e^{-2θ})^{-1/2} ∈ (0, 1]`. -/
def logThetaC (σ θ : ℝ) : ℝ :=
  1 / Real.sqrt (1 + σ ^ 2 * Real.exp (-2 * θ))

/-- Log-space budget residual `g(θ) = Φ_σ(e^θ) - κ = ∑ i, (1 - c_i(θ)) - κ`. -/
def logBudgetG {r : ℕ} (σ : Fin r → ℝ) (κ θ : ℝ) : ℝ :=
  (∑ i : Fin r, (1 - logThetaC (σ i) θ)) - κ

/-- First derivative `g'(θ) = -∑ c_i(θ)(1 - c_i(θ)²)`. -/
def logBudgetG' {r : ℕ} (σ : Fin r → ℝ) (θ : ℝ) : ℝ :=
  -∑ i : Fin r, logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2)

/-- Second derivative `g''(θ) = -∑ (1 - 3 c_i(θ)²) c_i(θ)(1 - c_i(θ)²)`. -/
def logBudgetG'' {r : ℕ} (σ : Fin r → ℝ) (θ : ℝ) : ℝ :=
  -∑ i : Fin r, (1 - 3 * logThetaC (σ i) θ ^ 2) * logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2)

lemma logThetaC_pos (σ θ : ℝ) : 0 < logThetaC σ θ := by
  unfold logThetaC
  have h1 : 0 < 1 + σ ^ 2 * Real.exp (-2 * θ) := by positivity
  exact div_pos zero_lt_one (Real.sqrt_pos.mpr h1)

lemma logThetaC_le_one (σ θ : ℝ) : logThetaC σ θ ≤ 1 := by
  unfold logThetaC
  have h1pos : 0 < 1 + σ ^ 2 * Real.exp (-2 * θ) := by positivity
  have h1le : 1 ≤ 1 + σ ^ 2 * Real.exp (-2 * θ) := by
    linarith [mul_nonneg (sq_nonneg σ) (Real.exp_pos (-2 * θ)).le]
  have hge : 1 ≤ Real.sqrt (1 + σ ^ 2 * Real.exp (-2 * θ)) := by
    calc (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
      _ ≤ Real.sqrt (1 + σ ^ 2 * Real.exp (-2 * θ)) := Real.sqrt_le_sqrt h1le
  exact (div_le_one (Real.sqrt_pos.mpr h1pos)).mpr hge

lemma logThetaC_sq (σ θ : ℝ) :
    logThetaC σ θ ^ 2 = 1 / (1 + σ ^ 2 * Real.exp (-2 * θ)) := by
  unfold logThetaC
  rw [div_pow, one_pow, Real.sq_sqrt (by positivity)]

lemma one_sub_logThetaC_sq_nonneg (σ θ : ℝ) : 0 ≤ 1 - logThetaC σ θ ^ 2 := by
  have h0 := logThetaC_pos σ θ
  have h1 := logThetaC_le_one σ θ
  nlinarith

lemma one_sub_logThetaC_sq_eq (σ θ : ℝ) :
    1 - logThetaC σ θ ^ 2 = σ ^ 2 * Real.exp (-2 * θ) / (1 + σ ^ 2 * Real.exp (-2 * θ)) := by
  rw [logThetaC_sq]
  have hpos : 0 < 1 + σ ^ 2 * Real.exp (-2 * θ) := by positivity
  field_simp [hpos.ne']
  ring

lemma hasDerivAt_logThetaC (σ θ : ℝ) :
    HasDerivAt (fun x => logThetaC σ x) (logThetaC σ θ * (1 - logThetaC σ θ ^ 2)) θ := by
  let f : ℝ → ℝ := fun x => 1 + σ ^ 2 * Real.exp (-2 * x)
  have hf_pos : ∀ x, 0 < f x := fun x => by dsimp [f]; positivity
  have hf_deriv : HasDerivAt f (-2 * σ ^ 2 * Real.exp (-2 * θ)) θ := by
    have he : HasDerivAt (fun x : ℝ => -2 * x) (-2) θ := by
      simpa using (hasDerivAt_id θ).const_mul (-2 : ℝ)
    have hexp : HasDerivAt (fun x => Real.exp (-2 * x)) (Real.exp (-2 * θ) * (-2)) θ := he.exp
    have hmul : HasDerivAt (fun x => σ ^ 2 * Real.exp (-2 * x))
        (σ ^ 2 * (Real.exp (-2 * θ) * (-2))) θ := hexp.const_mul (σ ^ 2)
    have hadd := (hasDerivAt_const θ (1 : ℝ)).fun_add hmul
    convert hadd using 1
    ring
  have hsqrt : HasDerivAt (fun x => Real.sqrt (f x))
      ((-2 * σ ^ 2 * Real.exp (-2 * θ)) / (2 * Real.sqrt (f θ))) θ :=
    hf_deriv.sqrt (hf_pos θ).ne'
  have hinv : HasDerivAt (fun x => (Real.sqrt (f x))⁻¹)
      (-((-2 * σ ^ 2 * Real.exp (-2 * θ)) / (2 * Real.sqrt (f θ))) / (Real.sqrt (f θ)) ^ 2) θ :=
    hsqrt.inv (Real.sqrt_pos.mpr (hf_pos θ)).ne'
  have heq : (fun x => logThetaC σ x) = fun x => (Real.sqrt (f x))⁻¹ := by
    ext x; unfold logThetaC; simp [f, one_div]
  rw [heq]
  convert hinv using 1
  rw [one_sub_logThetaC_sq_eq]
  unfold logThetaC
  have hfsq : Real.sqrt (f θ) ^ 2 = f θ := Real.sq_sqrt (hf_pos θ).le
  have hrt2 : Real.sqrt (f θ) ≠ 0 := (Real.sqrt_pos.mpr (hf_pos θ)).ne'
  change 1 / Real.sqrt (f θ) * (σ ^ 2 * Real.exp (-2 * θ) / f θ) = _
  field_simp [hrt2, (hf_pos θ).ne']
  rw [hfsq]
  ring

theorem hasDerivAt_logBudgetG {r : ℕ} (σ : Fin r → ℝ) (κ θ : ℝ) :
    HasDerivAt (logBudgetG σ κ) (logBudgetG' σ θ) θ := by
  unfold logBudgetG logBudgetG'
  have hterm : ∀ i ∈ (Finset.univ : Finset (Fin r)),
      HasDerivAt (fun x => 1 - logThetaC (σ i) x)
        (-(logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2))) θ := fun i _ => by
    have hsub := (hasDerivAt_const θ (1 : ℝ)).fun_sub (hasDerivAt_logThetaC (σ i) θ)
    simpa using hsub
  have hsum := HasDerivAt.fun_sum hterm
  have hsub := hsum.fun_sub (hasDerivAt_const θ κ)
  convert hsub using 1
  simp [Finset.sum_neg_distrib]

theorem hasDerivAt_logBudgetG' {r : ℕ} (σ : Fin r → ℝ) (θ : ℝ) :
    HasDerivAt (logBudgetG' σ) (logBudgetG'' σ θ) θ := by
  unfold logBudgetG' logBudgetG''
  have hterm : ∀ i ∈ (Finset.univ : Finset (Fin r)),
      HasDerivAt (fun x => logThetaC (σ i) x * (1 - logThetaC (σ i) x ^ 2))
        ((1 - 3 * logThetaC (σ i) θ ^ 2) * logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2)) θ := by
    intro i _
    have hc := hasDerivAt_logThetaC (σ i) θ
    have heq : (fun x => logThetaC (σ i) x * (1 - logThetaC (σ i) x ^ 2)) =
        fun x => logThetaC (σ i) x - logThetaC (σ i) x ^ 3 := by ext x; ring
    have hpow : HasDerivAt (fun x => logThetaC (σ i) x ^ 3)
        ((3 * logThetaC (σ i) θ ^ 2) * (logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2))) θ := by
      have hp := hc.fun_pow 3
      simpa [Nat.cast_ofNat] using hp
    have hdiff := hc.fun_sub hpow
    rw [heq]
    convert hdiff using 1
    ring
  have hsum := (HasDerivAt.fun_sum hterm).fun_neg
  convert hsum using 1

/-- **Theorem 5 Part 1 (Universal Self-Bounded Curvature):** `|g''(θ)| ≤ 2 |g'(θ)|`. -/
theorem theorem5_universal_curvature_bound {r : ℕ} (σ : Fin r → ℝ) (θ : ℝ) :
    |logBudgetG'' σ θ| ≤ 2 * |logBudgetG' σ θ| := by
  have hterm_nn : ∀ i : Fin r, 0 ≤ logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2) := fun i =>
    mul_nonneg (logThetaC_pos (σ i) θ).le (one_sub_logThetaC_sq_nonneg (σ i) θ)
  have hg'_nonpos : logBudgetG' σ θ ≤ 0 := by
    unfold logBudgetG'
    linarith [Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => hterm_nn i]
  have habs_g' : |logBudgetG' σ θ| = ∑ i : Fin r, logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2) := by
    rw [abs_of_nonpos hg'_nonpos]
    unfold logBudgetG'
    ring
  have hcoeff : ∀ i : Fin r, |1 - 3 * logThetaC (σ i) θ ^ 2| ≤ 2 := fun i => by
    have hc0 := logThetaC_pos (σ i) θ
    have hc1 := logThetaC_le_one (σ i) θ
    have hc2_le : logThetaC (σ i) θ ^ 2 ≤ 1 := by nlinarith
    rw [abs_le]
    constructor <;> linarith [sq_nonneg (logThetaC (σ i) θ)]
  unfold logBudgetG''
  rw [abs_neg, habs_g']
  calc |∑ i : Fin r, (1 - 3 * logThetaC (σ i) θ ^ 2) * logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2)|
      ≤ ∑ i : Fin r, |(1 - 3 * logThetaC (σ i) θ ^ 2) * logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i : Fin r, |1 - 3 * logThetaC (σ i) θ ^ 2| * (logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2)) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [mul_assoc, abs_mul, abs_of_nonneg (hterm_nn i)]
    _ ≤ ∑ i : Fin r, 2 * (logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2)) := by
        exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hcoeff i) (hterm_nn i)
    _ = 2 * ∑ i : Fin r, logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2) := by
        rw [← Finset.mul_sum]

lemma logBudgetG'_neg_of_nonzero {r : ℕ} {σ : Fin r → ℝ} (hne : ∃ i, σ i ≠ 0) (θ : ℝ) :
    logBudgetG' σ θ < 0 := by
  rcases hne with ⟨i0, hi0⟩
  have hterm_nn : ∀ i : Fin r, 0 ≤ logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2) := fun i =>
    mul_nonneg (logThetaC_pos (σ i) θ).le (one_sub_logThetaC_sq_nonneg (σ i) θ)
  have hi0_pos : 0 < logThetaC (σ i0) θ * (1 - logThetaC (σ i0) θ ^ 2) := by
    apply mul_pos (logThetaC_pos (σ i0) θ)
    rw [one_sub_logThetaC_sq_eq]
    have hsq : 0 < σ i0 ^ 2 := sq_pos_of_ne_zero hi0
    positivity
  unfold logBudgetG'
  have hsum_pos : 0 < ∑ i : Fin r, logThetaC (σ i) θ * (1 - logThetaC (σ i) θ ^ 2) :=
    Finset.sum_pos' (fun i _ => hterm_nn i) ⟨i0, Finset.mem_univ i0, hi0_pos⟩
  linarith

lemma logBudgetG'_ratio_exp_bound {r : ℕ} {σ : Fin r → ℝ} (hne : ∃ i, σ i ≠ 0) (t θ : ℝ) :
    (-logBudgetG' σ t) ≤ (-logBudgetG' σ θ) * Real.exp (2 * |t - θ|) := by
  let L : ℝ → ℝ := fun u => Real.log (-logBudgetG' σ u)
  have hpos : ∀ u, 0 < -logBudgetG' σ u := fun u => by linarith [logBudgetG'_neg_of_nonzero hne u]
  have hL_deriv : ∀ u, HasDerivAt L (-logBudgetG'' σ u / (-logBudgetG' σ u)) u := fun u =>
    ((hasDerivAt_logBudgetG' σ u).neg).log (hpos u).ne'
  have hL_bound : ∀ u, |(-logBudgetG'' σ u / (-logBudgetG' σ u))| ≤ 2 := fun u => by
    have hneg_u : logBudgetG' σ u ≤ 0 := by linarith [hpos u]
    rw [abs_div, abs_neg, abs_neg, abs_of_nonpos hneg_u, div_le_iff₀ (hpos u)]
    have hcurv := theorem5_universal_curvature_bound σ u
    have heq : |logBudgetG' σ u| = -logBudgetG' σ u := abs_of_nonpos hneg_u
    linarith
  have hdiff : ∀ a b : ℝ, a ≤ b → |L b - L a| ≤ 2 * |b - a| := fun a b hab => by
    have h1 : ∀ u ∈ Set.Icc a b, HasDerivWithinAt L (-logBudgetG'' σ u / (-logBudgetG' σ u)) (Set.Icc a b) u :=
      fun u _ => (hL_deriv u).hasDerivWithinAt
    have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := L) (f' := fun u => -logBudgetG'' σ u / (-logBudgetG' σ u)) h1
      (fun u _ => by rw [Real.norm_eq_abs]; exact hL_bound u)
      (convex_Icc a b) (Set.left_mem_Icc.mpr hab) (Set.right_mem_Icc.mpr hab)
    simpa only [Real.norm_eq_abs] using hmv
  have hdiff_gen : L t - L θ ≤ 2 * |t - θ| := by
    rcases le_total θ t with hle | hle
    · calc L t - L θ ≤ |L t - L θ| := le_abs_self _
        _ ≤ 2 * |t - θ| := hdiff θ t hle
    · have hlt : |L θ - L t| ≤ 2 * |θ - t| := hdiff t θ hle
      rw [abs_sub_comm θ t] at hlt
      linarith [neg_le_abs (L θ - L t)]
  have hlog : Real.log ((-logBudgetG' σ t) / (-logBudgetG' σ θ)) ≤ 2 * |t - θ| := by
    rw [Real.log_div (hpos t).ne' (hpos θ).ne']
    exact hdiff_gen
  have hexp := Real.exp_le_exp.mpr hlog
  rw [Real.exp_log (div_pos (hpos t) (hpos θ))] at hexp
  have hmul := (div_le_iff₀ (hpos θ)).mp hexp
  linarith [mul_comm (Real.exp (2 * |t - θ|)) (-logBudgetG' σ θ)]

private lemma abstract_exp_integral_bound {G' : ℝ → ℝ} (hG_cont : Continuous G') (θ_star θ : ℝ)
    (C : ℝ) (hC : 0 ≤ C) (hpt : ∀ t, |C - G' t| ≤ C * (Real.exp (2 * |t - θ|) - 1)) :
    |∫ t in θ_star..θ, (C - G' t)| ≤ C * ((Real.exp (2 * |θ - θ_star|) - 1 - 2 * |θ - θ_star|) / 2) := by
  let e := |θ - θ_star|
  have hint_exp : ∫ u in (0 : ℝ)..e, (Real.exp (2 * u) - 1) = (Real.exp (2 * e) - 1 - 2 * e) / 2 := by
    have hF : ∀ u ∈ Set.uIcc 0 e, HasDerivAt (fun x => Real.exp (2 * x) / 2 - x) (Real.exp (2 * u) - 1) u := by
      intro u _
      have hd : HasDerivAt (fun x : ℝ => 2 * x) 2 u := by simpa using (hasDerivAt_id u).const_mul 2
      have he := (hd.exp).div_const 2
      have hs := he.fun_sub (hasDerivAt_id u)
      have hderiv : Real.exp (2 * u) * 2 / 2 - 1 = Real.exp (2 * u) - 1 := by ring
      rw [← hderiv]
      exact hs
    have hcont : Continuous (fun u => Real.exp (2 * u) - 1) := by continuity
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hF (hcont.intervalIntegrable 0 e)]
    simp; ring
  have hcont_sub : Continuous (fun t => |C - G' t|) := (continuous_const.sub hG_cont).abs
  have hcont_rhs : Continuous (fun t => C * (Real.exp (2 * |t - θ|) - 1)) := by continuity
  rcases le_total θ_star θ with hle | hle
  · have hle_abs : |∫ t in θ_star..θ, (C - G' t)| ≤
        ∫ t in θ_star..θ, C * (Real.exp (2 * |t - θ|) - 1) := by
      have hnorm : ‖∫ t in θ_star..θ, (C - G' t)‖ ≤ ∫ t in θ_star..θ, ‖C - G' t‖ :=
        intervalIntegral.norm_integral_le_integral_norm (f := fun t => C - G' t) hle
      have hnorm_abs : |∫ t in θ_star..θ, (C - G' t)| ≤ ∫ t in θ_star..θ, |C - G' t| := by
        simpa only [Real.norm_eq_abs] using hnorm
      calc |∫ t in θ_star..θ, (C - G' t)|
          ≤ ∫ t in θ_star..θ, |C - G' t| := hnorm_abs
        _ ≤ ∫ t in θ_star..θ, C * (Real.exp (2 * |t - θ|) - 1) :=
            intervalIntegral.integral_mono_on hle (hcont_sub.intervalIntegrable _ _)
              (hcont_rhs.intervalIntegrable _ _) (fun t _ => hpt t)
    have heq_e : e = θ - θ_star := by dsimp [e]; rw [abs_of_nonneg (sub_nonneg.mpr hle)]
    have heq_on : Set.EqOn (fun t => Real.exp (2 * |t - θ|) - 1)
        (fun t => Real.exp (2 * (θ - t)) - 1) (Set.uIcc θ_star θ) := by
      intro t ht
      dsimp only
      rw [Set.uIcc_of_le hle] at ht
      rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr ht.2)]
    have hcomp : ∫ t in θ_star..θ, (Real.exp (2 * (θ - t)) - 1) =
        ∫ u in (0 : ℝ)..e, (Real.exp (2 * u) - 1) := by
      have hsub := intervalIntegral.integral_comp_sub_left (fun u => Real.exp (2 * u) - 1) θ
        (a := θ_star) (b := θ)
      rw [sub_self, ← heq_e] at hsub
      exact hsub
    have hsubst : ∫ t in θ_star..θ, C * (Real.exp (2 * |t - θ|) - 1) =
        C * ∫ u in (0 : ℝ)..e, (Real.exp (2 * u) - 1) := by
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_congr heq_on, hcomp]
    calc |∫ t in θ_star..θ, (C - G' t)|
        ≤ ∫ t in θ_star..θ, C * (Real.exp (2 * |t - θ|) - 1) := hle_abs
      _ = C * ∫ u in (0 : ℝ)..e, (Real.exp (2 * u) - 1) := hsubst
      _ = C * ((Real.exp (2 * e) - 1 - 2 * e) / 2) := by rw [hint_exp]
  · have hswap : ∫ t in θ_star..θ, (C - G' t) = -(∫ t in θ..θ_star, (C - G' t)) :=
      intervalIntegral.integral_symm θ θ_star
    rw [hswap, abs_neg]
    have hle_abs : |∫ t in θ..θ_star, (C - G' t)| ≤
        ∫ t in θ..θ_star, C * (Real.exp (2 * |t - θ|) - 1) := by
      have hnorm : ‖∫ t in θ..θ_star, (C - G' t)‖ ≤ ∫ t in θ..θ_star, ‖C - G' t‖ :=
        intervalIntegral.norm_integral_le_integral_norm (f := fun t => C - G' t) hle
      have hnorm_abs : |∫ t in θ..θ_star, (C - G' t)| ≤ ∫ t in θ..θ_star, |C - G' t| := by
        simpa only [Real.norm_eq_abs] using hnorm
      calc |∫ t in θ..θ_star, (C - G' t)|
          ≤ ∫ t in θ..θ_star, |C - G' t| := hnorm_abs
        _ ≤ ∫ t in θ..θ_star, C * (Real.exp (2 * |t - θ|) - 1) :=
            intervalIntegral.integral_mono_on hle (hcont_sub.intervalIntegrable _ _)
              (hcont_rhs.intervalIntegrable _ _) (fun t _ => hpt t)
    have heq_e : e = θ_star - θ := by dsimp [e]; rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr hle)]
    have heq_on : Set.EqOn (fun t => Real.exp (2 * |t - θ|) - 1)
        (fun t => Real.exp (2 * (t - θ)) - 1) (Set.uIcc θ θ_star) := by
      intro t ht
      dsimp only
      rw [Set.uIcc_of_le hle] at ht
      rw [abs_of_nonneg (sub_nonneg.mpr ht.1)]
    have hcomp : ∫ t in θ..θ_star, (Real.exp (2 * (t - θ)) - 1) =
        ∫ u in (0 : ℝ)..e, (Real.exp (2 * u) - 1) := by
      have hsub := intervalIntegral.integral_comp_sub_right (fun u => Real.exp (2 * u) - 1) θ
        (a := θ) (b := θ_star)
      rw [sub_self, ← heq_e] at hsub
      exact hsub
    have hsubst : ∫ t in θ..θ_star, C * (Real.exp (2 * |t - θ|) - 1) =
        C * ∫ u in (0 : ℝ)..e, (Real.exp (2 * u) - 1) := by
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_congr heq_on, hcomp]
    calc |∫ t in θ..θ_star, (C - G' t)|
        ≤ ∫ t in θ..θ_star, C * (Real.exp (2 * |t - θ|) - 1) := hle_abs
      _ = C * ∫ u in (0 : ℝ)..e, (Real.exp (2 * u) - 1) := hsubst
      _ = C * ((Real.exp (2 * e) - 1 - 2 * e) / 2) := by rw [hint_exp]

/-- **Theorem 5 Part 2 (Exact Integral Contraction Inequality):**
`|θ_next - θ*| ≤ (exp(2 e) - 1 - 2 e) / 2`. -/
theorem theorem5_quadratic_integral_bound {r : ℕ} {σ : Fin r → ℝ} (hne : ∃ i, σ i ≠ 0)
    (κ θ θ_star : ℝ) (hroot : logBudgetG σ κ θ_star = 0) :
    let e := |θ - θ_star|
    let θ_next := θ - logBudgetG σ κ θ / logBudgetG' σ θ
    |θ_next - θ_star| ≤ (Real.exp (2 * e) - 1 - 2 * e) / 2 := by
  intro e θ_next
  have hneg : logBudgetG' σ θ < 0 := logBudgetG'_neg_of_nonzero hne θ
  have hpos_g' : 0 < -logBudgetG' σ θ := by linarith
  have hg_cont : Continuous (logBudgetG' σ) :=
    continuous_iff_continuousAt.mpr fun x => (hasDerivAt_logBudgetG' σ x).continuousAt
  have hftc : logBudgetG σ κ θ - logBudgetG σ κ θ_star =
      ∫ t in θ_star..θ, logBudgetG' σ t :=
    (intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun x _ => hasDerivAt_logBudgetG σ κ x) (hg_cont.intervalIntegrable θ_star θ)).symm
  rw [hroot, sub_zero] at hftc
  have hid : (θ_next - θ_star) * (-logBudgetG' σ θ) =
      ∫ t in θ_star..θ, ((-logBudgetG' σ θ) - (-logBudgetG' σ t)) := by
    have hconst : ∫ t in θ_star..θ, (-logBudgetG' σ θ) = (θ - θ_star) * (-logBudgetG' σ θ) := by
      simp [intervalIntegral.integral_const, smul_eq_mul]
    rw [intervalIntegral.integral_sub (f := fun _ => -logBudgetG' σ θ) (g := fun t => -logBudgetG' σ t)
      (continuous_const.intervalIntegrable _ _) (hg_cont.neg.intervalIntegrable _ _)]
    have hneg_int : ∫ t in θ_star..θ, (-logBudgetG' σ t) = -(∫ t in θ_star..θ, logBudgetG' σ t) :=
      intervalIntegral.integral_neg
    rw [hconst, hneg_int, ← hftc]
    dsimp [θ_next]
    calc (θ - logBudgetG σ κ θ / logBudgetG' σ θ - θ_star) * -logBudgetG' σ θ
        = (θ - θ_star) * -logBudgetG' σ θ +
            (logBudgetG σ κ θ / logBudgetG' σ θ) * logBudgetG' σ θ := by ring
      _ = (θ - θ_star) * -logBudgetG' σ θ + logBudgetG σ κ θ := by
          rw [div_mul_cancel₀ _ hneg.ne]
      _ = (θ - θ_star) * -logBudgetG' σ θ - -logBudgetG σ κ θ := by ring
  have hpointwise : ∀ t : ℝ, |(-logBudgetG' σ θ) - (-logBudgetG' σ t)| ≤
      (-logBudgetG' σ θ) * (Real.exp (2 * |t - θ|) - 1) := by
    intro t
    have hup := logBudgetG'_ratio_exp_bound hne t θ
    have hdn := logBudgetG'_ratio_exp_bound hne θ t
    rw [abs_sub_comm] at hdn
    have hcosh : 2 ≤ Real.exp (2 * |t - θ|) + Real.exp (-(2 * |t - θ|)) := by
      have hp : 0 < Real.exp (2 * |t - θ|) := Real.exp_pos _
      rw [Real.exp_neg]
      nlinarith [sq_nonneg (Real.exp (2 * |t - θ|) - 1), mul_inv_cancel₀ hp.ne']
    have hdn2 : (-logBudgetG' σ θ) * Real.exp (-(2 * |t - θ|)) ≤ (-logBudgetG' σ t) := by
      have hp : 0 < Real.exp (2 * |t - θ|) := Real.exp_pos _
      rw [Real.exp_neg, mul_inv_le_iff₀ hp]
      exact hdn
    have h1 : (-logBudgetG' σ t) - (-logBudgetG' σ θ) ≤ (-logBudgetG' σ θ) * (Real.exp (2 * |t - θ|) - 1) := by
      linarith
    have h2 : (-logBudgetG' σ θ) - (-logBudgetG' σ t) ≤ (-logBudgetG' σ θ) * (Real.exp (2 * |t - θ|) - 1) := by
      calc (-logBudgetG' σ θ) - (-logBudgetG' σ t)
          ≤ (-logBudgetG' σ θ) * (1 - Real.exp (-(2 * |t - θ|))) := by linarith
        _ ≤ (-logBudgetG' σ θ) * (Real.exp (2 * |t - θ|) - 1) :=
            mul_le_mul_of_nonneg_left (by linarith) hpos_g'.le
    exact abs_le.mpr ⟨by linarith, h2⟩
  have hbd := abstract_exp_integral_bound (G' := fun t => -logBudgetG' σ t) hg_cont.neg θ_star θ
    (-logBudgetG' σ θ) hpos_g'.le hpointwise
  have hmul_abs : |θ_next - θ_star| * (-logBudgetG' σ θ) =
      |∫ t in θ_star..θ, ((-logBudgetG' σ θ) - (-logBudgetG' σ t))| := by
    rw [← hid, abs_mul, abs_of_pos hpos_g']
  rw [← hmul_abs] at hbd
  exact le_of_mul_le_mul_left (by linarith [hbd]) hpos_g'

/-- Numerical bound `exp(1.24) = exp(0.62)² < 3.46`. -/
lemma exp_124_lt : Real.exp (1.24 : ℝ) < 3.46 := by
  have h124 : (1.24 : ℝ) = ((2 : ℕ) : ℝ) * 0.62 := by norm_num
  rw [h124, Real.exp_nat_mul]
  have hb := Real.exp_bound (x := (0.62 : ℝ)) (n := 4) (by norm_num) (by norm_num)
  have hsum : ∑ m ∈ Finset.range 4, (0.62 : ℝ) ^ m / (m.factorial : ℝ) =
      1 + 0.62 + 0.62 ^ 2 / 2 + 0.62 ^ 3 / 6 := by
    simp [Finset.sum_range_succ, Nat.factorial]
  have hub062 : Real.exp 0.62 ≤ 1.8599 := by
    have hle := (abs_sub_le_iff.mp hb).1
    rw [hsum, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 0.62)] at hle
    norm_num at hle ⊢
    linarith
  have hnn : 0 ≤ Real.exp 0.62 := (Real.exp_pos _).le
  nlinarith

/-- **Theorem 5 Part 2 (`e ≤ 0.62` Basin Contraction):**
For all `e ∈ (0, 0.62]`, `(exp(2e) - 1 - 2e) / 2 < e`. -/
theorem theorem5_basin_062 {e : ℝ} (he0 : 0 < e) (he62 : e ≤ 0.62) :
    (Real.exp (2 * e) - 1 - 2 * e) / 2 < e := by
  let t := e / 0.62
  have ht0 : 0 ≤ t := by dsimp [t]; positivity
  have ht1 : t ≤ 1 := by dsimp [t]; rw [div_le_one (by norm_num)]; exact he62
  have hconv := convexOn_exp.2 (Set.mem_univ 0) (Set.mem_univ (1.24 : ℝ))
    (sub_nonneg.mpr ht1) ht0 (by ring)
  simp only [smul_eq_mul] at hconv
  have harg : (1 - t) * 0 + t * (1.24 : ℝ) = 2 * e := by dsimp [t]; ring
  rw [harg, Real.exp_zero] at hconv
  have hexp_lt : Real.exp (2 * e) < 1 + 4 * e := by
    have hlin : (1 - t) * 1 + t * Real.exp (1.24 : ℝ) < 1 + 4 * e := by
      have h124 := exp_124_lt
      have ht_pos : 0 < t := by dsimp [t]; positivity
      calc (1 - t) * 1 + t * Real.exp (1.24 : ℝ)
          < (1 - t) * 1 + t * 3.46 := by linarith [mul_lt_mul_of_pos_left h124 ht_pos]
        _ = 1 + (2.46 / 0.62) * e := by dsimp [t]; ring
        _ < 1 + 4 * e := by linarith
    exact lt_of_le_of_lt hconv hlin
  linarith

/-- **Theorem 5 Part 2 (`e ≤ 0.4` Quadratic Constant):**
For all `e ∈ [0, 0.4]`, `(exp(2e) - 1 - 2e) / 2 ≤ 1.35 e²`. -/
theorem theorem5_quadratic_04 {e : ℝ} (he0 : 0 ≤ e) (he4 : e ≤ 0.4) :
    (Real.exp (2 * e) - 1 - 2 * e) / 2 ≤ 1.35 * e ^ 2 := by
  have h2e1 : |2 * e| ≤ 1 := by rw [abs_of_nonneg (by positivity)]; linarith
  have hb := Real.exp_bound (x := 2 * e) (n := 4) h2e1 (by norm_num)
  have hsum : ∑ m ∈ Finset.range 4, (2 * e) ^ m / (m.factorial : ℝ) =
      1 + 2 * e + 2 * e ^ 2 + 4 / 3 * e ^ 3 := by
    simp [Finset.sum_range_succ, Nat.factorial]
    ring
  have hup := (abs_sub_le_iff.mp hb).1
  rw [hsum, abs_of_nonneg (by positivity : 0 ≤ 2 * e)] at hup
  have hrem : (2 * e) ^ 4 * (((4 : ℕ) + 1 : ℕ) / ((Nat.factorial 4 : ℕ) * (4 : ℕ) : ℝ)) =
      (5 / 6 : ℝ) * e ^ 4 := by
    norm_num [Nat.factorial]; ring
  rw [hrem] at hup
  have he4_rat : e ≤ 2 / 5 := by norm_num at he4 ⊢; linarith
  have h3 : 4 / 3 * e ^ 3 ≤ (8 / 15 : ℝ) * e ^ 2 := by nlinarith [sq_nonneg e]
  have h4 : (5 / 6 : ℝ) * e ^ 4 ≤ (2 / 15 : ℝ) * e ^ 2 := by
    have he2 : e ^ 2 ≤ 4 / 25 := by nlinarith
    nlinarith [sq_nonneg e]
  have h135 : (1.35 : ℝ) = 27 / 20 := by norm_num
  rw [h135]
  linarith [sq_nonneg e]

end Sagion

end
