import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Sagitta Spectral Potential and Fenchel Conjugacy (Definition 1 & Proposition 1)
-/

noncomputable section

open scoped BigOperators

namespace Sagion

/-- Scalar sagitta potential `φ(s) = 1 - √(1 - s²)` on `[-1, 1]`. -/
def sagittaPhi (s : ℝ) : ℝ :=
  1 - Real.sqrt (1 - s ^ 2)

/-- Scaled Fenchel conjugate (pseudo-Huber): `ψ_λ(σ) = √(λ² + σ²) - λ`. -/
def pseudoHuber (lam sigma : ℝ) : ℝ :=
  Real.sqrt (lam ^ 2 + sigma ^ 2) - lam

/-- Separable spectral sagitta potential on singular-value vectors `s : Fin r → ℝ`. -/
def sagittaPsi {r : ℕ} (s : Fin r → ℝ) : ℝ :=
  ∑ i : Fin r, sagittaPhi (s i)

lemma sq_le_one_of_abs_le_one {s : ℝ} (hs : |s| ≤ 1) : s ^ 2 ≤ 1 := by
  have h1 : |s| ^ 2 ≤ 1 ^ 2 := by nlinarith [abs_nonneg s]
  simpa [sq_abs] using h1

lemma one_sub_sq_nonneg {s : ℝ} (hs : |s| ≤ 1) : 0 ≤ 1 - s ^ 2 :=
  sub_nonneg.mpr (sq_le_one_of_abs_le_one hs)

@[simp]
theorem sagittaPhi_zero : sagittaPhi 0 = 0 := by
  simp [sagittaPhi]

theorem sagittaPhi_one : sagittaPhi 1 = 1 := by
  simp [sagittaPhi]

theorem sagittaPhi_even (s : ℝ) : sagittaPhi (-s) = sagittaPhi s := by
  simp [sagittaPhi]

theorem sagittaPhi_nonneg {s : ℝ} (_hs : |s| ≤ 1) : 0 ≤ sagittaPhi s := by
  unfold sagittaPhi
  have hle : Real.sqrt (1 - s ^ 2) ≤ 1 := by
    calc Real.sqrt (1 - s ^ 2) ≤ Real.sqrt 1 := Real.sqrt_le_sqrt (by linarith [sq_nonneg s])
      _ = 1 := Real.sqrt_one
  linarith

theorem sagittaPhi_le_one (s : ℝ) : sagittaPhi s ≤ 1 := by
  unfold sagittaPhi
  linarith [Real.sqrt_nonneg (1 - s ^ 2)]

theorem sagittaPhi_eq_zero_iff {s : ℝ} (hs : |s| ≤ 1) : sagittaPhi s = 0 ↔ s = 0 := by
  constructor
  · intro h
    unfold sagittaPhi at h
    have hsq : Real.sqrt (1 - s ^ 2) = 1 := by linarith
    have h1 : 1 - s ^ 2 = 1 := by
      have := congrArg (fun x => x ^ 2) hsq
      rw [Real.sq_sqrt (one_sub_sq_nonneg hs)] at this
      simpa using this
    nlinarith
  · intro h
    subst h
    exact sagittaPhi_zero

theorem sagittaPhi_monoOn_Icc {x y : ℝ} (hx0 : 0 ≤ x) (_hy1 : y ≤ 1) (hxy : x ≤ y) :
    sagittaPhi x ≤ sagittaPhi y := by
  unfold sagittaPhi
  have hx2 : x ^ 2 ≤ y ^ 2 := by nlinarith
  have hsq : Real.sqrt (1 - y ^ 2) ≤ Real.sqrt (1 - x ^ 2) :=
    Real.sqrt_le_sqrt (by linarith)
  linarith

theorem sagittaPhi_mono_abs {x y : ℝ} (hy : |y| ≤ 1) (hxy : |x| ≤ |y|) :
    sagittaPhi x ≤ sagittaPhi y := by
  have hx_abs : sagittaPhi x = sagittaPhi |x| := by simp [sagittaPhi, sq_abs]
  have hy_abs : sagittaPhi y = sagittaPhi |y| := by simp [sagittaPhi, sq_abs]
  rw [hx_abs, hy_abs]
  exact sagittaPhi_monoOn_Icc (abs_nonneg x) hy hxy

/-- **Proposition 1 (Two-sided quadratic bounds):** `(1/2) s² ≤ φ(s) ≤ s²` for `|s| ≤ 1`. -/
theorem sagittaPhi_two_sided_bounds {s : ℝ} (hs : |s| ≤ 1) :
    (1 / 2 : ℝ) * s ^ 2 ≤ sagittaPhi s ∧ sagittaPhi s ≤ s ^ 2 := by
  have hs2 : s ^ 2 ≤ 1 := sq_le_one_of_abs_le_one hs
  have hnonneg : 0 ≤ 1 - s ^ 2 := sub_nonneg.mpr hs2
  constructor
  · unfold sagittaPhi
    have hpos : 0 ≤ 1 - s ^ 2 / 2 := by linarith
    have hsq_le : 1 - s ^ 2 ≤ (1 - s ^ 2 / 2) ^ 2 := by nlinarith [sq_nonneg s]
    have hsq : Real.sqrt (1 - s ^ 2) ≤ 1 - s ^ 2 / 2 := by
      calc Real.sqrt (1 - s ^ 2) ≤ Real.sqrt ((1 - s ^ 2 / 2) ^ 2) := Real.sqrt_le_sqrt hsq_le
        _ = 1 - s ^ 2 / 2 := Real.sqrt_sq hpos
    linarith
  · unfold sagittaPhi
    have hsq_le : (1 - s ^ 2) ^ 2 ≤ 1 - s ^ 2 := by nlinarith [sq_nonneg s]
    have hle : 1 - s ^ 2 ≤ Real.sqrt (1 - s ^ 2) := by
      calc 1 - s ^ 2 = Real.sqrt ((1 - s ^ 2) ^ 2) := (Real.sqrt_sq hnonneg).symm
        _ ≤ Real.sqrt (1 - s ^ 2) := Real.sqrt_le_sqrt hsq_le
    linarith

private lemma circle_chord_gap {R z2 d2 : ℝ}
    (hR0 : 0 ≤ R) (hR1 : R ≤ 1) (hz0 : 0 ≤ z2) (hz1 : z2 ≤ 1)
    (hd0 : 0 ≤ d2) (hd : d2 ≤ R ^ 2 - z2 ^ 2) :
    (1 / 2 : ℝ) * d2 ≤ R - z2 := by
  have hprod_nn : 0 ≤ (R - z2) * (R + z2) := by nlinarith
  have hR_ge_z2 : 0 ≤ R - z2 := by
    by_cases hsum : R + z2 = 0
    · have : R = 0 := by linarith
      have : z2 = 0 := by linarith
      linarith
    · have hpos : 0 < R + z2 := lt_of_le_of_ne (by linarith) (Ne.symm hsum)
      nlinarith
  have hle2 : R + z2 ≤ 2 := by linarith
  have h2R : d2 ≤ 2 * (R - z2) := by
    calc d2 ≤ R ^ 2 - z2 ^ 2 := hd
      _ = (R - z2) * (R + z2) := by ring
      _ ≤ (R - z2) * 2 := mul_le_mul_of_nonneg_left hle2 hR_ge_z2
      _ = 2 * (R - z2) := by ring
  linarith

/-- **Proposition 1 (`1`-strong convexity on `[-1, 1]`):**
`φ((1 - t) x + t y) + (1/2) t(1 - t)(x - y)² ≤ (1 - t) φ(x) + t φ(y)`. -/
theorem sagittaPhi_strong_convex {x y t : ℝ}
    (hx : |x| ≤ 1) (hy : |y| ≤ 1) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    sagittaPhi ((1 - t) * x + t * y) + (1 / 2 : ℝ) * t * (1 - t) * (x - y) ^ 2 ≤
      (1 - t) * sagittaPhi x + t * sagittaPhi y := by
  set sx := Real.sqrt (1 - x ^ 2)
  set sy := Real.sqrt (1 - y ^ 2)
  set z1 := (1 - t) * x + t * y
  set z2 := (1 - t) * sx + t * sy
  have hsx2 : sx ^ 2 = 1 - x ^ 2 := Real.sq_sqrt (one_sub_sq_nonneg hx)
  have hsy2 : sy ^ 2 = 1 - y ^ 2 := Real.sq_sqrt (one_sub_sq_nonneg hy)
  have hz1_le : |z1| ≤ 1 := by
    rw [abs_le]
    have hx' := abs_le.mp hx
    have hy' := abs_le.mp hy
    constructor <;> nlinarith
  set R := Real.sqrt (1 - z1 ^ 2)
  have hR2 : R ^ 2 = 1 - z1 ^ 2 := Real.sq_sqrt (one_sub_sq_nonneg hz1_le)
  have hid : R ^ 2 - z2 ^ 2 = t * (1 - t) * (x - y) ^ 2 + t * (1 - t) * (sx - sy) ^ 2 := by
    rw [hR2]
    have : z1 = (1 - t) * x + t * y := rfl
    have : z2 = (1 - t) * sx + t * sy := rfl
    nlinarith [hsx2, hsy2]
  have h1mt : 0 ≤ 1 - t := sub_nonneg.mpr ht1
  have hd_nn : 0 ≤ t * (1 - t) * (sx - sy) ^ 2 := by positivity
  have hdiff_ge : t * (1 - t) * (x - y) ^ 2 ≤ R ^ 2 - z2 ^ 2 := by linarith
  have hz2_nn : 0 ≤ z2 := by positivity
  have hR_nn : 0 ≤ R := Real.sqrt_nonneg _
  have hR_le1 : R ≤ 1 := by
    calc R ≤ Real.sqrt 1 := Real.sqrt_le_sqrt (by linarith [sq_nonneg z1])
      _ = 1 := Real.sqrt_one
  have hsx_le : sx ≤ 1 := by
    calc sx ≤ Real.sqrt 1 := Real.sqrt_le_sqrt (by linarith [sq_nonneg x])
      _ = 1 := Real.sqrt_one
  have hsy_le : sy ≤ 1 := by
    calc sy ≤ Real.sqrt 1 := Real.sqrt_le_sqrt (by linarith [sq_nonneg y])
      _ = 1 := Real.sqrt_one
  have hz2_le1 : z2 ≤ 1 := by nlinarith
  have hd0 : 0 ≤ t * (1 - t) * (x - y) ^ 2 := by positivity
  have hgap := circle_chord_gap hR_nn hR_le1 hz2_nn hz2_le1 hd0 hdiff_ge
  unfold sagittaPhi
  change 1 - R + (1 / 2 : ℝ) * t * (1 - t) * (x - y) ^ 2 ≤ (1 - t) * (1 - sx) + t * (1 - sy)
  have : (1 - t) * (1 - sx) + t * (1 - sy) = 1 - z2 := by ring
  linarith

/-- **Proposition 1 (Fenchel–Young inequality):** `σ s - λ φ(s) ≤ √(λ² + σ²) - λ`. -/
theorem fenchel_young_sagitta {lam sigma s : ℝ} (_hlam : 0 ≤ lam) (hs : |s| ≤ 1) :
    sigma * s - lam * sagittaPhi s ≤ pseudoHuber lam sigma := by
  unfold sagittaPhi pseudoHuber
  have h1s : (Real.sqrt (1 - s ^ 2)) ^ 2 = 1 - s ^ 2 := Real.sq_sqrt (one_sub_sq_nonneg hs)
  have hcs_sq : (sigma * s + lam * Real.sqrt (1 - s ^ 2)) ^ 2 ≤ lam ^ 2 + sigma ^ 2 := by
    have hdiff : (lam ^ 2 + sigma ^ 2) - (sigma * s + lam * Real.sqrt (1 - s ^ 2)) ^ 2 =
        (lam * s - sigma * Real.sqrt (1 - s ^ 2)) ^ 2 := by
      nlinarith [h1s]
    linarith [sq_nonneg (lam * s - sigma * Real.sqrt (1 - s ^ 2))]
  have hcs : sigma * s + lam * Real.sqrt (1 - s ^ 2) ≤ Real.sqrt (lam ^ 2 + sigma ^ 2) := by
    calc sigma * s + lam * Real.sqrt (1 - s ^ 2)
        ≤ |sigma * s + lam * Real.sqrt (1 - s ^ 2)| := le_abs_self _
      _ = Real.sqrt ((sigma * s + lam * Real.sqrt (1 - s ^ 2)) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
      _ ≤ Real.sqrt (lam ^ 2 + sigma ^ 2) := Real.sqrt_le_sqrt hcs_sq
  linarith

/-- **Proposition 1 (Exact Fenchel conjugate attainment):**
For `λ > 0`, `s* = σ / √(λ² + σ²)` lies in `(-1, 1)` and achieves Fenchel–Young equality. -/
theorem fenchel_conjugate_attained {lam sigma : ℝ} (hlam : 0 < lam) :
    let s_star := sigma / Real.sqrt (lam ^ 2 + sigma ^ 2)
    |s_star| < 1 ∧ sigma * s_star - lam * sagittaPhi s_star = pseudoHuber lam sigma := by
  intro s_star
  have hpos : 0 < lam ^ 2 + sigma ^ 2 := by positivity
  have hrt_pos : 0 < Real.sqrt (lam ^ 2 + sigma ^ 2) := Real.sqrt_pos.mpr hpos
  have hrt_sq : (Real.sqrt (lam ^ 2 + sigma ^ 2)) ^ 2 = lam ^ 2 + sigma ^ 2 :=
    Real.sq_sqrt hpos.le
  have habs : |s_star| < 1 := by
    dsimp [s_star]
    rw [abs_div, abs_of_pos hrt_pos, div_lt_one hrt_pos]
    have hlt : sigma ^ 2 < (Real.sqrt (lam ^ 2 + sigma ^ 2)) ^ 2 := by
      rw [hrt_sq]; nlinarith [sq_pos_of_pos hlam]
    have : |sigma| < |Real.sqrt (lam ^ 2 + sigma ^ 2)| := sq_lt_sq.mp (by simpa [sq_abs] using hlt)
    simpa [abs_of_pos hrt_pos] using this
  have h1ms : 1 - s_star ^ 2 = (lam / Real.sqrt (lam ^ 2 + sigma ^ 2)) ^ 2 := by
    dsimp [s_star]
    field_simp [hrt_pos.ne']
    linarith [hrt_sq]
  have hsqrt_1ms : Real.sqrt (1 - s_star ^ 2) = lam / Real.sqrt (lam ^ 2 + sigma ^ 2) := by
    rw [h1ms, Real.sqrt_sq (by positivity)]
  refine ⟨habs, ?_⟩
  unfold sagittaPhi pseudoHuber
  rw [hsqrt_1ms]
  dsimp [s_star]
  field_simp [hrt_pos.ne']
  linarith [hrt_sq]

/-- Permutation invariance of the separable sagitta potential `Ψ`. -/
theorem sagittaPsi_perm_invariant {r : ℕ} (s : Fin r → ℝ) (p : Equiv.Perm (Fin r)) :
    sagittaPsi (s ∘ p) = sagittaPsi s := by
  unfold sagittaPsi
  exact Equiv.sum_comp p (fun i => sagittaPhi (s i))

theorem sagittaPsi_nonneg {r : ℕ} {s : Fin r → ℝ} (hs : ∀ i, |s i| ≤ 1) :
    0 ≤ sagittaPsi s :=
  Finset.sum_nonneg fun i _ => sagittaPhi_nonneg (hs i)

theorem sagittaPsi_two_sided_frob {r : ℕ} {s : Fin r → ℝ} (hs : ∀ i, |s i| ≤ 1) :
    (1 / 2 : ℝ) * ∑ i, s i ^ 2 ≤ sagittaPsi s ∧ sagittaPsi s ≤ ∑ i, s i ^ 2 := by
  unfold sagittaPsi
  constructor
  · rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => (sagittaPhi_two_sided_bounds (hs i)).1
  · exact Finset.sum_le_sum fun i _ => (sagittaPhi_two_sided_bounds (hs i)).2

/-- Helper algebraic inequality for Theorem 9: `1 - 1 / √(1 + x) ≤ x / 2` for `x ≥ 0`. -/
theorem one_sub_inv_sqrt_one_add_le_half {x : ℝ} (hx : 0 ≤ x) :
    1 - 1 / Real.sqrt (1 + x) ≤ x / 2 := by
  have hpos : 0 < 1 + x := by linarith
  have hrt_pos : 0 < Real.sqrt (1 + x) := Real.sqrt_pos.mpr hpos
  by_cases hx2 : x ≥ 2
  · have h1 : 1 - x / 2 ≤ 0 := by linarith
    have h2 : 0 < 1 / Real.sqrt (1 + x) := div_pos zero_lt_one hrt_pos
    linarith
  · push Not at hx2
    have hpos_lhs : 0 < 1 - x / 2 := by linarith
    have hsq_le : (1 - x / 2) ^ 2 * (1 + x) ≤ 1 := by
      have hid : 1 - (1 - x / 2) ^ 2 * (1 + x) = x ^ 2 * (3 - x) / 4 := by ring
      have h3x : 0 ≤ 3 - x := by linarith
      have : 0 ≤ x ^ 2 * (3 - x) / 4 := by positivity
      linarith
    have hdiv : (1 - x / 2) ^ 2 ≤ 1 / (1 + x) := (le_div_iff₀ hpos).mpr hsq_le
    have hrt_le : 1 - x / 2 ≤ 1 / Real.sqrt (1 + x) := by
      calc 1 - x / 2 = Real.sqrt ((1 - x / 2) ^ 2) := (Real.sqrt_sq hpos_lhs.le).symm
        _ ≤ Real.sqrt (1 / (1 + x)) := Real.sqrt_le_sqrt hdiv
        _ = 1 / Real.sqrt (1 + x) := by rw [Real.sqrt_div zero_le_one, Real.sqrt_one]
    linarith

end Sagion

end
