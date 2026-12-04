import Formal.DualityLMO
import Formal.BandpassSagion
import Mathlib.Algebra.Order.Rearrangement
import Mathlib.Tactic

/-!
# Monotonicity Ceiling of Static Unitarily Invariant LMOs

This module formalizes the static monotonicity ceiling explaining why any static unitarily
invariant LMO (including `Muon` and `Sagitta-LMO`) cannot simultaneously zero out small stochastic
noise while attenuating dominant outlier singular modes:

* **`IsPermInvariantBall` & `IsSymmetricGaugeBall`**:
  Permutation-invariant, sign-symmetric (`s ∈ D → |s| ∈ D`), and operator-norm-capped (`|s_i| ≤ 1`)
  spectral unit balls—instantiated for both `SagittaBall κ` and `muonBall`.
* **Elementary Swap Lemma (`swap_inner_prod_diff`, `swap_strict_increase`)**:
  If `σ j < σ i` and `s i < s j`, swapping coordinates `Equiv.swap i j` preserves `D` and strictly
  increases `∑ k, σ k * s k` by `(σ i - σ j) * (s j - s i) > 0`.
* **Von Neumann / Rearrangement Optimality & Order Preservation**:
  - Any maximizer `s*` over a permutation-invariant ball satisfies `σ j < σ i → s* j ≤ s* i`
    (`static_lmo_order_preserving`, `static_lmo_order_preserving_sSup`, `Monovary s* σ`).
  - For sorted non-increasing `σ` and `s`, every permutation `p` obeys
    `∑ i, σ i * s (p i) ≤ ∑ i, σ i * s i` (`von_neumann_rearrangement_sorted`).
  - `Sagitta-LMO`'s `lmoSV σ lam` is order-preserving even on ties (`lmoSV_antitone`,
    `lmoSV_strictMono_order`).
* **Muon as the Flattest Static Boundary (`static_lmo_top_attenuation_impossible`, `muon_flattest_static_ceiling`)**:
  Under any `IsSymmetricGaugeBall D` and three-band spectrum `0 < ε < σ_mid < Σ_hi`, every LMO
  maximizer satisfies `0 ≤ s*_lo ≤ s*_mid ≤ s*_hi ≤ 1` (`s*_mid / s*_hi ≤ 1`), whereas `Muon`
  (`s_i ≡ 1`) hits the exact flat boundary `1 / 1 = 1`—unlike `SAGION`'s `bpFilter` (Theorem 15),
  which achieves `bpFilter σ_* / bpFilter Σ_hi > 1`.
-/

noncomputable section

open scoped BigOperators

namespace Sagion

/-! ### Permutation-Invariant & Symmetric Gauge Unit Balls -/

/-- Permutation invariance of a spectral domain `D ⊆ (Fin r → ℝ)`. -/
def IsPermInvariantBall {r : ℕ} (D : Set (Fin r → ℝ)) : Prop :=
  ∀ s ∈ D, ∀ p : Equiv.Perm (Fin r), s ∘ p ∈ D

/-- Symmetric gauge unit ball in singular-value coordinates:
permutation invariance, sign symmetry (`s ∈ D → |s| ∈ D`), and operator-norm cap (`‖s‖_∞ ≤ 1`). -/
structure IsSymmetricGaugeBall {r : ℕ} (D : Set (Fin r → ℝ)) : Prop where
  perm_invariant : IsPermInvariantBall D
  sign_symmetric : ∀ s ∈ D, (fun i => |s i|) ∈ D
  op_cap : ∀ s ∈ D, ∀ i, |s i| ≤ 1

/-- Flat Muon operator-norm unit ball `{s : Fin r → ℝ | ∀ i, |s i| ≤ 1}`. -/
def muonBall {r : ℕ} : Set (Fin r → ℝ) :=
  {s : Fin r → ℝ | ∀ i, |s i| ≤ 1}

/-- Flat Muon singular-value response `s_i ≡ 1`. -/
def muonSV {r : ℕ} : Fin r → ℝ := fun _ => 1

/-- Linear maximization oracle optimality over `D`: `s ∈ D` maximizes `∑ i, σ_i s_i` over `D`. -/
def IsMaxOnLMO {r : ℕ} (σ : Fin r → ℝ) (D : Set (Fin r → ℝ)) (s : Fin r → ℝ) : Prop :=
  s ∈ D ∧ ∀ t ∈ D, ∑ i : Fin r, σ i * t i ≤ ∑ i : Fin r, σ i * s i

theorem sagittaBall_perm_invariant {r : ℕ} {κ : ℝ} {s : Fin r → ℝ}
    (hs : SagittaBall κ s) (p : Equiv.Perm (Fin r)) : SagittaBall κ (s ∘ p) := by
  refine ⟨fun i => hs.1 (p i), ?_⟩
  rw [sagittaPsi_perm_invariant s p]
  exact hs.2

theorem sagittaBall_isSymmetricGaugeBall {r : ℕ} (κ : ℝ) :
    IsSymmetricGaugeBall {s : Fin r → ℝ | SagittaBall κ s} where
  perm_invariant := fun _ hs p => sagittaBall_perm_invariant hs p
  sign_symmetric := fun s hs => by
    refine ⟨fun i => by simpa [abs_abs] using hs.1 i, ?_⟩
    unfold sagittaPsi sagittaPhi
    have hterm : ∀ i : Fin r, 1 - Real.sqrt (1 - |s i| ^ 2) = 1 - Real.sqrt (1 - s i ^ 2) := by
      intro i; rw [sq_abs]
    simp_rw [hterm]
    exact hs.2
  op_cap := fun _ hs i => hs.1 i

theorem muonBall_isSymmetricGaugeBall {r : ℕ} :
    IsSymmetricGaugeBall (muonBall (r := r)) where
  perm_invariant := fun _ hs p i => hs (p i)
  sign_symmetric := fun s hs i => by simpa [abs_abs] using hs i
  op_cap := fun _ hs i => hs i

theorem bddAbove_lmoSet_of_opCap {r : ℕ} (σ : Fin r → ℝ) {D : Set (Fin r → ℝ)}
    (hcap : ∀ s ∈ D, ∀ i, |s i| ≤ 1) :
    BddAbove { v : ℝ | ∃ t ∈ D, v = ∑ i : Fin r, σ i * t i } := by
  refine ⟨∑ i : Fin r, |σ i|, ?_⟩
  rintro v ⟨t, ht, rfl⟩
  refine Finset.sum_le_sum fun i _ => ?_
  calc σ i * t i ≤ |σ i * t i| := le_abs_self _
    _ = |σ i| * |t i| := abs_mul _ _
    _ ≤ |σ i| * 1 := mul_le_mul_of_nonneg_left (hcap t ht i) (abs_nonneg _)
    _ = |σ i| := mul_one _

theorem isMaxOnLMO_iff_sSup {r : ℕ} {σ : Fin r → ℝ} {D : Set (Fin r → ℝ)}
    (hbdd : BddAbove { v : ℝ | ∃ t ∈ D, v = ∑ i : Fin r, σ i * t i })
    {s : Fin r → ℝ} (hs : s ∈ D) :
    IsMaxOnLMO σ D s ↔ ∑ i : Fin r, σ i * s i = sSup { v : ℝ | ∃ t ∈ D, v = ∑ i : Fin r, σ i * t i } := by
  constructor
  · rintro ⟨_, hmax⟩
    apply le_antisymm
    · exact le_csSup hbdd ⟨s, hs, rfl⟩
    · refine csSup_le ⟨∑ i, σ i * s i, s, hs, rfl⟩ ?_
      rintro v ⟨t, ht, rfl⟩
      exact hmax t ht
  · intro heq
    refine ⟨hs, fun t ht => ?_⟩
    rw [heq]
    exact le_csSup hbdd ⟨t, ht, rfl⟩

/-! ### Elementary Swap Lemma & Von Neumann / Rearrangement Optimality -/

/-- Exact change in inner product when swapping coordinates `i` and `j` via `Equiv.swap i j`. -/
theorem swap_inner_prod_diff {r : ℕ} (σ s : Fin r → ℝ) (i j : Fin r) :
    ∑ k : Fin r, σ k * (s ∘ Equiv.swap i j) k =
      ∑ k : Fin r, σ k * s k + (σ i - σ j) * (s j - s i) := by
  by_cases hij : i = j
  · subst hij; simp
  · have hterm : ∀ k : Fin r,
        σ k * (s ∘ Equiv.swap i j) k - σ k * s k =
          (if k = i then σ i * (s j - s i) else 0) +
          (if k = j then σ j * (s i - s j) else 0) := by
      intro k
      by_cases hki : k = i
      · subst hki
        simp [hij]
        ring
      · by_cases hkj : k = j
        · subst hkj
          simp [Ne.symm hij]
          ring
        · simp [Function.comp_apply, Equiv.swap_apply_of_ne_of_ne hki hkj, hki, hkj]
    have hsum_diff :
        ∑ k : Fin r, (σ k * (s ∘ Equiv.swap i j) k - σ k * s k) =
          (σ i - σ j) * (s j - s i) := by
      simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      ring
    rw [Finset.sum_sub_distrib] at hsum_diff
    linarith

/-- **Elementary Swap Lemma:**
If `σ j < σ i` and `s i < s j`, swapping coordinates via `Equiv.swap i j` remains in any
permutation-invariant ball `D` and strictly increases `∑ k, σ k * s k`. -/
theorem swap_strict_increase {r : ℕ} {σ s : Fin r → ℝ} {D : Set (Fin r → ℝ)}
    (hperm : IsPermInvariantBall D) (hs : s ∈ D) {i j : Fin r}
    (hσ : σ j < σ i) (hs_inv : s i < s j) :
    s ∘ Equiv.swap i j ∈ D ∧
      ∑ k : Fin r, σ k * s k < ∑ k : Fin r, σ k * (s ∘ Equiv.swap i j) k := by
  refine ⟨hperm s hs (Equiv.swap i j), ?_⟩
  rw [swap_inner_prod_diff]
  have hpos : 0 < (σ i - σ j) * (s j - s i) := mul_pos (sub_pos.mpr hσ) (sub_pos.mpr hs_inv)
  linarith

/-- **Static LMO Order-Preservation Theorem (`IsMaxOnLMO` form):**
Every maximizer `s*` of `∑ k, σ k * s k` over a permutation-invariant ball `D` must satisfy
`σ j < σ i → s* j ≤ s* i` (i.e., `Monovary s* σ`). -/
theorem static_lmo_order_preserving {r : ℕ} {σ : Fin r → ℝ} {D : Set (Fin r → ℝ)}
    (hperm : IsPermInvariantBall D) {s_star : Fin r → ℝ} (hmax : IsMaxOnLMO σ D s_star) :
    ∀ i j : Fin r, σ j < σ i → s_star j ≤ s_star i := by
  intro i j hσ_lt
  by_contra hlt
  push Not at hlt
  have hswap := swap_strict_increase hperm hmax.1 hσ_lt hlt
  have hle := hmax.2 (s_star ∘ Equiv.swap i j) hswap.1
  linarith

/-- **Static LMO Order-Preservation Theorem (`sSup` form):**
Every `s* ∈ D` attaining `∑ k, σ k * s* k = sSup { ∑ k, σ k * s k | s ∈ D }` over a
permutation-invariant ball `D` satisfies `σ j < σ i → s* j ≤ s* i`. -/
theorem static_lmo_order_preserving_sSup {r : ℕ} {σ : Fin r → ℝ} {D : Set (Fin r → ℝ)}
    (hperm : IsPermInvariantBall D)
    (hbdd : BddAbove { v : ℝ | ∃ t ∈ D, v = ∑ i : Fin r, σ i * t i })
    {s_star : Fin r → ℝ} (hs : s_star ∈ D)
    (hsup : ∑ i : Fin r, σ i * s_star i = sSup { v : ℝ | ∃ t ∈ D, v = ∑ i : Fin r, σ i * t i }) :
    ∀ i j : Fin r, σ j < σ i → s_star j ≤ s_star i :=
  static_lmo_order_preserving hperm ((isMaxOnLMO_iff_sSup hbdd hs).mpr hsup)

/-- **Non-Negativity on Positive Modes:**
Over any `IsSymmetricGaugeBall D` with `σ ≥ 0`, every LMO maximizer `s*` satisfies `0 < σ k → 0 ≤ s* k`. -/
theorem static_lmo_nonneg_of_pos {r : ℕ} {σ : Fin r → ℝ} (hσ : ∀ k, 0 ≤ σ k)
    {D : Set (Fin r → ℝ)} (hD : IsSymmetricGaugeBall D)
    {s_star : Fin r → ℝ} (hmax : IsMaxOnLMO σ D s_star) :
    ∀ k : Fin r, 0 < σ k → 0 ≤ s_star k := by
  intro k hk_pos
  by_contra hk_neg
  push Not at hk_neg
  let s_abs : Fin r → ℝ := fun m => |s_star m|
  have hs_abs_mem : s_abs ∈ D := hD.sign_symmetric s_star hmax.1
  have hterm_le : ∀ m ∈ Finset.univ, σ m * s_star m ≤ σ m * s_abs m := fun m _ =>
    mul_le_mul_of_nonneg_left (le_abs_self (s_star m)) (hσ m)
  have hk_lt : σ k * s_star k < σ k * s_abs k := by
    have hlt_abs : s_star k < s_abs k := by
      dsimp [s_abs]
      rw [abs_of_neg hk_neg]
      linarith
    exact mul_lt_mul_of_pos_left hlt_abs hk_pos
  have hsum_lt : ∑ m : Fin r, σ m * s_star m < ∑ m : Fin r, σ m * s_abs m :=
    Finset.sum_lt_sum hterm_le ⟨k, Finset.mem_univ k, hk_lt⟩
  linarith [hmax.2 s_abs hs_abs_mem]

/-- **Finite Von Neumann / Rearrangement Optimality Theorem:**
1. For sorted non-increasing singular values `σ` (`i ≤ j → σ j ≤ σ i`) and sorted non-increasing
   weights `s` (`i ≤ j → s j ≤ s i`), any permutation `p : Equiv.Perm (Fin r)` obeys
   `∑ i, σ i * s (p i) ≤ ∑ i, σ i * s i`.
2. Any LMO maximizer `s*` over a symmetric gauge ball `D` satisfies `0 < σ k → 0 ≤ s* k`,
   `|s* k| ≤ 1`, and `σ j < σ i → s* j ≤ s* i`. -/
theorem von_neumann_rearrangement_sorted {r : ℕ} {σ s : Fin r → ℝ}
    (hσ_sort : ∀ i j : Fin r, i ≤ j → σ j ≤ σ i)
    (hs_sort : ∀ i j : Fin r, i ≤ j → s j ≤ s i)
    (p : Equiv.Perm (Fin r)) :
    ∑ i : Fin r, σ i * s (p i) ≤ ∑ i : Fin r, σ i * s i := by
  have hmono : Monovary σ s := by
    intro i j hs_lt
    have hji : j < i := by
      by_contra hle
      push Not at hle
      exact absurd (hs_sort i j hle) (not_le_of_gt hs_lt)
    exact hσ_sort j i hji.le
  exact hmono.sum_mul_comp_perm_le_sum_mul

theorem static_lmo_sorted_properties {r : ℕ} {σ : Fin r → ℝ} (hσ : ∀ k, 0 ≤ σ k)
    (_hσ_sort : ∀ i j : Fin r, i ≤ j → σ j ≤ σ i)
    {D : Set (Fin r → ℝ)} (hD : IsSymmetricGaugeBall D)
    {s_star : Fin r → ℝ} (hmax : IsMaxOnLMO σ D s_star) :
    (∀ k : Fin r, 0 < σ k → 0 ≤ s_star k) ∧
    (∀ k : Fin r, |s_star k| ≤ 1) ∧
    (∀ i j : Fin r, i ≤ j → σ j < σ i → s_star j ≤ s_star i) := by
  refine ⟨static_lmo_nonneg_of_pos hσ hD hmax, fun k => hD.op_cap s_star hmax.1 k, ?_⟩
  intro i j _ hlt
  exact static_lmo_order_preserving hD.perm_invariant hmax i j hlt

/-! ### Order Preservation of `Sagitta-LMO` (`lmoSV`) -/

/-- For `λ > 0`, `x ↦ x / √(λ² + x²)` is strictly increasing on `[0, ∞)`. -/
theorem lmoSV_strictMono_order {r : ℕ} {σ : Fin r → ℝ} {lam : ℝ} (hlam : 0 < lam)
    {i j : Fin r} (hσj : 0 ≤ σ j) (hlt : σ j < σ i) :
    lmoSV σ lam j < lmoSV σ lam i := by
  unfold lmoSV
  have hj_pos : 0 < lam ^ 2 + σ j ^ 2 := by positivity
  have hi_pos : 0 < lam ^ 2 + σ i ^ 2 := by positivity
  have hrj : 0 < Real.sqrt (lam ^ 2 + σ j ^ 2) := Real.sqrt_pos.mpr hj_pos
  have hri : 0 < Real.sqrt (lam ^ 2 + σ i ^ 2) := Real.sqrt_pos.mpr hi_pos
  have hσi : 0 < σ i := lt_of_le_of_lt hσj hlt
  rw [div_lt_div_iff₀ hrj hri]
  have hsq : (σ j * Real.sqrt (lam ^ 2 + σ i ^ 2)) ^ 2 <
      (σ i * Real.sqrt (lam ^ 2 + σ j ^ 2)) ^ 2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt hi_pos.le, Real.sq_sqrt hj_pos.le]
    have hlam2 : 0 < lam ^ 2 := sq_pos_of_pos hlam
    have hsq_lt : σ j ^ 2 < σ i ^ 2 := by nlinarith
    nlinarith
  exact lt_of_pow_lt_pow_left₀ 2 (mul_nonneg hσi.le hrj.le) hsq

/-- **`Sagitta-LMO` (`lmoSV`) Preserves Sorted Non-Increasing Order:**
For sorted non-increasing `σ ≥ 0` (`i ≤ j → σ j ≤ σ i`) and `λ > 0`,
`i ≤ j → lmoSV σ lam j ≤ lmoSV σ lam i`. -/
theorem lmoSV_antitone {r : ℕ} {σ : Fin r → ℝ} (hσ : ∀ k, 0 ≤ σ k)
    (hσ_sort : ∀ i j : Fin r, i ≤ j → σ j ≤ σ i) {lam : ℝ} (hlam : 0 < lam) :
    ∀ i j : Fin r, i ≤ j → lmoSV σ lam j ≤ lmoSV σ lam i := by
  intro i j hij
  rcases eq_or_lt_of_le (hσ_sort i j hij) with heq | hlt
  · unfold lmoSV; rw [heq]
  · exact (lmoSV_strictMono_order hlam (hσ j) hlt).le

/-! ### Muon Flattest Static Boundary & Impossibility of Top-Mode Attenuation -/

/-- Flat Muon (`s_i ≡ 1`) maximizes `∑ i, σ_i s_i` over `muonBall` for every nonnegative spectrum `σ`. -/
theorem muonBall_max_all_ones {r : ℕ} {σ : Fin r → ℝ} (hσ : ∀ i, 0 ≤ σ i) :
    IsMaxOnLMO σ muonBall muonSV := by
  refine ⟨fun _ => by simp [muonSV], fun t ht => ?_⟩
  refine Finset.sum_le_sum fun i _ => ?_
  calc σ i * t i ≤ σ i * |t i| := mul_le_mul_of_nonneg_left (le_abs_self _) (hσ i)
    _ ≤ σ i * 1 := mul_le_mul_of_nonneg_left (ht i) (hσ i)
    _ = σ i * muonSV i := by simp [muonSV]

/-- **Impossibility of Top-Mode Attenuation Under Static Symmetric Gauge LMOs:**
Under any `IsSymmetricGaugeBall D` (such as `muonBall` or `SagittaBall κ`), for any nonnegative
spectrum `σ` containing a three-band triple `0 < σ i_lo < σ i_mid < σ i_hi`, every LMO maximizer
`s*` obeys `0 ≤ s* i_lo ≤ s* i_mid ≤ s* i_hi ≤ 1` and ratio `s* i_mid / s* i_hi ≤ 1`
(cannot attenuate top singular modes below mid-band modes). -/
theorem static_lmo_top_attenuation_impossible {r : ℕ} {σ : Fin r → ℝ} (hσ : ∀ k, 0 ≤ σ k)
    {D : Set (Fin r → ℝ)} (hD : IsSymmetricGaugeBall D)
    {s_star : Fin r → ℝ} (hmax : IsMaxOnLMO σ D s_star)
    {i_lo i_mid i_hi : Fin r}
    (hlo_pos : 0 < σ i_lo) (hlo_mid : σ i_lo < σ i_mid) (hmid_hi : σ i_mid < σ i_hi) :
    0 ≤ s_star i_lo ∧
    s_star i_lo ≤ s_star i_mid ∧
    s_star i_mid ≤ s_star i_hi ∧
    s_star i_hi ≤ 1 ∧
    s_star i_mid / s_star i_hi ≤ 1 := by
  have hlo_nn : 0 ≤ s_star i_lo := static_lmo_nonneg_of_pos hσ hD hmax i_lo hlo_pos
  have hlo_le_mid : s_star i_lo ≤ s_star i_mid :=
    static_lmo_order_preserving hD.perm_invariant hmax i_mid i_lo hlo_mid
  have hmid_le_hi : s_star i_mid ≤ s_star i_hi :=
    static_lmo_order_preserving hD.perm_invariant hmax i_hi i_mid hmid_hi
  have hhi_le_one : s_star i_hi ≤ 1 :=
    le_trans (le_abs_self _) (hD.op_cap s_star hmax.1 i_hi)
  have hratio : s_star i_mid / s_star i_hi ≤ 1 := by
    have hhi_nn : 0 ≤ s_star i_hi := le_trans hlo_nn (le_trans hlo_le_mid hmid_le_hi)
    rcases eq_or_lt_of_le hhi_nn with hzero | hpos
    · rw [← hzero, div_zero]; norm_num
    · exact (div_le_one hpos).mpr hmid_le_hi
  exact ⟨hlo_nn, hlo_le_mid, hmid_le_hi, hhi_le_one, hratio⟩

/-- **Muon is the Flattest Static Boundary (Static Ceiling vs. `SAGION` Band-Pass):**
1. Every static symmetric gauge ball LMO maximizer `s*` on `0 < ε = σ i_lo < σ_mid = σ i_mid < Σ_hi = σ i_hi`
   satisfies `s* i_mid ≤ s* i_hi ≤ 1` and ratio `s* i_mid / s* i_hi ≤ 1`.
2. `Muon` (`muonSV ≡ 1`) attains the flat upper boundary `muonSV i_mid / muonSV i_hi = 1`,
   maximizes `∑ σ_i s_i` uniformly over `muonBall`, and upper-bounds every `s ∈ D` (`∑ σ_i s_i ≤ ∑ σ_i muonSV_i`).
3. By contrast, `SAGION`'s two-sided band-pass filter `bpFilter` (Theorems 13 & 15) breaks the
   static monotonicity ceiling for every `λ > 0, δ > 0, p ∈ (0, 1)`, achieving strict tail suppression
   `bpFilter ε < bpFilter σ*` AND strict top-mode attenuation `1 < bpFilter σ* / bpFilter Σ_hi`. -/
theorem muon_flattest_static_ceiling {r : ℕ} {σ : Fin r → ℝ} (hσ : ∀ k, 0 ≤ σ k)
    {D : Set (Fin r → ℝ)} (hD : IsSymmetricGaugeBall D)
    {s_star : Fin r → ℝ} (hmax : IsMaxOnLMO σ D s_star)
    {i_lo i_mid i_hi : Fin r}
    (hlo_pos : 0 < σ i_lo) (hlo_mid : σ i_lo < σ i_mid) (hmid_hi : σ i_mid < σ i_hi) :
    (s_star i_mid ≤ s_star i_hi ∧ s_star i_hi ≤ 1 ∧ s_star i_mid / s_star i_hi ≤ 1) ∧
    (IsMaxOnLMO σ muonBall muonSV ∧
      (∀ s ∈ D, ∑ k : Fin r, σ k * s k ≤ ∑ k : Fin r, σ k * muonSV k) ∧
      muonSV i_mid / muonSV i_hi = 1) ∧
    (∀ {lam delta p : ℝ}, 0 < lam → 0 < delta → 0 < p → p < 1 →
      ∃ σ_star : ℝ, 0 < σ_star ∧
        ∀ ε sigmaHi : ℝ, 0 < ε → ε < σ_star → σ_star < sigmaHi →
          bpFilter lam delta p ε < bpFilter lam delta p σ_star ∧
          1 < bpFilter lam delta p σ_star / bpFilter lam delta p sigmaHi) := by
  have hstat := static_lmo_top_attenuation_impossible hσ hD hmax hlo_pos hlo_mid hmid_hi
  refine ⟨⟨hstat.2.2.1, hstat.2.2.2.1, hstat.2.2.2.2⟩, ?_, ?_⟩
  · refine ⟨muonBall_max_all_ones hσ, ?_, by simp [muonSV]⟩
    intro s hs
    exact (muonBall_max_all_ones hσ).2 s (fun i => hD.op_cap s hs i)
  · intro lam delta p hlam hdel hp0 hp1
    obtain ⟨σ_star, hs0_lt, hsep⟩ := theorem15_three_band_separation hlam hdel hp0 hp1
    have hstar_pos : 0 < σ_star := lt_of_le_of_lt (by positivity) hs0_lt
    refine ⟨σ_star, hstar_pos, fun ε sigmaHi hε hε_lt hSigma_gt => ?_⟩
    have h3 := hsep ε sigmaHi hε hε_lt hSigma_gt
    exact ⟨h3.1, h3.2.2.1⟩

end Sagion
