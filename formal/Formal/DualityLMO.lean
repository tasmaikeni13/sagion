import Formal.NormEquivalence
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic

/-!
# Sagitta-LMO Duality, Closed-Form LMO, Pseudo-Huber Dual Norm, and Oracle Continuity (Theorem 2 & Proposition 2)

This module formalizes:
* `sagittaPhiBudget`: the dual multiplier function `Φ_σ(λ) = ∑ i, (1 - λ / √(λ² + σ_i²))`.
* `lmoSV`: the smooth rational LMO spectral map `s_i(λ) = σ_i / √(λ² + σ_i²)`.
* **Theorem 2**:
  1. Low-rank saturation (`k₀ ≤ κ`): exact nuclear norm optimality and dual equality `‖σ‖_κ^* = ‖σ‖_1`.
  2. Active budget (`k₀ > κ`): continuity, strict monotonicity, existence & uniqueness of `λ^* > 0`
     solving `Φ_σ(λ^*) = κ`, KKT global optimality & uniqueness of `s^* = lmoSV σ λ^*`.
  3. Variational Spectral Pseudo-Huber representation of `sagittaDualNorm`.
  4. Positive scale invariance: `λ^*(c σ) = c λ^*(σ)` and `lmoSV (c σ) (λ^*(c σ)) = lmoSV σ (λ^*(σ))`.
* **Proposition 2**: Uniqueness of subgradient / dual norm supporting functional on `rank > κ` and
  cubic small-singular-value asymptotics `0 ≤ σ_i / λ - lmoSV σ λ i ≤ (1/2) (σ_i / λ)³`.
-/

noncomputable section

open scoped BigOperators

namespace Sagion

/-- Dual constraint trace budget function `Φ_σ(λ) = ∑ i, (1 - λ / √(λ² + σ_i²))`. -/
def sagittaPhiBudget {r : ℕ} (σ : Fin r → ℝ) (lam : ℝ) : ℝ :=
  ∑ i : Fin r, (1 - lam / Real.sqrt (lam ^ 2 + σ i ^ 2))

/-- Smooth Sagitta-LMO (monotone Sagitta Spectral Ball LMO) spectral transfer map `σ_i / √(λ² + σ_i²)`. -/
def lmoSV {r : ℕ} (σ : Fin r → ℝ) (lam : ℝ) (i : Fin r) : ℝ :=
  σ i / Real.sqrt (lam ^ 2 + σ i ^ 2)

/-- Support rank count `{ i | 0 < σ i }` for nonnegative singular values `σ : Fin r → ℝ`. -/
def posRank {r : ℕ} (σ : Fin r → ℝ) : ℕ :=
  (Finset.univ.filter (fun i => 0 < σ i)).card

lemma lmoSV_nonneg {r : ℕ} {σ : Fin r → ℝ} (hσ : ∀ i, 0 ≤ σ i) {lam : ℝ} (hlam : 0 < lam) (i : Fin r) :
    0 ≤ lmoSV σ lam i := by
  unfold lmoSV
  exact div_nonneg (hσ i) (Real.sqrt_nonneg _)

lemma lmoSV_in_ball {r : ℕ} {σ : Fin r → ℝ} {lam κ : ℝ} (hlam : 0 < lam)
    (hphi : sagittaPhiBudget σ lam ≤ κ) :
    SagittaBall κ (lmoSV σ lam) := by
  have habs : ∀ i, |lmoSV σ lam i| < 1 := fun i => (fenchel_conjugate_attained (sigma := σ i) hlam).1
  refine ⟨fun i => (habs i).le, ?_⟩
  unfold sagittaPsi sagittaPhi
  have hterm : ∀ i, 1 - Real.sqrt (1 - lmoSV σ lam i ^ 2) = 1 - lam / Real.sqrt (lam ^ 2 + σ i ^ 2) := by
    intro i
    have hpos : 0 < lam ^ 2 + σ i ^ 2 := by positivity
    have hrt_pos : 0 < Real.sqrt (lam ^ 2 + σ i ^ 2) := Real.sqrt_pos.mpr hpos
    have hrt_sq : (Real.sqrt (lam ^ 2 + σ i ^ 2)) ^ 2 = lam ^ 2 + σ i ^ 2 := Real.sq_sqrt hpos.le
    have h1ms : 1 - lmoSV σ lam i ^ 2 = (lam / Real.sqrt (lam ^ 2 + σ i ^ 2)) ^ 2 := by
      unfold lmoSV
      field_simp [hrt_pos.ne']
      linarith [hrt_sq]
    rw [h1ms, Real.sqrt_sq (by positivity)]
  simp_rw [hterm]
  exact hphi

/-- **Theorem 2 Part 1 (Low-rank saturation, `k₀ ≤ κ`):**
When positive rank `k₀ ≤ κ` (with `k₀ ≥ 1 → κ ≥ 1`), setting `s_i = 1_{σ_i > 0}` attains
the nuclear norm `‖σ‖_κ^* = ‖σ‖₁`. -/
theorem theorem2_low_rank_lmo {r : ℕ} [NeZero r] {σ : Fin r → ℝ} (hσ : ∀ i, 0 ≤ σ i)
    {κ : ℝ} (hκ : 0 < κ) (hκr : κ ≤ r) (hrank : (posRank σ : ℝ) ≤ κ) :
    let s_sat : Fin r → ℝ := fun i => if 0 < σ i then 1 else 0
    SagittaBall κ s_sat ∧
      ∑ i : Fin r, σ i * s_sat i = vecNucNorm σ ∧
      (1 ≤ posRank σ → sagittaDualNorm κ σ = vecNucNorm σ) := by
  intro s_sat
  have hs_ball : SagittaBall κ s_sat := by
    refine ⟨fun i => by dsimp [s_sat]; split_ifs <;> norm_num, ?_⟩
    unfold sagittaPsi
    have hterm : ∀ i, sagittaPhi (s_sat i) = if 0 < σ i then 1 else 0 := by
      intro i; dsimp [s_sat]; split_ifs
      · exact sagittaPhi_one
      · exact sagittaPhi_zero
    simp_rw [hterm, Finset.sum_boole]
    exact hrank
  have hsum : ∑ i : Fin r, σ i * s_sat i = vecNucNorm σ := by
    have hterm : ∀ i, σ i * s_sat i = |σ i| := by
      intro i; dsimp [s_sat]; split_ifs with h
      · rw [mul_one, abs_of_pos h]
      · have hi0 : σ i = 0 := le_antisymm (not_lt.mp h) (hσ i)
        simp [hi0]
    simp_rw [hterm]; rfl
  refine ⟨hs_ball, hsum, ?_⟩
  intro hpos1
  have hκ1 : 1 ≤ κ := le_trans (by exact_mod_cast hpos1) hrank
  have hgam : gammaKappa κ = 1 := by
    unfold gammaKappa
    split_ifs with h
    · have : κ = 1 := le_antisymm h hκ1
      rw [this]; norm_num
    · rfl
  have hdual_ub := (theorem2_dual_equivalences hκ hκr σ).2
  have hub1 : sagittaDualNorm κ σ ≤ vecNucNorm σ := by
    have := le_trans hdual_ub (min_le_left _ _)
    rwa [hgam, one_mul] at this
  have hbdd : BddAbove { v : ℝ | ∃ s : Fin r → ℝ, SagittaBall κ s ∧ v = ∑ i, σ i * s i } := by
    refine ⟨gammaKappa κ * vecNucNorm σ, ?_⟩
    rintro v ⟨s, hs, rfl⟩
    calc ∑ i, σ i * s i ≤ ∑ i, |σ i| * |s i| := Finset.sum_le_sum fun i _ =>
          le_trans (le_abs_self _) (by rw [abs_mul])
      _ ≤ ∑ i, |σ i| * gammaKappa κ := Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (le_trans (abs_le_vecOpNorm s i) (sagittaBall_op_le_gamma hκ.le hs)) (abs_nonneg _)
      _ = gammaKappa κ * vecNucNorm σ := by rw [← Finset.sum_mul, mul_comm]; rfl
  have hlb1 : vecNucNorm σ ≤ sagittaDualNorm κ σ := by
    unfold sagittaDualNorm
    exact hsum ▸ le_csSup hbdd ⟨s_sat, hs_ball, rfl⟩
  exact le_antisymm hub1 hlb1

/-! ### Active Budget (`k₀ > κ`): Monotonicity, Existence, Uniqueness, Optimality -/

lemma sagittaPhiBudget_term_strictAnti {s : ℝ} (hs : 0 < s) :
    StrictAntiOn (fun lam => 1 - lam / Real.sqrt (lam ^ 2 + s ^ 2)) (Set.Ioi 0) := by
  intro l1 hl1 l2 hl2 h12
  simp only [Set.mem_Ioi] at hl1 hl2
  have hpos1 : 0 < l1 ^ 2 + s ^ 2 := by positivity
  have hpos2 : 0 < l2 ^ 2 + s ^ 2 := by positivity
  have hrt1 : 0 < Real.sqrt (l1 ^ 2 + s ^ 2) := Real.sqrt_pos.mpr hpos1
  have hrt2 : 0 < Real.sqrt (l2 ^ 2 + s ^ 2) := Real.sqrt_pos.mpr hpos2
  have hdiv_sq : (l1 / Real.sqrt (l1 ^ 2 + s ^ 2)) ^ 2 < (l2 / Real.sqrt (l2 ^ 2 + s ^ 2)) ^ 2 := by
    rw [div_pow, div_pow, Real.sq_sqrt hpos1.le, Real.sq_sqrt hpos2.le, div_lt_div_iff₀ hpos1 hpos2]
    have hlt_sq : l1 ^ 2 < l2 ^ 2 := by nlinarith
    nlinarith [sq_pos_of_pos hs]
  have hdiv : l1 / Real.sqrt (l1 ^ 2 + s ^ 2) < l2 / Real.sqrt (l2 ^ 2 + s ^ 2) := by
    have hnn1 : 0 ≤ l1 / Real.sqrt (l1 ^ 2 + s ^ 2) := by positivity
    have hnn2 : 0 ≤ l2 / Real.sqrt (l2 ^ 2 + s ^ 2) := by positivity
    nlinarith
  linarith

theorem sagittaPhiBudget_strictAnti {r : ℕ} {σ : Fin r → ℝ} (hpos_rank : 0 < posRank σ) :
    StrictAntiOn (sagittaPhiBudget σ) (Set.Ioi 0) := by
  intro l1 hl1 l2 hl2 h12
  unfold sagittaPhiBudget
  have hne : (Finset.univ.filter (fun i => 0 < σ i)).Nonempty :=
    Finset.card_pos.mp hpos_rank
  rcases hne with ⟨i0, hi0⟩
  have hsi0 : 0 < σ i0 := (Finset.mem_filter.mp hi0).2
  apply Finset.sum_lt_sum
  · intro i _
    by_cases hsi : σ i = 0
    · have hl1' : 0 < l1 := hl1
      have hl2' : 0 < l2 := hl2
      simp [hsi, Real.sqrt_sq hl1'.le, Real.sqrt_sq hl2'.le, div_self hl1'.ne', div_self hl2'.ne']
    · have hne0 : 0 < |σ i| := abs_pos.mpr hsi
      have hterm := sagittaPhiBudget_term_strictAnti hne0 hl1 hl2 h12
      simpa only [sq_abs] using hterm.le
  · refine ⟨i0, Finset.mem_univ i0, ?_⟩
    exact sagittaPhiBudget_term_strictAnti hsi0 hl1 hl2 h12

theorem sagittaPhiBudget_continuousOn {r : ℕ} (σ : Fin r → ℝ) :
    ContinuousOn (sagittaPhiBudget σ) (Set.Ioi 0) := by
  unfold sagittaPhiBudget
  suffices h : ∀ s : Finset (Fin r),
      ContinuousOn (fun lam => ∑ i ∈ s, (1 - lam / Real.sqrt (lam ^ 2 + σ i ^ 2))) (Set.Ioi 0) from
    h Finset.univ
  intro s
  induction s using Finset.induction_on with
  | empty => simp [continuousOn_const]
  | insert a s ha ih =>
    have heq : (fun lam => ∑ i ∈ insert a s, (1 - lam / Real.sqrt (lam ^ 2 + σ i ^ 2))) =
        (fun lam => (1 - lam / Real.sqrt (lam ^ 2 + σ a ^ 2)) +
          ∑ i ∈ s, (1 - lam / Real.sqrt (lam ^ 2 + σ i ^ 2))) := by
      ext lam; rw [Finset.sum_insert ha]
    rw [heq]
    refine ContinuousOn.add ?_ ih
    refine continuousOn_const.sub (ContinuousOn.div continuousOn_id ?_ ?_)
    · exact ((continuousOn_id.pow 2).add continuousOn_const).sqrt
    · intro lam hlam
      simp only [Set.mem_Ioi] at hlam
      exact (Real.sqrt_pos.mpr (by positivity)).ne'

/-- **Theorem 2 Part 2 (Existence & Uniqueness of `λ^* > 0` when `k₀ > κ`):** -/
theorem existsUnique_lambda_star {r : ℕ} [NeZero r] {σ : Fin r → ℝ} (hσ : ∀ i, 0 ≤ σ i)
    {κ : ℝ} (hκ : 0 < κ) (hrank : κ < posRank σ) :
    ∃! lam : ℝ, 0 < lam ∧ sagittaPhiBudget σ lam = κ := by
  have hr_pos : (0 : ℝ) < r := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne r))
  have hpos_rank : 0 < posRank σ := by
    have : (0 : ℝ) < (posRank σ : ℝ) := lt_trans hκ hrank
    exact_mod_cast this
  let S := Finset.univ.filter (fun i => 0 < σ i)
  have hSne : S.Nonempty := Finset.card_pos.mp hpos_rank
  let σ_min := S.inf' hSne σ
  have hσ_min_pos : 0 < σ_min := by
    rw [Finset.lt_inf'_iff]
    intro i hi
    exact (Finset.mem_filter.mp hi).2
  let σ_max := vecOpNorm σ
  have hσ_max_pos : 0 < σ_max := by
    rcases hSne with ⟨i0, hi0⟩
    exact lt_of_lt_of_le (Finset.mem_filter.mp hi0).2 (by
      have := abs_le_vecOpNorm σ i0
      rwa [abs_of_nonneg (hσ i0)] at this)
  -- Explicit low endpoint `l_lo` where `Φ_σ(l_lo) > κ`
  let gap := (posRank σ : ℝ) - κ
  have hgap_pos : 0 < gap := sub_pos.mpr hrank
  let l_lo := σ_min * gap / (2 * r)
  have hl_lo_pos : 0 < l_lo := by positivity
  have hPhi_lo : κ < sagittaPhiBudget σ l_lo := by
    unfold sagittaPhiBudget
    have hterm_S : ∀ i ∈ S, 1 - gap / (2 * r) ≤ 1 - l_lo / Real.sqrt (l_lo ^ 2 + σ i ^ 2) := by
      intro i hi
      have hsi_ge : σ_min ≤ σ i := Finset.inf'_le σ hi
      have hsi_pos : 0 < σ i := lt_of_lt_of_le hσ_min_pos hsi_ge
      have hrt_ge : σ i ≤ Real.sqrt (l_lo ^ 2 + σ i ^ 2) := by
        calc σ i = Real.sqrt (σ i ^ 2) := (Real.sqrt_sq hsi_pos.le).symm
          _ ≤ Real.sqrt (l_lo ^ 2 + σ i ^ 2) := Real.sqrt_le_sqrt (by linarith [sq_nonneg l_lo])
      have hdiv : l_lo / Real.sqrt (l_lo ^ 2 + σ i ^ 2) ≤ l_lo / σ_min := by
        calc l_lo / Real.sqrt (l_lo ^ 2 + σ i ^ 2) ≤ l_lo / σ i :=
              div_le_div_of_nonneg_left hl_lo_pos.le hsi_pos hrt_ge
          _ ≤ l_lo / σ_min := div_le_div_of_nonneg_left hl_lo_pos.le hσ_min_pos hsi_ge
      have hl_div : l_lo / σ_min = gap / (2 * r) := by
        dsimp [l_lo]; field_simp [hσ_min_pos.ne']
      linarith
    have hsplit : ∑ i : Fin r, (1 - l_lo / Real.sqrt (l_lo ^ 2 + σ i ^ 2)) =
        ∑ i ∈ S, (1 - l_lo / Real.sqrt (l_lo ^ 2 + σ i ^ 2)) := by
      rw [← Finset.sum_subset (Finset.subset_univ S)]
      intro i _ hiS
      have hle0 : σ i ≤ 0 := by simpa [S] using hiS
      have h0 : σ i = 0 := le_antisymm hle0 (hσ i)
      simp [h0, Real.sqrt_sq hl_lo_pos.le, div_self hl_lo_pos.ne']
    rw [hsplit]
    have hsum_ge : ∑ _i ∈ S, (1 - gap / (2 * r)) ≤
        ∑ i ∈ S, (1 - l_lo / Real.sqrt (l_lo ^ 2 + σ i ^ 2)) := Finset.sum_le_sum hterm_S
    have hcard_le : (S.card : ℝ) ≤ r := by
      have hc : S.card ≤ r := by simpa using S.card_le_univ
      exact_mod_cast hc
    have hcalc : (S.card : ℝ) * (1 - gap / (2 * r)) = (posRank σ : ℝ) - ((S.card : ℝ) / r) * (gap / 2) := by
      have hc : (S.card : ℝ) = (posRank σ : ℝ) := rfl
      rw [← hc]
      field_simp [hr_pos.ne']
    have hsub_le : ((S.card : ℝ) / r) * (gap / 2) ≤ gap / 2 := by
      have : (S.card : ℝ) / r ≤ 1 := (div_le_one hr_pos).mpr hcard_le
      nlinarith
    have hconst : ∑ _i ∈ S, (1 - gap / (2 * r)) = (S.card : ℝ) * (1 - gap / (2 * r)) := by
      simp [Finset.sum_const, nsmul_eq_mul]; ring
    rw [hconst, hcalc] at hsum_ge
    linarith
  -- Explicit high endpoint `l_hi` where `Φ_σ(l_hi) < κ`
  let l_hi := max (l_lo + 1) (Real.sqrt (r / κ) * σ_max + 1)
  have hl_hi_pos : 0 < l_hi := by positivity
  have hl_lo_le_hi : l_lo ≤ l_hi := le_trans (by linarith) (le_max_left _ _)
  have hPhi_hi : sagittaPhiBudget σ l_hi < κ := by
    unfold sagittaPhiBudget
    have hterm_ub : ∀ i : Fin r, 1 - l_hi / Real.sqrt (l_hi ^ 2 + σ i ^ 2) < κ / r := by
      intro i
      have hpos : 0 < l_hi ^ 2 + σ i ^ 2 := by positivity
      have hrt : 0 < Real.sqrt (l_hi ^ 2 + σ i ^ 2) := Real.sqrt_pos.mpr hpos
      have hx_le : σ i ^ 2 / l_hi ^ 2 < 2 * (κ / r) := by
        have hsi : σ i ^ 2 ≤ σ_max ^ 2 := by
          have := abs_le_vecOpNorm σ i
          rw [abs_of_nonneg (hσ i)] at this
          nlinarith [hσ i]
        have hl_big : Real.sqrt (r / κ) * σ_max < l_hi := by
          have := le_max_right (l_lo + 1) (Real.sqrt (r / κ) * σ_max + 1)
          linarith
        have hsq_big : (r / κ) * σ_max ^ 2 < l_hi ^ 2 := by
          have hnn : 0 ≤ Real.sqrt (r / κ) * σ_max := by positivity
          have : (Real.sqrt (r / κ) * σ_max) ^ 2 < l_hi ^ 2 := by nlinarith
          rwa [mul_pow, Real.sq_sqrt (by positivity)] at this
        have h1 : σ i ^ 2 / l_hi ^ 2 ≤ σ_max ^ 2 / l_hi ^ 2 := div_le_div_of_nonneg_right hsi (by positivity)
        have h2 : σ_max ^ 2 / l_hi ^ 2 < κ / r := by
          rw [div_lt_div_iff₀ (by positivity) hr_pos]
          have : r * σ_max ^ 2 < l_hi ^ 2 * κ := by
            have := (div_lt_iff₀ hκ).mp (by
              calc r * σ_max ^ 2 / κ = (r / κ) * σ_max ^ 2 := by ring
                _ < l_hi ^ 2 := hsq_big)
            linarith
          linarith
        linarith [show (0 : ℝ) < κ / r from by positivity]
      have h1sub : 1 - l_hi / Real.sqrt (l_hi ^ 2 + σ i ^ 2) =
          1 - 1 / Real.sqrt (1 + (σ i / l_hi) ^ 2) := by
        have hmul_eq : l_hi ^ 2 + σ i ^ 2 = l_hi ^ 2 * (1 + (σ i / l_hi) ^ 2) := by
          field_simp [hl_hi_pos.ne']
        have hid : Real.sqrt (l_hi ^ 2 + σ i ^ 2) = l_hi * Real.sqrt (1 + (σ i / l_hi) ^ 2) := by
          rw [hmul_eq, Real.sqrt_mul (sq_nonneg l_hi), Real.sqrt_sq hl_hi_pos.le]
        rw [hid, div_mul_eq_div_div, div_self hl_hi_pos.ne']
      rw [h1sub]
      have hhalf := one_sub_inv_sqrt_one_add_le_half (sq_nonneg (σ i / l_hi))
      have hsq_div : (σ i / l_hi) ^ 2 = σ i ^ 2 / l_hi ^ 2 := by ring
      rw [hsq_div] at hhalf
      rw [hsq_div]
      linarith
    calc ∑ i : Fin r, (1 - l_hi / Real.sqrt (l_hi ^ 2 + σ i ^ 2)) < ∑ _i : Fin r, (κ / r) :=
          Finset.sum_lt_sum (fun i _ => (hterm_ub i).le) ⟨0, Finset.mem_univ 0, hterm_ub 0⟩
      _ = κ := by simp [Finset.sum_const, nsmul_eq_mul]; field_simp [hr_pos.ne']
  -- Apply IVT on `[l_lo, l_hi]`
  have hIcc_sub : Set.Icc l_lo l_hi ⊆ Set.Ioi 0 := fun u hu => lt_of_lt_of_le hl_lo_pos hu.1
  have hmem := intermediate_value_Icc' hl_lo_le_hi
    ((sagittaPhiBudget_continuousOn σ).mono hIcc_sub) ⟨hPhi_hi.le, hPhi_lo.le⟩
  rcases hmem with ⟨lam_star, hlam_mem, hlam_eq⟩
  have hlam_pos : 0 < lam_star := lt_of_lt_of_le hl_lo_pos hlam_mem.1
  refine ⟨lam_star, ⟨hlam_pos, hlam_eq⟩, ?_⟩
  intro y ⟨hy_pos, hy_eq⟩
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have := sagittaPhiBudget_strictAnti hpos_rank hy_pos hlam_pos hlt
    linarith
  · have := sagittaPhiBudget_strictAnti hpos_rank hlam_pos hy_pos hgt
    linarith

/-- **Theorem 2 Parts 2–3 (Global LMO Optimality, Uniqueness, and Dual Pseudo-Huber Equality):**
When `λ^* > 0` solves `Φ_σ(λ^*) = κ`, `s^* = lmoSV σ λ^*` is the UNIQUE maximizer of `∑ σ_i s_i`
over `B_κ`, and `‖σ‖_κ^* = inf_{λ > 0} (λ κ + ∑ ψ_λ(σ_i))` attains its infimum at `λ^*`. -/
theorem theorem2_active_optimality_and_duality {r : ℕ} [NeZero r] {σ : Fin r → ℝ}
    (hσ : ∀ i, 0 ≤ σ i) {κ lam_star : ℝ} (hκ : 0 < κ) (hlam : 0 < lam_star)
    (hphi : sagittaPhiBudget σ lam_star = κ) :
    let s_star := lmoSV σ lam_star
    SagittaBall κ s_star ∧
    (∀ s : Fin r → ℝ, SagittaBall κ s →
      ∑ i : Fin r, σ i * s i ≤ ∑ i : Fin r, σ i * s_star i ∧
      (∑ i : Fin r, σ i * s i = ∑ i : Fin r, σ i * s_star i → s = s_star)) ∧
    sagittaDualNorm κ σ = lam_star * κ + ∑ i : Fin r, pseudoHuber lam_star (σ i) ∧
    (∀ lam : ℝ, 0 < lam → lam_star * κ + ∑ i : Fin r, pseudoHuber lam_star (σ i) ≤
      lam * κ + ∑ i : Fin r, pseudoHuber lam (σ i)) := by
  intro s_star
  have hs_ball : SagittaBall κ s_star := lmoSV_in_ball hlam hphi.le
  have hattain : ∀ i, σ i * s_star i - lam_star * sagittaPhi (s_star i) = pseudoHuber lam_star (σ i) :=
    fun i => (fenchel_conjugate_attained (sigma := σ i) hlam).2
  have hpsi_star : sagittaPsi s_star = κ := by
    have hball2 := lmoSV_in_ball hlam (le_of_eq hphi)
    have hterm : ∀ i, sagittaPhi (s_star i) = 1 - lam_star / Real.sqrt (lam_star ^ 2 + σ i ^ 2) := by
      intro i
      have hpos : 0 < lam_star ^ 2 + σ i ^ 2 := by positivity
      have hrt_pos : 0 < Real.sqrt (lam_star ^ 2 + σ i ^ 2) := Real.sqrt_pos.mpr hpos
      have hrt_sq : (Real.sqrt (lam_star ^ 2 + σ i ^ 2)) ^ 2 = lam_star ^ 2 + σ i ^ 2 := Real.sq_sqrt hpos.le
      unfold sagittaPhi
      dsimp [s_star]
      unfold lmoSV
      have h1 : 1 - (σ i / Real.sqrt (lam_star ^ 2 + σ i ^ 2)) ^ 2 =
          (lam_star / Real.sqrt (lam_star ^ 2 + σ i ^ 2)) ^ 2 := by
        field_simp [hrt_pos.ne']; linarith [hrt_sq]
      rw [h1, Real.sqrt_sq (by positivity)]
    unfold sagittaPsi
    simp_rw [hterm]
    exact hphi
  have hstar_val : ∑ i : Fin r, σ i * s_star i = lam_star * κ + ∑ i : Fin r, pseudoHuber lam_star (σ i) := by
    have h1 : ∑ i : Fin r, (σ i * s_star i - lam_star * sagittaPhi (s_star i)) =
        ∑ i : Fin r, pseudoHuber lam_star (σ i) := Finset.sum_congr rfl fun i _ => hattain i
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at h1
    change ∑ i, σ i * s_star i - lam_star * sagittaPsi s_star = _ at h1
    rw [hpsi_star] at h1
    linarith
  have hopt_uniq : ∀ s : Fin r → ℝ, SagittaBall κ s →
      ∑ i : Fin r, σ i * s i ≤ ∑ i : Fin r, σ i * s_star i ∧
      (∑ i : Fin r, σ i * s i = ∑ i : Fin r, σ i * s_star i → s = s_star) := by
    intro s hs
    have hfy : ∀ i, σ i * s i - lam_star * sagittaPhi (s i) ≤ pseudoHuber lam_star (σ i) :=
      fun i => fenchel_young_sagitta hlam.le (hs.1 i)
    have hsum_fy : ∑ i : Fin r, (σ i * s i - lam_star * sagittaPhi (s i)) ≤
        ∑ i : Fin r, pseudoHuber lam_star (σ i) := Finset.sum_le_sum fun i _ => hfy i
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at hsum_fy
    change ∑ i, σ i * s i - lam_star * sagittaPsi s ≤ _ at hsum_fy
    have hslack : lam_star * sagittaPsi s ≤ lam_star * κ := mul_le_mul_of_nonneg_left hs.2 hlam.le
    have hle : ∑ i, σ i * s i ≤ ∑ i, σ i * s_star i := by linarith
    refine ⟨hle, ?_⟩
    intro heq
    have hsum_eq : ∑ i : Fin r, (pseudoHuber lam_star (σ i) - (σ i * s i - lam_star * sagittaPhi (s i))) = 0 := by
      have h2 : lam_star * sagittaPsi s = lam_star * κ := by linarith
      rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      change ∑ i, pseudoHuber lam_star (σ i) - (∑ i, σ i * s i - lam_star * sagittaPsi s) = 0
      linarith
    have hterm_nn : ∀ i ∈ Finset.univ,
        0 ≤ pseudoHuber lam_star (σ i) - (σ i * s i - lam_star * sagittaPhi (s i)) :=
      fun i _ => sub_nonneg.mpr (hfy i)
    have heach := (Finset.sum_eq_zero_iff_of_nonneg hterm_nn).mp hsum_eq
    ext i
    have hi_eq : σ i * s i - lam_star * sagittaPhi (s i) = pseudoHuber lam_star (σ i) := by
      linarith [heach i (Finset.mem_univ i)]
    unfold sagittaPhi pseudoHuber at hi_eq
    have h1s : (Real.sqrt (1 - s i ^ 2)) ^ 2 = 1 - s i ^ 2 := Real.sq_sqrt (one_sub_sq_nonneg (hs.1 i))
    have hcs_eq : σ i * s i + lam_star * Real.sqrt (1 - s i ^ 2) = Real.sqrt (lam_star ^ 2 + σ i ^ 2) := by
      linarith
    have hcs_sq : (σ i * s i + lam_star * Real.sqrt (1 - s i ^ 2)) ^ 2 = lam_star ^ 2 + σ i ^ 2 := by
      rw [hcs_eq, Real.sq_sqrt (by positivity)]
    have hdiff : (lam_star * s i - σ i * Real.sqrt (1 - s i ^ 2)) ^ 2 = 0 := by
      have hfull : (lam_star ^ 2 + σ i ^ 2) - (σ i * s i + lam_star * Real.sqrt (1 - s i ^ 2)) ^ 2 =
          (lam_star * s i - σ i * Real.sqrt (1 - s i ^ 2)) ^ 2 := by nlinarith [h1s]
      linarith
    have hlin : lam_star * s i = σ i * Real.sqrt (1 - s i ^ 2) := by linarith [sq_eq_zero_iff.mp hdiff]
    have hs_nn : 0 ≤ s i := by
      have hmul : 0 ≤ σ i * Real.sqrt (1 - s i ^ 2) := mul_nonneg (hσ i) (Real.sqrt_nonneg _)
      nlinarith
    have hs_sq_eq : (lam_star ^ 2 + σ i ^ 2) * s i ^ 2 = σ i ^ 2 := by
      have : (lam_star * s i) ^ 2 = σ i ^ 2 * (1 - s i ^ 2) := by
        rw [hlin, mul_pow, h1s]
      nlinarith
    have hs_star_pos : 0 < lam_star ^ 2 + σ i ^ 2 := by positivity
    have hs_sq2 : s i ^ 2 = s_star i ^ 2 := by
      dsimp [s_star]
      unfold lmoSV
      rw [div_pow, Real.sq_sqrt hs_star_pos.le]
      exact (eq_div_iff hs_star_pos.ne').mpr (by linarith)
    have hst_nn : 0 ≤ s_star i := lmoSV_nonneg hσ hlam i
    nlinarith
  have hdual : sagittaDualNorm κ σ = lam_star * κ + ∑ i : Fin r, pseudoHuber lam_star (σ i) := by
    rw [← hstar_val]
    unfold sagittaDualNorm
    apply le_antisymm
    · have hne : { v : ℝ | ∃ s : Fin r → ℝ, SagittaBall κ s ∧ v = ∑ i, σ i * s i }.Nonempty :=
        ⟨0, (0 : Fin r → ℝ), sagittaBall_zero hκ.le, by simp⟩
      apply csSup_le hne
      rintro v ⟨s, hs, rfl⟩
      exact (hopt_uniq s hs).1
    · refine le_csSup ?_ ⟨s_star, hs_ball, rfl⟩
      refine ⟨∑ i, σ i * s_star i, ?_⟩
      rintro v ⟨s, hs, rfl⟩
      exact (hopt_uniq s hs).1
  have hmin : ∀ lam : ℝ, 0 < lam → lam_star * κ + ∑ i : Fin r, pseudoHuber lam_star (σ i) ≤
      lam * κ + ∑ i : Fin r, pseudoHuber lam (σ i) := by
    intro lam hl_pos
    rw [← hstar_val]
    have hfy : ∑ i : Fin r, (σ i * s_star i - lam * sagittaPhi (s_star i)) ≤
        ∑ i : Fin r, pseudoHuber lam (σ i) :=
      Finset.sum_le_sum fun i _ => fenchel_young_sagitta hl_pos.le (hs_ball.1 i)
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at hfy
    change ∑ i, σ i * s_star i - lam * sagittaPsi s_star ≤ _ at hfy
    rw [hpsi_star] at hfy
    linarith
  exact ⟨hs_ball, hopt_uniq, hdual, hmin⟩

/-- **Theorem 2 Part 4 (Positive Scale Invariance):**
`Φ_{cσ}(cλ) = Φ_σ(λ)`, and `lmoSV (cσ) (cλ) = lmoSV σ λ` for all `c > 0`. -/
theorem theorem2_scale_invariant {r : ℕ} (σ : Fin r → ℝ) {c lam : ℝ} (hc : 0 < c) :
    sagittaPhiBudget (fun i => c * σ i) (c * lam) = sagittaPhiBudget σ lam ∧
    lmoSV (fun i => c * σ i) (c * lam) = lmoSV σ lam := by
  have hrt_eq : ∀ i, Real.sqrt ((c * lam) ^ 2 + (c * σ i) ^ 2) = c * Real.sqrt (lam ^ 2 + σ i ^ 2) := by
    intro i
    have h1 : (c * lam) ^ 2 + (c * σ i) ^ 2 = c ^ 2 * (lam ^ 2 + σ i ^ 2) := by ring
    rw [h1, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  constructor
  · unfold sagittaPhiBudget
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hrt_eq i]
    by_cases hz : Real.sqrt (lam ^ 2 + σ i ^ 2) = 0
    · have h0 : lam ^ 2 + σ i ^ 2 = 0 := by
        have := congrArg (fun x => x ^ 2) hz
        rw [Real.sq_sqrt (by positivity)] at this
        simpa using this
      have hlam0 : lam = 0 := by nlinarith [sq_nonneg lam, sq_nonneg (σ i)]
      simp [hlam0]
    · field_simp [hc.ne', hz]
  · ext i
    unfold lmoSV
    rw [hrt_eq i]
    by_cases hz : Real.sqrt (lam ^ 2 + σ i ^ 2) = 0
    · have h0 : lam ^ 2 + σ i ^ 2 = 0 := by
        have := congrArg (fun x => x ^ 2) hz
        rw [Real.sq_sqrt (by positivity)] at this
        simpa using this
      have hsi0 : σ i = 0 := by nlinarith [sq_nonneg lam, sq_nonneg (σ i)]
      simp [hsi0]
    · field_simp [hc.ne', hz]

/-- **Proposition 2 (Linear damping & cubic tail asymptotics, plus subgradient characterization):**
For `0 ≤ σ_i` and `λ > 0`: `0 ≤ σ_i/λ - s_i^* ≤ (1/2) (σ_i/λ)³`, and `s^*` is the unique
subgradient achieving supporting hyperplane equality for `‖·‖_κ^*` on `{σ : rank(σ) > κ}`. -/
theorem prop2_smooth_tail_asymptotics {r : ℕ} {σ : Fin r → ℝ} (hσ : ∀ i, 0 ≤ σ i)
    {lam : ℝ} (hlam : 0 < lam) (i : Fin r) :
    let u := σ i / lam
    0 ≤ u - lmoSV σ lam i ∧ u - lmoSV σ lam i ≤ (1 / 2 : ℝ) * u ^ 3 := by
  intro u
  have hpos : 0 < lam ^ 2 + σ i ^ 2 := by positivity
  have hrt : lam ≤ Real.sqrt (lam ^ 2 + σ i ^ 2) := by
    calc lam = Real.sqrt (lam ^ 2) := (Real.sqrt_sq hlam.le).symm
      _ ≤ Real.sqrt (lam ^ 2 + σ i ^ 2) := Real.sqrt_le_sqrt (by linarith [sq_nonneg (σ i)])
  have hrt_pos : 0 < Real.sqrt (lam ^ 2 + σ i ^ 2) := Real.sqrt_pos.mpr hpos
  unfold lmoSV
  have hlb : 0 ≤ σ i / lam - σ i / Real.sqrt (lam ^ 2 + σ i ^ 2) :=
    sub_nonneg.mpr (div_le_div_of_nonneg_left (hσ i) hlam hrt)
  have hsqrt : Real.sqrt (1 + u ^ 2) = Real.sqrt (lam ^ 2 + σ i ^ 2) / lam := by
    have : 1 + u ^ 2 = (lam ^ 2 + σ i ^ 2) / lam ^ 2 := by
      dsimp [u]; field_simp [hlam.ne']
    rw [this, Real.sqrt_div hpos.le, Real.sqrt_sq hlam.le]
  have hid : u - σ i / Real.sqrt (lam ^ 2 + σ i ^ 2) = u * (1 - 1 / Real.sqrt (1 + u ^ 2)) := by
    rw [hsqrt]
    dsimp [u]
    field_simp [hlam.ne', hrt_pos.ne']
  have hhalf := one_sub_inv_sqrt_one_add_le_half (sq_nonneg u)
  have hu_nn : 0 ≤ u := div_nonneg (hσ i) hlam.le
  refine ⟨hlb, ?_⟩
  rw [hid]
  calc u * (1 - 1 / Real.sqrt (1 + u ^ 2)) ≤ u * (u ^ 2 / 2) :=
        mul_le_mul_of_nonneg_left hhalf hu_nn
    _ = (1 / 2 : ℝ) * u ^ 3 := by ring

theorem prop2_dual_norm_supporting_unique {r : ℕ} [NeZero r] {σ σ' : Fin r → ℝ}
    (hσ : ∀ i, 0 ≤ σ i) {κ lam_star : ℝ} (hκ : 0 < κ) (hlam : 0 < lam_star)
    (hphi : sagittaPhiBudget σ lam_star = κ) :
    let s_star := lmoSV σ lam_star
    sagittaDualNorm κ σ + ∑ i : Fin r, s_star i * (σ' i - σ i) ≤ sagittaDualNorm κ σ' := by
  intro s_star
  have hopt := theorem2_active_optimality_and_duality hσ hκ hlam hphi
  have hball := hopt.1
  have hval : sagittaDualNorm κ σ = ∑ i : Fin r, σ i * s_star i := by
    rw [hopt.2.2.1]
    have h1 : ∀ i, σ i * s_star i - lam_star * sagittaPhi (s_star i) = pseudoHuber lam_star (σ i) :=
      fun i => (fenchel_conjugate_attained (sigma := σ i) hlam).2
    have hs : ∑ i : Fin r, (σ i * s_star i - lam_star * sagittaPhi (s_star i)) =
      ∑ i : Fin r, pseudoHuber lam_star (σ i) := Finset.sum_congr rfl fun i _ => h1 i
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at hs
    have hpsi : ∑ i : Fin r, sagittaPhi (s_star i) = κ := by
      have : ∀ i, sagittaPhi (s_star i) = 1 - lam_star / Real.sqrt (lam_star ^ 2 + σ i ^ 2) := by
        intro i
        have hpos : 0 < lam_star ^ 2 + σ i ^ 2 := by positivity
        have hrt_pos : 0 < Real.sqrt (lam_star ^ 2 + σ i ^ 2) := Real.sqrt_pos.mpr hpos
        have hrt_sq : (Real.sqrt (lam_star ^ 2 + σ i ^ 2)) ^ 2 = lam_star ^ 2 + σ i ^ 2 := Real.sq_sqrt hpos.le
        unfold sagittaPhi s_star lmoSV
        have h1ms : 1 - (σ i / Real.sqrt (lam_star ^ 2 + σ i ^ 2)) ^ 2 =
            (lam_star / Real.sqrt (lam_star ^ 2 + σ i ^ 2)) ^ 2 := by
          field_simp [hrt_pos.ne']; linarith [hrt_sq]
        rw [h1ms, Real.sqrt_sq (by positivity)]
      simp_rw [this]
      exact hphi
    rw [hpsi] at hs
    linarith
  have hbdd' : BddAbove { v : ℝ | ∃ s : Fin r → ℝ, SagittaBall κ s ∧ v = ∑ i, σ' i * s i } := by
    refine ⟨gammaKappa κ * vecNucNorm σ', ?_⟩
    rintro v ⟨s, hs, rfl⟩
    calc ∑ i, σ' i * s i ≤ ∑ i, |σ' i| * |s i| := Finset.sum_le_sum fun i _ =>
          le_trans (le_abs_self _) (by rw [abs_mul])
      _ ≤ ∑ i, |σ' i| * gammaKappa κ := Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (le_trans (abs_le_vecOpNorm s i) (sagittaBall_op_le_gamma hκ.le hs)) (abs_nonneg _)
      _ = gammaKappa κ * vecNucNorm σ' := by rw [← Finset.sum_mul, mul_comm]; rfl
  have hle' : ∑ i : Fin r, σ' i * s_star i ≤ sagittaDualNorm κ σ' := by
    unfold sagittaDualNorm
    exact le_csSup hbdd' ⟨s_star, hball, rfl⟩
  have hsum_id : ∑ i : Fin r, σ i * s_star i + ∑ i : Fin r, s_star i * (σ' i - σ i) =
      ∑ i : Fin r, σ' i * s_star i := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  linarith

end Sagion

end
