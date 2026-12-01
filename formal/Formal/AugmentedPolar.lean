import Formal.DualityLMO
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Matrix.Block
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic

/-!
# Augmented Polar Identity, Quintic FANS, Schatten-8 Normalization, and Non-Negative Denominator
(Theorems 3, 4, 10, and 11)

This module formalizes:
* **Theorem 3 (Augmented Polar Identity)**: block matrix Gram identity `G_augᵀ * G_aug = Gᵀ * G + λ² I`,
  orthogonality preservation `U₁ᵀ U₁ + U₂ᵀ U₂ = I`, and singular-value correspondence with `Φ_G(λ)`.
* **Theorem 4 (Quintic FANS)**: exact algebraic factorization `1 - q(u) = (1/8)(1-u)³(8+9u+3u²)`,
  monotonicity & spectral feasibility `[μ₀, 1]` under arbitrary `k` iterates, cubic bound `≤ (5/2) e³`,
  initial growth `q(u) ≥ (5/4) u` on `[0, 1/√2]`, `K₁ + K₂` complexity bound, and MAC counts (`31 r³` & `42 r³ < 45 r³`).
* **Theorem 10 (Stage 1B Schatten-8 Envelope)**: `‖G_n‖_op² ≤ U_8 := min 1 (‖S₂‖_F^{1/2})`,
  two-sided sharpness ratio `≤ min(r^{1/8}, srank(G)^{1/8})`, and Step-0 Gram matrix reuse identity.
* **Theorem 11 (Stage 1B Non-Negative Denominator)**: `d_K = ∑ c_i x_i² ≥ 0` unconditionally for `u_i ≥ 0`,
  exact match `∑ (c_i - c_i³)` at `u_i = 1`, and concrete minimax overshoot witness where `c - c³ < 0 < c x²`.
-/

noncomputable section

open scoped BigOperators Matrix

namespace Sagion

/-! ### Theorem 3: Augmented Polar Identity -/

/-- Block augmented matrix `[G ; λ I_r]` indexed over `Fin m ⊕ Fin r` by `Fin r`. -/
def augmentedMatrix {m r : ℕ} (G : Matrix (Fin m) (Fin r) ℝ) (lam : ℝ) :
    Matrix (Fin m ⊕ Fin r) (Fin r) ℝ :=
  Matrix.of fun row j => match row with
    | Sum.inl i => G i j
    | Sum.inr i => if i = j then lam else 0

/-- **Theorem 3 (Block Gram Matrix Identity):**
`[G ; λ I_r]ᵀ * [G ; λ I_r] = Gᵀ * G + λ² I_r`. -/
theorem augmented_matrix_gram_identity {m r : ℕ} (G : Matrix (Fin m) (Fin r) ℝ) (lam : ℝ) :
    (augmentedMatrix G lam)ᵀ * augmentedMatrix G lam =
      Gᵀ * G + (lam ^ 2) • (1 : Matrix (Fin r) (Fin r) ℝ) := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.transpose_apply, augmentedMatrix, Matrix.of_apply,
    Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, Fintype.sum_sum_type]
  have hlow : ∑ k : Fin r, (if k = i then lam else 0) * (if k = j then lam else 0) =
      lam ^ 2 * (if i = j then 1 else 0) := by
    by_cases hij : i = j
    · subst hij
      simp only [ite_true, mul_one]
      have hterm : ∀ k : Fin r, (if k = i then lam else 0) * (if k = i then lam else 0) =
          if k = i then lam ^ 2 else 0 := fun k => by split_ifs <;> ring
      simp_rw [hterm, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    · simp only [hij, ite_false, mul_zero]
      apply Finset.sum_eq_zero
      intro k _
      by_cases hki : k = i
      · subst hki; simp [hij]
      · simp [hki]
  rw [hlow]

/-- **Theorem 3 (Polar Orthogonality via Preconditioned Matrix Square Root):**
If `H` satisfies `Hᵀ * (Gᵀ * G + λ² I) * H = I`, then `U₁ = G * H` and `U₂ = λ H` form an orthonormal block pair `U₁ᵀ U₁ + U₂ᵀ U₂ = I`. -/
theorem augmented_polar_block_orthogonality {m r : ℕ}
    (G : Matrix (Fin m) (Fin r) ℝ) (lam : ℝ) (H : Matrix (Fin r) (Fin r) ℝ)
    (hH : Hᵀ * (Gᵀ * G + (lam ^ 2) • (1 : Matrix (Fin r) (Fin r) ℝ)) * H = 1) :
    let U1 := G * H
    let U2 := lam • H
    U1ᵀ * U1 + U2ᵀ * U2 = 1 := by
  intro U1 U2
  have hid : U1ᵀ * U1 + U2ᵀ * U2 = Hᵀ * (Gᵀ * G + (lam ^ 2) • (1 : Matrix (Fin r) (Fin r) ℝ)) * H := by
    dsimp [U1, U2]
    simp only [Matrix.transpose_mul, Matrix.transpose_smul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.mul_assoc, Matrix.mul_add, Matrix.add_mul, Matrix.mul_one, Matrix.one_mul, smul_smul]
    congr 1
    ext i j
    simp [smul_eq_mul, mul_comm, mul_left_comm, mul_assoc, sq]
  rw [hid, hH]

/-- **Theorem 3 (Singular-Value Exact Block Formulas):**
The upper polar block has singular values `σ_i / √(σ_i² + λ²)`, lower block `λ / √(σ_i² + λ²)`,
unit sum of squares, and `r - tr(U₂) = Φ_G(λ)`. -/
theorem augmented_polar_sv_identity {r : ℕ} (σ : Fin r → ℝ) {lam : ℝ} (hlam : 0 < lam) :
    let c := fun i : Fin r => lam / Real.sqrt (σ i ^ 2 + lam ^ 2)
    (∀ i, lmoSV σ lam i ^ 2 + c i ^ 2 = 1) ∧
    (∀ i, lam ≤ Real.sqrt (σ i ^ 2 + lam ^ 2)) ∧
    (r : ℝ) - ∑ i : Fin r, c i = sagittaPhiBudget σ lam := by
  intro c
  have hrt_ge : ∀ i, lam ≤ Real.sqrt (σ i ^ 2 + lam ^ 2) := fun i => by
    calc lam = Real.sqrt (lam ^ 2) := (Real.sqrt_sq hlam.le).symm
      _ ≤ Real.sqrt (σ i ^ 2 + lam ^ 2) := Real.sqrt_le_sqrt (by linarith [sq_nonneg (σ i)])
  have hunit : ∀ i, lmoSV σ lam i ^ 2 + c i ^ 2 = 1 := by
    intro i
    have hpos : 0 < lam ^ 2 + σ i ^ 2 := by positivity
    have hpos' : 0 < σ i ^ 2 + lam ^ 2 := by linarith
    have hrt_sq : Real.sqrt (lam ^ 2 + σ i ^ 2) ^ 2 = lam ^ 2 + σ i ^ 2 := Real.sq_sqrt hpos.le
    have hcomm : Real.sqrt (σ i ^ 2 + lam ^ 2) = Real.sqrt (lam ^ 2 + σ i ^ 2) := by
      congr 1; ring
    dsimp [c, lmoSV]
    rw [hcomm, div_pow, div_pow, hrt_sq]
    field_simp [hpos.ne']
    ring
  have htr : (r : ℝ) - ∑ i : Fin r, c i = sagittaPhiBudget σ lam := by
    unfold sagittaPhiBudget
    have hcard : (r : ℝ) = ∑ _i : Fin r, (1 : ℝ) := by simp
    rw [hcard, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp [c]
    have hcomm : σ i ^ 2 + lam ^ 2 = lam ^ 2 + σ i ^ 2 := by ring
    rw [hcomm]
  exact ⟨hunit, hrt_ge, htr⟩

/-! ### Theorem 4: Quintic FANS Polynomial Convergence, Feasibility & Complexity -/

/-- Exact quintic Newton–Schulz odd polynomial `q(u) = (1/8) u (15 - 10 u² + 3 u⁴)`. -/
def quinticNS (u : ℝ) : ℝ :=
  (1 / 8 : ℝ) * u * (15 - 10 * u ^ 2 + 3 * u ^ 4)

/-- **Theorem 4 Exact Factorization:** `1 - q(u) = (1/8) (1 - u)³ (8 + 9u + 3u²)`. -/
theorem quintic_error_factorization (u : ℝ) :
    1 - quinticNS u = (1 / 8 : ℝ) * (1 - u) ^ 3 * (8 + 9 * u + 3 * u ^ 2) := by
  unfold quinticNS
  ring

theorem quintic_step_diff_factorization (u : ℝ) :
    quinticNS u - u = (1 / 8 : ℝ) * u * (1 - u ^ 2) * (7 - 3 * u ^ 2) := by
  unfold quinticNS
  ring

@[simp]
theorem quintic_zero : quinticNS 0 = 0 := by simp [quinticNS]

@[simp]
theorem quintic_one : quinticNS 1 = 1 := by simp [quinticNS]; ring

theorem hasDerivAt_quinticNS (u : ℝ) :
    HasDerivAt quinticNS ((15 / 8 : ℝ) * (1 - u ^ 2) ^ 2) u := by
  have heq : quinticNS = fun x => (15 / 8 : ℝ) * x - (10 / 8 : ℝ) * x ^ 3 + (3 / 8 : ℝ) * x ^ 5 := by
    ext x; unfold quinticNS; ring
  rw [heq]
  have hd1 : HasDerivAt (fun x : ℝ => (15 / 8 : ℝ) * x) (15 / 8 : ℝ) u := by
    simpa using (hasDerivAt_id u).const_mul (15 / 8 : ℝ)
  have hd3 : HasDerivAt (fun x : ℝ => (10 / 8 : ℝ) * x ^ 3) ((10 / 8 : ℝ) * (3 * u ^ 2)) u := by
    simpa using ((hasDerivAt_pow 3 u).const_mul (10 / 8 : ℝ))
  have hd5 : HasDerivAt (fun x : ℝ => (3 / 8 : ℝ) * x ^ 5) ((3 / 8 : ℝ) * (5 * u ^ 4)) u := by
    simpa using ((hasDerivAt_pow 5 u).const_mul (3 / 8 : ℝ))
  convert (hd1.sub hd3).add hd5 using 1
  ring

theorem quintic_monotoneOn : MonotoneOn quinticNS (Set.Icc 0 1) := by
  apply monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
  · exact Continuous.continuousOn (by unfold quinticNS; continuity)
  · intro x _
    exact (hasDerivAt_quinticNS x).differentiableAt.differentiableWithinAt
  · intro x _
    rw [(hasDerivAt_quinticNS x).deriv]
    positivity

theorem quintic_ge_self {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u ≤ 1) : u ≤ quinticNS u := by
  have h := quintic_step_diff_factorization u
  have h1 : 0 ≤ 1 - u ^ 2 := by nlinarith
  have h7 : 0 ≤ 7 - 3 * u ^ 2 := by nlinarith
  have hnn : 0 ≤ (1 / 8 : ℝ) * u * (1 - u ^ 2) * (7 - 3 * u ^ 2) := by positivity
  linarith

/-- **Theorem 4 Part 1 (Monotonicity & Spectral Feasibility for all `k`):**
Every singular value starting in `[μ₀, 1]` remains in `[μ₀, 1]`, rises monotonically, and obeys `(q^[k] u)² ≤ 1`. -/
theorem fans_spectral_feasibility {μ₀ u : ℝ} (hμ0 : 0 ≤ μ₀) (hlu : μ₀ ≤ u) (hu1 : u ≤ 1) :
    ∀ k : ℕ, μ₀ ≤ quinticNS^[k] u ∧ quinticNS^[k] u ≤ 1 ∧
      quinticNS^[k] u ≤ quinticNS^[k + 1] u := by
  intro k
  induction k with
  | zero =>
    simp only [Function.iterate_zero, id_eq]
    exact ⟨hlu, hu1, quintic_ge_self (le_trans hμ0 hlu) hu1⟩
  | succ k ih =>
    have hprev0 : 0 ≤ quinticNS^[k] u := le_trans hμ0 ih.1
    have hprev1 : quinticNS^[k] u ≤ 1 := ih.2.1
    have hstep_le1 : quinticNS^[k + 1] u ≤ 1 := by
      rw [Function.iterate_succ_apply', ← quintic_one]
      exact quintic_monotoneOn ⟨hprev0, hprev1⟩ ⟨zero_le_one, le_rfl⟩ hprev1
    have hstep_ge : μ₀ ≤ quinticNS^[k + 1] u := le_trans ih.1 ih.2.2
    have hstep_next : quinticNS^[k + 1] u ≤ quinticNS^[k + 2] u := by
      rw [Function.iterate_succ_apply' (f := quinticNS) (k + 1)]
      exact quintic_ge_self (le_trans hμ0 hstep_ge) hstep_le1
    exact ⟨hstep_ge, hstep_le1, hstep_next⟩

/-- **Theorem 4 Part 2 (Exact Cubic Error Contraction):**
For `u ∈ [0, 1]`, `1 - q(u) ≤ (5/2) (1 - u)³`. -/
theorem quintic_cubic_contraction {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u ≤ 1) :
    1 - quinticNS u ≤ (5 / 2 : ℝ) * (1 - u) ^ 3 := by
  rw [quintic_error_factorization]
  have h20 : 8 + 9 * u + 3 * u ^ 2 ≤ 20 := by nlinarith
  have h1u3 : 0 ≤ (1 - u) ^ 3 := pow_nonneg (sub_nonneg.mpr hu1) 3
  nlinarith

/-- **Theorem 4 Part 2 (Initial Geometric Growth `≥ (5/4) u` on `[0, 1/√2]`):** -/
theorem quintic_initial_growth {u : ℝ} (hu0 : 0 ≤ u) (hu_sqrt2 : u ≤ 1 / Real.sqrt 2) :
    (5 / 4 : ℝ) * u ≤ quinticNS u := by
  have hu2 : u ^ 2 ≤ 1 / 2 := by
    have hrt : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have : u ^ 2 ≤ (1 / Real.sqrt 2) ^ 2 := by nlinarith
    rw [div_pow, one_pow, hrt] at this
    exact this
  have hdiff : quinticNS u - (5 / 4 : ℝ) * u = (1 / 8 : ℝ) * u * (5 - 10 * u ^ 2 + 3 * u ^ 4) := by
    unfold quinticNS; ring
  have hquad : 0 ≤ 5 - 10 * u ^ 2 + 3 * u ^ 4 := by
    have heq : 5 - 10 * u ^ 2 + 3 * u ^ 4 = 10 * (1 / 2 - u ^ 2) + 3 * u ^ 4 := by ring
    have hsq4 : 0 ≤ u ^ 4 := by positivity
    nlinarith
  have : 0 ≤ (1 / 8 : ℝ) * u * (5 - 10 * u ^ 2 + 3 * u ^ 4) := by positivity
  linarith

/-- **Theorem 4 Part 2 (Cubic Phase Error Bound `z_j ≤ z_0^(3^j)`):**
Setting `z_j = √(5/2) (1 - u_{K₁+j})` with `z_{j+1} ≤ z_j³` gives `z_j ≤ z_0 ^ (3^j)`. -/
theorem cubic_recurrence_power {z : ℕ → ℝ} (hz0 : ∀ j, 0 ≤ z j)
    (hstep : ∀ j, z (j + 1) ≤ z j ^ 3) :
    ∀ j : ℕ, z j ≤ z 0 ^ (3 ^ j) := by
  intro j
  induction j with
  | zero => simp
  | succ j ih =>
    have h1 : z j ^ 3 ≤ (z 0 ^ (3 ^ j)) ^ 3 := pow_le_pow_left₀ (hz0 j) ih 3
    have h2 : (z 0 ^ (3 ^ j)) ^ 3 = z 0 ^ (3 ^ (j + 1)) := by
      rw [← pow_mul, pow_succ]
    linarith [hstep j]

/-- **Theorem 4 Part 3 (FANS-v1 MAC Complexity vs. Muon):** -/
def fansMACs (K m r : ℕ) : ℕ :=
  2 * K * m * r ^ 2 + (3 * K - 2) * r ^ 3

def muonMACs (K m r : ℕ) : ℕ :=
  2 * K * m * r ^ 2 + K * r ^ 3

theorem fans_mac_ffn_k3_k4 (r : ℕ) :
    fansMACs 3 (4 * r) r = 31 * r ^ 3 ∧
    fansMACs 4 (4 * r) r = 42 * r ^ 3 ∧
    muonMACs 5 (4 * r) r = 45 * r ^ 3 := by
  unfold fansMACs muonMACs
  refine ⟨by ring, by ring, by ring⟩

/-! ### Theorem 10 (Stage 1B): Certified Schatten-8 Spectral Envelope & Step-0 Reuse -/

/-- Step-0 Gram reuse identity: `(S_0 / α² + μ₀² I)² = S_2 / α⁴ + 2(μ₀²/α²) S_0 + μ₀⁴ I`. -/
theorem step0_gram_reuse {r : ℕ} (S0 : Matrix (Fin r) (Fin r) ℝ) (invAlpha2 mu0_sq : ℝ) :
    (invAlpha2 • S0 + mu0_sq • (1 : Matrix (Fin r) (Fin r) ℝ)) ^ 2 =
      (invAlpha2 ^ 2) • (S0 * S0) + (2 * mu0_sq * invAlpha2) • S0 + (mu0_sq ^ 2) • 1 := by
  rw [sq, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
  simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.one_mul, smul_smul]
  ext i j
  simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  ring

/-- **Theorem 10 (Certified Schatten-8 Spectral Upper Bound):**
If `s : Fin r → ℝ` satisfies `s_i ≥ 0` and `∑ s_i² = 1` (`r ≥ 1`), then for every `i`,
`s_i² ≤ min 1 (√(√(∑ s_j⁸)))`. -/
theorem schatten8_upper_bound {r : ℕ} {s : Fin r → ℝ} (hs : ∀ i, 0 ≤ s i)
    (hnorm : ∑ i : Fin r, s i ^ 2 = 1) (i : Fin r) :
    s i ^ 2 ≤ min 1 (Real.sqrt (Real.sqrt (∑ j : Fin r, s j ^ 8))) := by
  apply le_min
  · calc s i ^ 2 ≤ ∑ j : Fin r, s j ^ 2 := Finset.single_le_sum (fun j _ => sq_nonneg (s j)) (Finset.mem_univ i)
      _ = 1 := hnorm
  · have h8 : (s i ^ 2) ^ 4 ≤ ∑ j : Fin r, s j ^ 8 := by
      have hpow : (s i ^ 2) ^ 4 = s i ^ 8 := by ring
      rw [hpow]
      exact Finset.single_le_sum (fun j _ => pow_nonneg (hs j) 8) (Finset.mem_univ i)
    have h4 : (s i ^ 2) ^ 2 ≤ Real.sqrt (∑ j : Fin r, s j ^ 8) := by
      have hnn : 0 ≤ (s i ^ 2) ^ 2 := by positivity
      calc (s i ^ 2) ^ 2 = Real.sqrt (((s i ^ 2) ^ 2) ^ 2) := (Real.sqrt_sq hnn).symm
        _ = Real.sqrt ((s i ^ 2) ^ 4) := by ring_nf
        _ ≤ Real.sqrt (∑ j : Fin r, s j ^ 8) := Real.sqrt_le_sqrt h8
    calc s i ^ 2 = Real.sqrt ((s i ^ 2) ^ 2) := (Real.sqrt_sq (sq_nonneg (s i))).symm
      _ ≤ Real.sqrt (Real.sqrt (∑ j : Fin r, s j ^ 8)) := Real.sqrt_le_sqrt h4

/-- **Theorem 10 (Two-Sided Tightness of Schatten-8 Envelope):**
Let `U₈ := min 1 (√(√(∑ s_j⁸)))` and `s_max = vecOpNorm s > 0` (with `∑ s_j² = 1`).
Then `(√U₈ / s_max)⁸ ≤ min r (1 / s_max²)`, tightening Frobenius's `√srank` factor to `srank^{1/8}`. -/
theorem schatten8_tightness {r : ℕ} [NeZero r] {s : Fin r → ℝ} (hs : ∀ i, 0 ≤ s i)
    (hnorm : ∑ i : Fin r, s i ^ 2 = 1) (hmax_pos : 0 < vecOpNorm s) :
    let smax := vecOpNorm s
    let U8 := min 1 (Real.sqrt (Real.sqrt (∑ j : Fin r, s j ^ 8)))
    smax ^ 2 ≤ U8 ∧
    (Real.sqrt U8 / smax) ^ 8 ≤ min (r : ℝ) (1 / smax ^ 2) := by
  intro smax U8
  have hterm_le : ∀ j, s j ≤ smax := fun j => by
    have := abs_le_vecOpNorm s j
    rwa [abs_of_nonneg (hs j)] at this
  have hsum_le_r : ∑ j : Fin r, s j ^ 8 ≤ (r : ℝ) * smax ^ 8 := by
    calc ∑ j : Fin r, s j ^ 8 ≤ ∑ _j : Fin r, smax ^ 8 :=
          Finset.sum_le_sum fun j _ => pow_le_pow_left₀ (hs j) (hterm_le j) 8
      _ = (r : ℝ) * smax ^ 8 := by simp
  have hsum_le_srank : ∑ j : Fin r, s j ^ 8 ≤ smax ^ 6 := by
    calc ∑ j : Fin r, s j ^ 8 = ∑ j : Fin r, (s j ^ 2) * (s j ^ 6) := by
          refine Finset.sum_congr rfl fun j _ => by ring
      _ ≤ ∑ j : Fin r, (s j ^ 2) * (smax ^ 6) := Finset.sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (hs j) (hterm_le j) 6) (sq_nonneg _)
      _ = (∑ j : Fin r, s j ^ 2) * smax ^ 6 := by rw [← Finset.sum_mul]
      _ = smax ^ 6 := by rw [hnorm, one_mul]
  -- Pick achieving index for `smax` to show `smax² ≤ U8`
  have hex : ∃ i0 : Fin r, smax = s i0 := by
    rcases Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun i => |s i|) with ⟨i0, _, hi0⟩
    refine ⟨i0, ?_⟩
    change Finset.univ.sup' Finset.univ_nonempty (fun i => |s i|) = s i0
    rw [hi0, abs_of_nonneg (hs i0)]
  rcases hex with ⟨i0, hi0⟩
  have hlb : smax ^ 2 ≤ U8 := by
    rw [hi0]
    exact schatten8_upper_bound hs hnorm i0
  have hU8_nn : 0 ≤ U8 := le_trans (sq_nonneg smax) hlb
  have hU8_4 : U8 ^ 4 ≤ ∑ j : Fin r, s j ^ 8 := by
    have hsum_nn : 0 ≤ ∑ j : Fin r, s j ^ 8 := Finset.sum_nonneg fun j _ => pow_nonneg (hs j) 8
    have hU_le : U8 ≤ Real.sqrt (Real.sqrt (∑ j : Fin r, s j ^ 8)) := min_le_right _ _
    have h1 : U8 ^ 2 ≤ Real.sqrt (∑ j : Fin r, s j ^ 8) := by
      have : U8 ^ 2 ≤ (Real.sqrt (Real.sqrt (∑ j : Fin r, s j ^ 8))) ^ 2 := by
        nlinarith [Real.sqrt_nonneg (Real.sqrt (∑ j : Fin r, s j ^ 8))]
      rwa [Real.sq_sqrt (Real.sqrt_nonneg _)] at this
    have h2 : (U8 ^ 2) ^ 2 ≤ (Real.sqrt (∑ j : Fin r, s j ^ 8)) ^ 2 := by
      nlinarith [Real.sqrt_nonneg (∑ j : Fin r, s j ^ 8)]
    rw [Real.sq_sqrt hsum_nn] at h2
    linarith [show (U8 ^ 2) ^ 2 = U8 ^ 4 by ring]
  have hpow8 : (Real.sqrt U8 / smax) ^ 8 = U8 ^ 4 / smax ^ 8 := by
    rw [div_pow]
    have h1 : Real.sqrt U8 ^ 8 = (Real.sqrt U8 ^ 2) ^ 4 := by ring
    rw [h1, Real.sq_sqrt hU8_nn]
  refine ⟨hlb, ?_⟩
  rw [hpow8]
  apply le_min
  · rw [div_le_iff₀ (pow_pos hmax_pos 8)]
    linarith [hU8_4, hsum_le_r]
  · rw [div_le_div_iff₀ (pow_pos hmax_pos 8) (pow_pos hmax_pos 2)]
    calc U8 ^ 4 * smax ^ 2 ≤ (∑ j : Fin r, s j ^ 8) * smax ^ 2 :=
          mul_le_mul_of_nonneg_right hU8_4 (sq_nonneg smax)
      _ ≤ smax ^ 6 * smax ^ 2 := mul_le_mul_of_nonneg_right hsum_le_srank (sq_nonneg smax)
      _ = 1 * smax ^ 8 := by ring

/-! ### Theorem 11 (Stage 1B): Unconditionally Non-Negative Log-Newton Denominator -/

/-- **Theorem 11 Part 1 (Unconditional Non-Negativity of `d_K = tr(C_K X_Kᵀ X_K)`):**
For ANY `u_i ≥ 0` (even with `u_i > 1` overshoot!), `∑ c_i x_i² ≥ 0`. -/
theorem denom_c_xtx_nonneg {r : ℕ} (σ u : Fin r → ℝ) (hu : ∀ i, 0 ≤ u i)
    {lam : ℝ} (hlam : 0 < lam) :
    0 ≤ ∑ i : Fin r, (u i * (lam / Real.sqrt (σ i ^ 2 + lam ^ 2))) *
        (u i * (σ i / Real.sqrt (σ i ^ 2 + lam ^ 2))) ^ 2 := by
  apply Finset.sum_nonneg
  intro i _
  have hc : 0 ≤ u i * (lam / Real.sqrt (σ i ^ 2 + lam ^ 2)) :=
    mul_nonneg (hu i) (div_nonneg hlam.le (Real.sqrt_nonneg _))
  exact mul_nonneg hc (sq_nonneg _)

/-- **Theorem 11 Part 2 (Exact Derivative Equivalence at Polar Convergence `u_i = 1`):**
At exact convergence (`u_i = 1`), `tr(C^* (X^*)ᵀ X^*) = tr(C^* - (C^*)³)`. -/
theorem denom_exact_match_polar {r : ℕ} (σ : Fin r → ℝ) {lam : ℝ} (hlam : 0 < lam) :
    let c := fun i : Fin r => lam / Real.sqrt (σ i ^ 2 + lam ^ 2)
    let x := fun i : Fin r => σ i / Real.sqrt (σ i ^ 2 + lam ^ 2)
    ∑ i : Fin r, c i * x i ^ 2 = ∑ i : Fin r, (c i - c i ^ 3) := by
  intro c x
  have hunit := (augmented_polar_sv_identity σ hlam).1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hid : x i ^ 2 = 1 - c i ^ 2 := by
    have h1 := hunit i
    dsimp [lmoSV] at h1
    have hcomm : lam ^ 2 + σ i ^ 2 = σ i ^ 2 + lam ^ 2 := by ring
    rw [hcomm] at h1
    linarith
  rw [hid]; ring

/-- **Theorem 11 Explicit Minimax Overshoot Counterexample:**
With `r = 1, σ = 1, λ = 1, u = 1.6`, naive `c - c³ < 0` while `c x² > 0`. -/
theorem denom_c_minus_c3_negative_witness :
    let u : ℝ := 1.6
    let c : ℝ := u * (1 / Real.sqrt 2)
    let x : ℝ := u * (1 / Real.sqrt 2)
    c - c ^ 3 < 0 ∧ 0 < c * x ^ 2 := by
  intro u c x
  have hc2 : c ^ 2 = 1.28 := by
    dsimp [c, u]
    rw [mul_pow, div_pow, one_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have hpos : 0 < c := by
    dsimp [c, u]
    positivity
  have hneg : c - c ^ 3 < 0 := by
    have hid : c - c ^ 3 = c * (1 - c ^ 2) := by ring
    rw [hid, hc2]
    nlinarith
  have hx_pos : 0 < c * x ^ 2 := by
    dsimp [c, x, u]; positivity
  exact ⟨hneg, hx_pos⟩

end Sagion

end
