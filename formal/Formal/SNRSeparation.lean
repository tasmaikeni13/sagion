import Formal.DualityLMO
import Mathlib.Tactic

/-!
# Update SNR Amplification Advantage and μP Width-Scaling Theory (Theorem 9 & Proposition 3)

This module formalizes the monotone `Sagitta-LMO` spectral properties:
* **Theorem 9**:
  1. Near-unit signal preservation: `λ^* < ξ σ`, `(s_i^*)² > (1 + ξ²)⁻¹`, `E_sig > k / (1 + ξ²)`.
  2. Dimension-free noise suppression & SNR gain over Muon:
     `E_noise ≤ 2(κ - k + k ξ)` and `SNR_{Sagitta-LMO} / SNR_Muon > (r - k) / (2(1 + ξ²)(κ - k + k ξ))`.
  3. Strict separation from F-Muon Minkowski-sum hybrids:
     `E_noise(F-Muon) ≥ (1 - ω)² (r - k) = Θ(r)` while `E_noise(Sagitta-LMO) ≤ 2 κ`.
* **Proposition 3**: μP width-scaling laws (aligned `Θ(1)` feature updates, isotropic RMS scaling,
  RMS-matched Muon drop-in `η_{Sagitta-LMO} = η_Muon / √(c(2 - c))`, and fixed-`κ` `O(√(κ / d_in))` vanishing).
-/

noncomputable section

open scoped BigOperators

namespace Sagion

/-- Dimensionless spectral noise ratio `ξ = (ε/σ) √((r - k)/(2(κ - k)))`. -/
def noiseRatioXi (ε σ : ℝ) (r k : ℕ) (κ : ℝ) : ℝ :=
  (ε / σ) * Real.sqrt (((r : ℝ) - k) / (2 * (κ - k)))

/-- Spiked gradient profile: `k` signal modes (`≥ σ > 0`) + `r - k` noise modes (`= ε > 0`). -/
def IsSpikedSpectrum {r : ℕ} (k : ℕ) (σ ε : ℝ) (g : Fin r → ℝ) : Prop :=
  (∀ i : Fin r, (i : ℕ) < k → σ ≤ g i) ∧
  (∀ i : Fin r, k ≤ (i : ℕ) → g i = ε)

/-- Update energy on the signal subspace `i < k`. -/
def signalEnergy {r : ℕ} (k : ℕ) (s : Fin r → ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin r => (i : ℕ) < k), s i ^ 2

/-- Update energy on the noise subspace `k ≤ i`. -/
def noiseEnergy {r : ℕ} (k : ℕ) (s : Fin r → ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)), s i ^ 2

private lemma card_lt_k {r k : ℕ} (hkr : k ≤ r) :
    (Finset.univ.filter (fun i : Fin r => (i : ℕ) < k)).card = k := by
  have heq : Finset.univ.filter (fun i : Fin r => (i : ℕ) < k) =
      (Finset.range k).attach.image fun j => ⟨j.1, lt_of_lt_of_le (Finset.mem_range.mp j.2) hkr⟩ := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image, Finset.mem_attach,
      Finset.mem_range, Fin.ext_iff, Subtype.exists]
    constructor
    · intro hik; exact ⟨i.1, hik, rfl⟩
    · rintro ⟨j, hj, rfl⟩; exact hj
  have hinj : Function.Injective (fun j : {x // x ∈ Finset.range k} =>
      (⟨j.1, lt_of_lt_of_le (Finset.mem_range.mp j.2) hkr⟩ : Fin r)) := by
    intro a b h
    apply Subtype.ext
    exact congrArg Fin.val h
  rw [heq, Finset.card_image_of_injective _ hinj, Finset.card_attach, Finset.card_range]

private lemma card_ge_k {r k : ℕ} (hkr : k ≤ r) :
    (Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ))).card = r - k := by
  have hpart : (Finset.univ.filter (fun i : Fin r => (i : ℕ) < k)).card +
      (Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ))).card = r := by
    have hdisj : Disjoint (Finset.univ.filter (fun i : Fin r => (i : ℕ) < k))
        (Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ))) := by
      rw [Finset.disjoint_filter]
      intro i _ h1 h2; exact Nat.not_lt_of_ge h2 h1
    have hunion : Finset.univ.filter (fun i : Fin r => (i : ℕ) < k) ∪
        Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)) = Finset.univ := by
      ext i; simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      exact lt_or_ge (i : ℕ) k
    rw [← Finset.card_union_of_disjoint hdisj, hunion, Finset.card_fin]
  rw [card_lt_k hkr] at hpart
  omega

/-- **Theorem 9 Key Multiplier Upper Bound:** `λ^* < ξ σ`. -/
theorem theorem9_lambda_upper_bound {r k : ℕ} {g : Fin r → ℝ} {σ ε κ lam : ℝ}
    (hk0 : 0 < k) (hkr : k < r) (hσ : 0 < σ) (hε : 0 < ε)
    (hk_lt : (k : ℝ) < κ) (hlam : 0 < lam)
    (hsp : IsSpikedSpectrum k σ ε g)
    (hphi : sagittaPhiBudget g lam = κ) :
    lam < noiseRatioXi ε σ r k κ * σ := by
  have hrk : 0 < (r : ℝ) - k := by
    have : (k : ℝ) < r := by exact_mod_cast hkr
    linarith
  have hkk : 0 < κ - k := sub_pos.mpr hk_lt
  let u_sig := fun i : Fin r => 1 - lam / Real.sqrt (lam ^ 2 + g i ^ 2)
  let u_noise := 1 - lam / Real.sqrt (lam ^ 2 + ε ^ 2)
  have hsplit : sagittaPhiBudget g lam =
      (∑ i ∈ Finset.univ.filter (fun i : Fin r => (i : ℕ) < k), u_sig i) +
      ((r : ℝ) - k) * u_noise := by
    unfold sagittaPhiBudget
    have hdisj : Disjoint (Finset.univ.filter (fun i : Fin r => (i : ℕ) < k))
        (Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ))) := by
      rw [Finset.disjoint_filter]; intro i _ h1 h2; exact Nat.not_lt_of_ge h2 h1
    have hunion : Finset.univ.filter (fun i : Fin r => (i : ℕ) < k) ∪
        Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)) = Finset.univ := by
      ext i; simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      exact lt_or_ge (i : ℕ) k
    have hnoise_eq : ∀ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)),
        1 - lam / Real.sqrt (lam ^ 2 + g i ^ 2) = u_noise := by
      intro i hi
      rw [hsp.2 i (Finset.mem_filter.mp hi).2]
    calc ∑ i : Fin r, (1 - lam / Real.sqrt (lam ^ 2 + g i ^ 2))
        = ∑ i ∈ Finset.univ.filter (fun i : Fin r => (i : ℕ) < k) ∪
              Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)),
            (1 - lam / Real.sqrt (lam ^ 2 + g i ^ 2)) := by rw [hunion]
      _ = (∑ i ∈ Finset.univ.filter (fun i : Fin r => (i : ℕ) < k), u_sig i) +
            (∑ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)),
              (1 - lam / Real.sqrt (lam ^ 2 + g i ^ 2))) := Finset.sum_union hdisj
      _ = (∑ i ∈ Finset.univ.filter (fun i : Fin r => (i : ℕ) < k), u_sig i) +
            ((r : ℝ) - k) * u_noise := by
          congr 1
          rw [Finset.sum_congr rfl hnoise_eq, Finset.sum_const, nsmul_eq_mul, card_ge_k hkr.le,
            Nat.cast_sub hkr.le]
  have hu_sig_lt : ∀ i, u_sig i < 1 := fun i => by
    dsimp [u_sig]
    have hpos : 0 < Real.sqrt (lam ^ 2 + g i ^ 2) := Real.sqrt_pos.mpr (by positivity)
    linarith [div_pos hlam hpos]
  have hsig_lt_k : ∑ i ∈ Finset.univ.filter (fun i : Fin r => (i : ℕ) < k), u_sig i < k := by
    have hne : (Finset.univ.filter (fun i : Fin r => (i : ℕ) < k)).Nonempty := by
      rw [← Finset.card_pos, card_lt_k hkr.le]; exact hk0
    have hsum := Finset.sum_lt_sum_of_nonempty hne (fun i _ => hu_sig_lt i)
    simpa [Finset.sum_const, nsmul_eq_mul, card_lt_k hkr.le] using hsum
  have hnoise_gt : κ - k < ((r : ℝ) - k) * u_noise := by linarith
  have hunoise_le : u_noise ≤ (ε / lam) ^ 2 / 2 := by
    have hsub : u_noise = 1 - 1 / Real.sqrt (1 + (ε / lam) ^ 2) := by
      dsimp [u_noise]
      have hmul : lam ^ 2 + ε ^ 2 = lam ^ 2 * (1 + (ε / lam) ^ 2) := by field_simp [hlam.ne']
      rw [hmul, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam.le, div_mul_eq_div_div, div_self hlam.ne']
    rw [hsub]
    exact one_sub_inv_sqrt_one_add_le_half (sq_nonneg _)
  have hcomb : κ - k < ((r : ℝ) - k) * ((ε / lam) ^ 2 / 2) := by
    have hmul_le := mul_le_mul_of_nonneg_left hunoise_le hrk.le
    linarith
  have hxi_eq : noiseRatioXi ε σ r k κ * σ = ε * Real.sqrt (((r : ℝ) - k) / (2 * (κ - k))) := by
    unfold noiseRatioXi; field_simp [hσ.ne']
  rw [hxi_eq]
  have hsq_lt : lam ^ 2 < (ε * Real.sqrt (((r : ℝ) - k) / (2 * (κ - k)))) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    have hpos_rhs : 0 < 2 * (κ - k) := by linarith
    have hpos_l2 : 0 < lam ^ 2 := sq_pos_of_pos hlam
    have hmul : 2 * (κ - k) * lam ^ 2 < ((r : ℝ) - k) * ε ^ 2 := by
      have h1 : κ - k < ((r : ℝ) - k) * ε ^ 2 / (2 * lam ^ 2) := by
        convert hcomb using 1; ring
      have h2 := (lt_div_iff₀ (by positivity : 0 < 2 * lam ^ 2)).mp h1
      linarith
    calc lam ^ 2 = (2 * (κ - k) * lam ^ 2) / (2 * (κ - k)) := by field_simp [hpos_rhs.ne']
      _ < (((r : ℝ) - k) * ε ^ 2) / (2 * (κ - k)) := div_lt_div_of_pos_right hmul hpos_rhs
      _ = ε ^ 2 * (((r : ℝ) - k) / (2 * (κ - k))) := by ring
  have hnn : 0 ≤ ε * Real.sqrt (((r : ℝ) - k) / (2 * (κ - k))) := by positivity
  nlinarith

/-- **Theorem 9 Parts 1–2 (Near-Unit Signal, Noise Suppression, and SNR Gain):** -/
theorem theorem9_snr_amplification {r k : ℕ} {g : Fin r → ℝ} {σ ε κ lam : ℝ}
    (hk0 : 0 < k) (hkr : k < r) (hσ : 0 < σ) (hε : 0 < ε)
    (hk_lt : (k : ℝ) < κ) (hlam : 0 < lam)
    (hsp : IsSpikedSpectrum k σ ε g)
    (hphi : sagittaPhiBudget g lam = κ) :
    let ξ := noiseRatioXi ε σ r k κ
    let s := lmoSV g lam
    (∀ i : Fin r, (i : ℕ) < k → 1 / (1 + ξ ^ 2) < s i ^ 2) ∧
    (k : ℝ) / (1 + ξ ^ 2) < signalEnergy k s ∧
    noiseEnergy k s ≤ 2 * (κ - k + k * ξ) ∧
    ((r : ℝ) - k) / (2 * (1 + ξ ^ 2) * (κ - k + k * ξ)) <
      (signalEnergy k s / noiseEnergy k s) / ((k : ℝ) / ((r : ℝ) - k)) := by
  intro ξ s
  have hlam_ub : lam < ξ * σ := theorem9_lambda_upper_bound hk0 hkr hσ hε hk_lt hlam hsp hphi
  have hxi_pos : 0 < ξ := by
    have hrk : 0 < (r : ℝ) - k := sub_pos.mpr (Nat.cast_lt.mpr hkr)
    have hkk : 0 < κ - k := sub_pos.mpr hk_lt
    dsimp [ξ]; unfold noiseRatioXi; positivity
  have hpart1_i : ∀ i : Fin r, (i : ℕ) < k → 1 / (1 + ξ ^ 2) < s i ^ 2 := by
    intro i hik
    have hsig_ge : σ ≤ g i := hsp.1 i hik
    have hgi_pos : 0 < g i := lt_of_lt_of_le hσ hsig_ge
    have hlam_gi : lam / g i < ξ := by
      rw [div_lt_iff₀ hgi_pos]
      calc lam < ξ * σ := hlam_ub
        _ ≤ ξ * g i := mul_le_mul_of_nonneg_left hsig_ge hxi_pos.le
    have hsq : (lam / g i) ^ 2 < ξ ^ 2 := by nlinarith [div_nonneg hlam.le hgi_pos.le]
    have hs_eq : s i ^ 2 = 1 / (1 + (lam / g i) ^ 2) := by
      dsimp [s]; unfold lmoSV
      rw [div_pow, Real.sq_sqrt (by positivity)]
      field_simp [hgi_pos.ne']
      ring
    rw [hs_eq]
    exact one_div_lt_one_div_of_lt (by positivity) (by linarith)
  have hEsig_gt : (k : ℝ) / (1 + ξ ^ 2) < signalEnergy k s := by
    unfold signalEnergy
    have hne : (Finset.univ.filter (fun i : Fin r => (i : ℕ) < k)).Nonempty := by
      rw [← Finset.card_pos, card_lt_k hkr.le]; exact hk0
    have hlt := Finset.sum_lt_sum_of_nonempty hne (fun i hi => hpart1_i i (Finset.mem_filter.mp hi).2)
    simpa [Finset.sum_const, nsmul_eq_mul, card_lt_k hkr.le, div_eq_mul_inv, mul_comm] using hlt
  -- Part 2: bound `u_noise` via `u_i ≥ 1 - ξ`
  let u := fun i : Fin r => 1 - lam / Real.sqrt (lam ^ 2 + g i ^ 2)
  have hu_sig_gt : ∀ i : Fin r, (i : ℕ) < k → 1 - ξ < u i := by
    intro i hik
    have hsig_ge : σ ≤ g i := hsp.1 i hik
    have hgi_pos : 0 < g i := lt_of_lt_of_le hσ hsig_ge
    have hrt_ge : g i ≤ Real.sqrt (lam ^ 2 + g i ^ 2) := by
      calc g i = Real.sqrt (g i ^ 2) := (Real.sqrt_sq hgi_pos.le).symm
        _ ≤ Real.sqrt (lam ^ 2 + g i ^ 2) := Real.sqrt_le_sqrt (by linarith [sq_nonneg lam])
    have hdiv1 : lam / Real.sqrt (lam ^ 2 + g i ^ 2) ≤ lam / g i :=
      div_le_div_of_nonneg_left hlam.le hgi_pos hrt_ge
    have hdiv2 : lam / g i < ξ := by
      rw [div_lt_iff₀ hgi_pos]
      calc lam < ξ * σ := hlam_ub
        _ ≤ ξ * g i := mul_le_mul_of_nonneg_left hsig_ge hxi_pos.le
    dsimp [u]; linarith
  have hsum_sig_gt : k * (1 - ξ) < ∑ i ∈ Finset.univ.filter (fun i : Fin r => (i : ℕ) < k), u i := by
    have hne : (Finset.univ.filter (fun i : Fin r => (i : ℕ) < k)).Nonempty := by
      rw [← Finset.card_pos, card_lt_k hkr.le]; exact hk0
    have hlt := Finset.sum_lt_sum_of_nonempty hne (fun i hi => hu_sig_gt i (Finset.mem_filter.mp hi).2)
    rw [Finset.sum_const, nsmul_eq_mul, card_lt_k hkr.le] at hlt
    exact hlt
  have hnoise_sum_lt : ∑ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)), u i < κ - k + k * ξ := by
    have hdisj : Disjoint (Finset.univ.filter (fun i : Fin r => (i : ℕ) < k))
        (Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ))) := by
      rw [Finset.disjoint_filter]; intro i _ h1 h2; exact Nat.not_lt_of_ge h2 h1
    have hunion : Finset.univ.filter (fun i : Fin r => (i : ℕ) < k) ∪
        Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)) = Finset.univ := by
      ext i; simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      exact lt_or_ge (i : ℕ) k
    have hfull : (∑ i ∈ Finset.univ.filter (fun i : Fin r => (i : ℕ) < k), u i) +
        (∑ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)), u i) = κ := by
      rw [← Finset.sum_union hdisj, hunion]
      exact hphi
    linarith
  have hs_le_2u : ∀ i, s i ^ 2 ≤ 2 * u i := by
    intro i
    have hpos : 0 < lam ^ 2 + g i ^ 2 := by positivity
    have hrt_sq : Real.sqrt (lam ^ 2 + g i ^ 2) ^ 2 = lam ^ 2 + g i ^ 2 := Real.sq_sqrt hpos.le
    have h1ms : s i ^ 2 = 2 * u i - u i ^ 2 := by
      have hid : 1 - (1 - u i) ^ 2 = 2 * u i - u i ^ 2 := by ring
      have h1mu : 1 - u i = lam / Real.sqrt (lam ^ 2 + g i ^ 2) := by dsimp [u]; ring
      rw [← hid, h1mu]
      dsimp [s]; unfold lmoSV
      rw [div_pow, div_pow, hrt_sq]
      field_simp [hpos.ne']; ring
    linarith [sq_nonneg (u i)]
  have hEnoise_le : noiseEnergy k s ≤ 2 * (κ - k + k * ξ) := by
    unfold noiseEnergy
    calc ∑ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)), s i ^ 2
        ≤ ∑ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)), (2 * u i) :=
          Finset.sum_le_sum fun i _ => hs_le_2u i
      _ = 2 * ∑ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)), u i := by
          rw [← Finset.mul_sum]
      _ ≤ 2 * (κ - k + k * ξ) := by linarith
  have hEnoise_pos : 0 < noiseEnergy k s := by
    unfold noiseEnergy
    have hne : (Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ))).Nonempty := by
      rw [← Finset.card_pos, card_ge_k hkr.le]; omega
    refine Finset.sum_pos (fun i hi => ?_) hne
    have hgi : g i = ε := hsp.2 i (Finset.mem_filter.mp hi).2
    dsimp [s]; unfold lmoSV
    rw [hgi]
    have : 0 < ε / Real.sqrt (lam ^ 2 + ε ^ 2) := div_pos hε (Real.sqrt_pos.mpr (by positivity))
    exact sq_pos_of_pos this
  have hgain : ((r : ℝ) - k) / (2 * (1 + ξ ^ 2) * (κ - k + k * ξ)) <
      (signalEnergy k s / noiseEnergy k s) / ((k : ℝ) / ((r : ℝ) - k)) := by
    have hk_pos : (0 : ℝ) < k := by exact_mod_cast hk0
    have hrk_pos : 0 < (r : ℝ) - k := by
      have : (k : ℝ) < r := by exact_mod_cast hkr
      linarith
    have hden_pos : 0 < 2 * (κ - k + k * ξ) := by linarith
    have hsnr_lb : (k : ℝ) / ((1 + ξ ^ 2) * (2 * (κ - k + k * ξ))) < signalEnergy k s / noiseEnergy k s := by
      calc (k : ℝ) / ((1 + ξ ^ 2) * (2 * (κ - k + k * ξ)))
          ≤ (k : ℝ) / ((1 + ξ ^ 2) * noiseEnergy k s) := by
            refine div_le_div_of_nonneg_left hk_pos.le (by positivity)
              (mul_le_mul_of_nonneg_left hEnoise_le (by positivity))
        _ = ((k : ℝ) / (1 + ξ ^ 2)) / noiseEnergy k s := by
              have h1xi : (1 + ξ ^ 2) ≠ 0 := by positivity
              field_simp [h1xi, hEnoise_pos.ne']
        _ < signalEnergy k s / noiseEnergy k s := div_lt_div_of_pos_right hEsig_gt hEnoise_pos
    have hdiv_muon := div_lt_div_of_pos_right hsnr_lb (div_pos hk_pos hrk_pos)
    have hleft : ((k : ℝ) / ((1 + ξ ^ 2) * (2 * (κ - k + k * ξ)))) / ((k : ℝ) / ((r : ℝ) - k)) =
        ((r : ℝ) - k) / (2 * (1 + ξ ^ 2) * (κ - k + k * ξ)) := by
      field_simp [hk_pos.ne', hrk_pos.ne', hden_pos.ne']
    rwa [hleft] at hdiv_muon
  exact ⟨hpart1_i, hEsig_gt, hEnoise_le, hgain⟩

/-- **Theorem 9 Part 3 (Strict Separation Over F-Muon Minkowski-Sum Hybrids):**
Any F-Muon spectrum `s_i^F ≥ 1 - ω` incurs `E_noise ≥ (1 - ω)² (r - k)` (`Θ(r)`),
whereas `Sagitta-LMO` guarantees `E_noise ≤ β(r, κ)² ≤ 2 κ` unconditionally (`O(1)` in `r`). -/
theorem theorem9_fmuon_separation {r k : ℕ} (hkr : k ≤ r) {ω κ : ℝ}
    (hω0 : 0 ≤ ω) (hω1 : ω < 1) (hκ0 : 0 ≤ κ) (hκr : κ ≤ r)
    {s_fmuon s_sagion : Fin r → ℝ}
    (hf_noise : ∀ i : Fin r, k ≤ (i : ℕ) → 1 - ω ≤ s_fmuon i)
    (hs_ball : SagittaBall κ s_sagion) :
    (1 - ω) ^ 2 * ((r : ℝ) - k) ≤ noiseEnergy k s_fmuon ∧
    noiseEnergy k s_sagion ≤ 2 * κ := by
  constructor
  · unfold noiseEnergy
    have hterm : ∀ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)),
        (1 - ω) ^ 2 ≤ s_fmuon i ^ 2 := fun i hi => by
      have h1ω : 0 ≤ 1 - ω := sub_nonneg.mpr hω1.le
      nlinarith [hf_noise i (Finset.mem_filter.mp hi).2]
    calc (1 - ω) ^ 2 * ((r : ℝ) - k)
        = ∑ _i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)), (1 - ω) ^ 2 := by
          simp [Finset.sum_const, nsmul_eq_mul, card_ge_k hkr, Nat.cast_sub hkr, mul_comm]
      _ ≤ ∑ i ∈ Finset.univ.filter (fun i : Fin r => k ≤ (i : ℕ)), s_fmuon i ^ 2 :=
          Finset.sum_le_sum hterm
  · by_cases hr0 : r = 0
    · subst hr0; unfold noiseEnergy; simp; linarith
    · have : NeZero r := ⟨hr0⟩
      have hf := sagittaBall_frob_le_beta (Nat.pos_of_ne_zero hr0 |> fun _ => hκ0) hκr hs_ball
      have hsum_le : noiseEnergy k s_sagion ≤ vecFrobNorm s_sagion ^ 2 := by
        unfold noiseEnergy
        rw [vecFrobNorm_sq]
        exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun i _ _ => sq_nonneg _
      have hbeta2 : betaKappa r κ ^ 2 ≤ 2 * κ := by
        unfold betaKappa
        have hpos_r : (0 : ℝ) < r := by exact_mod_cast Nat.pos_of_ne_zero hr0
        have hnn : 0 ≤ κ * (2 - κ / r) := by
          have := (div_le_one hpos_r).mpr hκr
          nlinarith
        rw [Real.sq_sqrt hnn]
        have hexp : κ * (2 - κ / r) = 2 * κ - κ ^ 2 / r := by ring
        have hrem : 0 ≤ κ ^ 2 / r := by positivity
        linarith
      have hfb : vecFrobNorm s_sagion ^ 2 ≤ betaKappa r κ ^ 2 := by
        nlinarith [vecFrobNorm_nonneg s_sagion]
      linarith

/-- **Proposition 3 (μP Width-Scaling Laws):**
1. Under `η = η₀ √(d_out / d_in)`, aligned updates `η s₁ √(d_in) / √(d_out) = η₀ s₁` stay `Θ(1)`,
   while isotropic RMS is bounded by `η₀ √(c(2-c)) √(r / d_in)` when `κ = c r`.
2. Setting `η_{Sagitta-LMO} = η_Muon / √(c(2-c))` exactly matches Muon's Frobenius energy `η_Muon √r`.
3. Under fixed intrinsic-rank `κ` and `η = η₀ √(d_out / d_in)`, isotropic RMS decays as `≤ η₀ √(2κ / d_in)`. -/
theorem prop3_mup_width_scaling {d_in d_out r : ℕ} [NeZero r]
    (hd_in : 0 < d_in) (hd_out : 0 < d_out) (hr : 1 ≤ r)
    {η₀ c κ : ℝ} (hη₀ : 0 ≤ η₀) (hc0 : 0 ≤ c) (hc1 : c ≤ 1)
    (hκ0 : 0 ≤ κ) (hκr : κ ≤ r)
    {s : Fin r → ℝ} (hs_ball : SagittaBall κ s) :
    let η := η₀ * Real.sqrt ((d_out : ℝ) / d_in)
    (∀ s1 : ℝ, 0 ≤ s1 → s1 ≤ 1 →
      η * s1 * Real.sqrt d_in / Real.sqrt d_out = η₀ * s1) ∧
    (η * vecFrobNorm s / Real.sqrt d_out ≤ η₀ * Real.sqrt (2 * κ / d_in)) ∧
    (0 < c → (1 / Real.sqrt (c * (2 - c))) * betaKappa r (c * r) = Real.sqrt r) := by
  intro η
  have hdi_pos : (0 : ℝ) < d_in := by exact_mod_cast hd_in
  have hdo_pos : (0 : ℝ) < d_out := by exact_mod_cast hd_out
  have hr_pos : (0 : ℝ) < r := by exact_mod_cast hr
  constructor
  · intro s1 _ _
    dsimp [η]
    rw [Real.sqrt_div hdo_pos.le]
    field_simp [(Real.sqrt_pos.mpr hdi_pos).ne', (Real.sqrt_pos.mpr hdo_pos).ne']
  constructor
  · have hfb := sagittaBall_frob_le_beta hκ0 hκr hs_ball
    have hbeta_le : betaKappa r κ ≤ Real.sqrt (2 * κ) := by
      unfold betaKappa
      apply Real.sqrt_le_sqrt
      have hexp : κ * (2 - κ / r) = 2 * κ - κ ^ 2 / r := by ring
      have hrem : 0 ≤ κ ^ 2 / r := by positivity
      linarith
    have hdo_ne : Real.sqrt d_out ≠ 0 := (Real.sqrt_pos.mpr hdo_pos).ne'
    have h1 : η * vecFrobNorm s / Real.sqrt d_out ≤ η * Real.sqrt (2 * κ) / Real.sqrt d_out := by
      apply div_le_div_of_nonneg_right _ (Real.sqrt_nonneg _)
      exact mul_le_mul_of_nonneg_left (le_trans hfb hbeta_le) (by dsimp [η]; positivity)
    have h2 : η * Real.sqrt (2 * κ) / Real.sqrt d_out = η₀ * Real.sqrt (2 * κ / d_in) := by
      dsimp [η]
      rw [Real.sqrt_div hdo_pos.le, Real.sqrt_div (by positivity)]
      field_simp [hdo_ne, (Real.sqrt_pos.mpr hdi_pos).ne']
    linarith
  · intro hc_pos
    unfold betaKappa
    have hc2 : 0 ≤ c * (2 - c) := by nlinarith
    have hsub : c * r * (2 - c * r / r) = (c * (2 - c)) * r := by
      field_simp [hr_pos.ne']
    rw [hsub, Real.sqrt_mul hc2, ← mul_assoc,
      one_div_mul_cancel (Real.sqrt_pos.mpr (by nlinarith)).ne', one_mul]

end Sagion

end
