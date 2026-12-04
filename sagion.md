# SAGION: Band-Pass Spectral Optimization via the Sagitta Norm and Augmented Polar Oracles

**Author:** Tasmai Keni (`tasmaikeni@gmail.com`)  
**Companion Paper:** [paper/main.pdf](paper/main.pdf) ([LaTeX Source](paper/main.tex))  
**Formal Verification:** [formal/THEOREM_MAP.md](formal/THEOREM_MAP.md) (Lean 4 `v4.36.0` + Mathlib, zero `sorry`)

---

## Abstract

Linear Minimization Oracle (LMO) optimizers unify matrix-aware steepest descent through the geometry of their trust-region balls, recovering Normalized SGD from the Frobenius ball and Muon from the spectral norm ball $\mathcal{B}_{S_\infty}(1)$. Yet spectral orthogonalization suffers from two competing pathologies during Transformer pretraining: at the bottom of the spectrum, lifting every infinitesimal singular mode to unit amplitude amplifies isotropic stochastic noise; at the top of the spectrum, dominant singular directions exhibit **$53\times\text{--}221\times$ sharper Hessian curvature** than mid-band modes, causing flat orthogonal steps to overshoot high-curvature spikes.

We resolve both extremes with **`SAGION`**, a matrix-free **Band-Pass Spectral Optimizer**:
1. **The Sagitta Spectral Ball & `Sagitta-LMO`:** Using the circular-segment *sagitta potential* $\phi(s) = 1 - \sqrt{1 - s^2}$, we prove that $\mathcal{B}_\kappa = \{X \in \mathbb{R}^{m\times n} : \|X\|_{\mathrm{op}} \le 1,\ \mathrm{tr}(I_r - (I_r - X^\top X)^{1/2}) \le \kappa\}$ ($\kappa \in (0,r]$) induces a unitarily invariant norm $\|X\|_\kappa$ whose dual is the **Spectral Pseudo-Huber Norm** and whose exact LMO (`Sagitta-LMO`) applies the smooth scale-invariant spectral transfer $\sigma_i \mapsto \sigma_i / \sqrt{(\lambda^*)^2 + \sigma_i^2}$ via a single augmented polar decomposition $\mathrm{polar}([G;\; \lambda^* I_r])_{\mathrm{top}}$.
2. **FANS Augmented Polar Solver:** We evaluate `Sagitta-LMO` matrix-free via **FANS** (*Factored Augmented Newton--Schulz*), combining Frobenius pre-normalization, a zero-extra-matmul **Schatten-8 spectral envelope**, $\mu_0$-adaptive minimax odd-quintics, an unconditionally non-negative trace denominator $\mathrm{tr}(C_K X_K^\top X_K) \ge 0$, and **log-Newton** dual-multiplier updates with universal relative curvature $|g''(\theta)/g'(\theta)| \le 2$.
3. **Monotonicity Ceiling & Two-Sided Band-Pass Conditioning:** Via von Neumann's trace inequality, we prove that *every* static unitarily invariant LMO preserves singular-value order ($s_1^* \ge \dots \ge s_r^*$), capping Muon as the flattest static boundary. **`SAGION`** breaks this ceiling by composing FANS bottom-tail zeroing with a symmetrized linear-$\sigma$ inverse-root spectral tilt $T = (\widehat{B} + \delta I_r)^{-p}$ normalized via a certified **Schatten-4 envelope**, creating a unimodal band-pass response with **$2.5\times\text{--}3.5\times$ non-additive synergy** over isolated tail or top filtering. Augmenting `SAGION` with curvature-allocated Attention-vs-MLP role geometry and norm-preserving MLP row normalization yields **`SAGION+`**.

All 16 core theorems, 3 propositions, and 1 lemma are machine-checked without `sorry` or custom axioms in Lean 4 (`formal/Formal/`). On 32-chip Cloud TPU v4-64 FineWeb-Edu pretraining, `SAGION` and `SAGION+` consistently outperform calibrated `Muon-PE5` and `NorMuon-PE5` across three-seed 125M $\times$ 3B runs (`-10.10` and `-16.71 mnats`; `+6.08%` and `+8.71%` token savings; `+4.04%` and `+5.32%` TPU wall-clock speedups vs. Muon) and zero-retuned 350M $\times$ 10B pretraining (`2.42790` and `2.42703` vs. `2.43057` and `2.42887`; `ZeroShot9` `49.33%`; `MMLU 5-shot` `25.83%` vs. `24.56%`).

---

## 1. Optimizer Summary & Spectral Diagnostics

| Optimizer | Primal Geometry / Filter | Spectral Map $\sigma_i \mapsto s_i$ | Scale Inv. | Tail ($\sigma_i \to 0$) | Top Modes ($\sigma_i \approx \sigma_1$) | Matrix-Free Implementation |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| Normalized SGD | $\mathcal{B}_{S_2}(1)$ | $\sigma_i / \|G\|_F$ | Yes | $0$ | $\sigma_1 / \|G\|_F$ | Trivial |
| `Muon-PE5` | $\mathcal{B}_{S_\infty}(1)$ | $\mathbf{1}_{\sigma_i > 0}$ | Yes | $1$ (flat) | $1$ (flat) | 5-step Polar Express |
| `NorMuon-PE5` | $\mathcal{B}_{S_\infty}(1)$ + row $\ell_2$ norm | $\mathbf{1}_{\sigma_i > 0}$ + row scale | Yes | $1$ (flat) | $1$ (flat) | Polar Express + EMA |
| `F-Muon` | $(1-\omega)\mathcal{B}_{S_\infty}(1) + \omega \mathcal{B}_{S_2}(\rho)$ | $(1-\omega) + \omega\rho\sigma_i/\|G\|_F$ | Yes | $1-\omega > 0$ | $1-\omega + \dots$ | Single Polar |
| **`Sagitta-LMO`** | $\mathcal{B}_\kappa = \{\Psi(X) \le \kappa\}$ | $\sigma_i / \sqrt{(\lambda^*)^2 + \sigma_i^2}$ | Yes | $0$ (smooth) | $1$ (monotone) | **FANS** |
| **`SAGION`** | Band-Pass ($\mathcal{B}_\kappa$ + $(\widehat{B}+\delta I)^{-p}$) | $\frac{\sigma_i}{\sqrt{(\lambda^*)^2+\sigma_i^2}}(\hat{\sigma}_i+\delta)^{-p}$ | **Yes** | **$0$ (smooth)** | **Damped $\propto \sigma^{-p}$** | **FANS + Linear-$\sigma$ Tilt** |
| **`SAGION+`** | `SAGION` + Role $(c_\ell, p_\ell, \eta_\ell)$ + MLP Row Norm | Role-allocated Band-Pass | **Yes** | **$0$ (smooth)** | **Role-damped** | **FANS + Tilt + Row Norm** |

![Spectral Transfer and Sagitta Geometry](paper/figures/fig1_spectral_transfer.png)

### Empirical Two-End Curvature & Alignment Diagnostics on 125M LLaMA
Hessian-vector product (HVP) and EMA momentum-cosine measurements across 125M LLaMA checkpoints establish the geometric asymmetry driving Transformer optimization:
- **Extreme top-mode curvature concentration:** The top four singular modes carry **$53.2\times\text{--}221.3\times$ higher Rayleigh curvature** per mode than mid-band modes (`53.2x` in MLP down-projections up to `221.3x` in Query projections), and $10^3\times\text{--}10^4\times$ higher curvature than the noise tail.
- **Persistent Attention-vs-MLP split:** Attention Q/K/V projections exhibit **$67\times\text{--}123\times$ sharper top curvature** than MLP gate/up/down blocks (`31.1x` ratio overall across QKV vs. MLP), while MLP outputs span flatter orthogonal subspaces suited for neuron-wise row conditioning.
- **Cosine stability vs. aggressive steps:** Even when cosine alignment drops transiently inside sharp Attention blocks, raising step aggressiveness via `Top-Tilt` or `SAGION` lowers top-mode overshoot and eliminates Edge-of-Stability oscillations.

![Empirical Curvature and Gradient Alignment Diagnostics](paper/figures/fig2_curvature_diagnostics.png)

---

## 2. The Sagitta Spectral Ball and Exact Duality Theory

### Definition 1 (Sagitta Potential and Spectral Ball)
Define the scalar *sagitta potential* $\phi : \mathbb{R} \to [0, \infty]$ and matrix functional $\Psi : \mathbb{R}^{m \times n} \to [0, \infty]$ ($r = \min(m,n)$) by
$$\phi(s) := \begin{cases} 1 - \sqrt{1 - s^2}, & |s| \le 1, \\ +\infty, & |s| > 1, \end{cases} \qquad \Psi(X) := \sum_{i=1}^r \phi(\sigma_i(X)) = \mathrm{tr}\!\big(I_r - (I_r - X^\top X)^{1/2}\big) \quad (\|X\|_{\mathrm{op}} \le 1).$$
For any continuous *spectral budget* $\kappa \in (0, r]$, the **Sagitta Spectral Ball** and **Sagitta Matrix Norm** are:
$$\mathcal{B}_\kappa := \big\{ X \in \mathbb{R}^{m \times n} \mid \|X\|_{\mathrm{op}} \le 1,\; \Psi(X) \le \kappa \big\}, \qquad \|X\|_\kappa := \inf\big\{ t > 0 \mid X / t \in \mathcal{B}_\kappa \big\} \quad (\|0\|_\kappa := 0).$$

### Proposition 1 (Conjugacy, Convexity, and Unitary Invariance)
$\phi$ is proper, closed, even, $1$-strongly convex on $[-1, 1]$, and satisfies $\frac{1}{2}s^2 \le \phi(s) \le s^2$ for $|s| \le 1$, with exact Fenchel conjugate $\phi^*(y) = \sqrt{1 + y^2} - 1$. Moreover, $\Psi$ is proper, closed, convex, and unitarily invariant, with conjugate $\Psi^*(Y) = \sum_{i=1}^r (\sqrt{1 + \sigma_i(Y)^2} - 1)$. *(Verified in `SagittaPotential.lean`, `NormEquivalence.lean`.)*

### Theorem 1 (Norm Property and Sharp Two-Sided Equivalences)
Define $\beta(\kappa) := \sqrt{\kappa(2 - \kappa/r)}$ and $\gamma(\kappa) := \min(1, \sqrt{\kappa(2 - \kappa)})$. For every $\kappa \in (0, r]$, $\|\cdot\|_\kappa$ is a unitarily invariant norm with closed unit ball $\mathcal{B}_\kappa$, satisfying the four sharp inequalities
$$\frac{1}{\gamma(\kappa)} \|X\|_{\mathrm{op}} \le \|X\|_\kappa \le \frac{\sqrt{r}}{\beta(\kappa)} \|X\|_{\mathrm{op}}, \qquad \frac{1}{\beta(\kappa)} \|X\|_F \le \|X\|_\kappa \le \frac{1}{\gamma(\kappa)} \|X\|_F.$$
Every constant is attained on explicit rank-$1$ or flat witnesses; $\mathcal{B}_r = \mathcal{B}_{S_\infty}(1)$ and $\lim_{\kappa\to 0^+}\gamma(\kappa)\|X\|_\kappa = \|X\|_F$. *(Verified in `NormEquivalence.lean`.)*

### Theorem 2 (Exact `Sagitta-LMO` and Spectral Pseudo-Huber Dual Norm)
For $G = U \mathrm{diag}(\sigma_1,\dots,\sigma_r) V^\top \neq 0$ with $k_0 = \mathrm{rank}(G)$:
1. **Low-rank saturation ($k_0 \le \kappa$):** $\mathrm{LMO}_{\mathcal{B}_\kappa}(G) = -U_{1:k_0} V_{1:k_0}^\top$ and $\|G\|_\kappa^* = \|G\|_*$.
2. **Active spectral budget ($k_0 > \kappa$):** There exists a unique multiplier $\lambda^* > 0$ solving $\Phi_G(\lambda) := \sum_{i=1}^r \big(1 - \frac{\lambda}{\sqrt{\lambda^2 + \sigma_i^2}}\big) = \kappa$, and the unique minimizer is
$$\mathrm{LMO}_{\mathcal{B}_\kappa}(G) = -G\big((\lambda^*)^2 I_r + G^\top G\big)^{-1/2} = -U \mathrm{diag}\!\left(\frac{\sigma_i}{\sqrt{(\lambda^*)^2 + \sigma_i^2}}\right) V^\top.$$
3. **Dual norm:** $\|G\|_\kappa^* = \inf_{\lambda > 0} \{ \lambda \kappa + \sum_{i=1}^r (\sqrt{\lambda^2 + \sigma_i^2} - \lambda) \}$, bounded sharply by $\max(\frac{\beta}{\sqrt{r}}\|G\|_*, \gamma\|G\|_F) \le \|G\|_\kappa^* \le \min(\gamma\|G\|_*, \beta\|G\|_F)$.
4. **Scale invariance:** $\lambda^*(cG) = c\lambda^*(G)$ and $\mathrm{LMO}_{\mathcal{B}_\kappa}(cG) = \mathrm{LMO}_{\mathcal{B}_\kappa}(G)$ for all $c > 0$. *(Verified in `NormEquivalence.lean`, `DualityLMO.lean`.)*

### Proposition 2 (Dual Smoothness and Oracle Continuity)
On the dense full-budget set $\{\mathrm{rank}(G) > \kappa\}$, $\|\cdot\|_\kappa^*$ is $C^1$ Fréchet differentiable with gradient $-\mathrm{LMO}_{\mathcal{B}_\kappa}(G)$ and smooth tail asymptotics $s_i^* = \sigma_i / \lambda^* - \mathcal{O}((\sigma_i/\lambda^*)^3)$. *(Verified in `DualityLMO.lean`.)*

---

## 3. FANS: Factored Augmented Newton--Schulz

### Theorem 3 (Augmented Polar Identity)
For $G \in \mathbb{R}^{m\times r}$ ($m \ge r$) and $\lambda > 0$, form $G_{\mathrm{aug}} = \begin{bmatrix} G \\ \lambda I_r \end{bmatrix} \in \mathbb{R}^{(m+r)\times r}$ with polar factor $U_{\mathrm{aug}} = \begin{bmatrix} X_\lambda \\ C_\lambda \end{bmatrix}$. Then $G_{\mathrm{aug}}^\top G_{\mathrm{aug}} = G^\top G + \lambda^2 I_r$, $X_\lambda^\top X_\lambda + C_\lambda^\top C_\lambda = I_r$, and identically
$$X_\lambda = G(\lambda^2 I_r + G^\top G)^{-1/2}, \qquad C_\lambda = \lambda(\lambda^2 I_r + G^\top G)^{-1/2}, \qquad \mathrm{tr}(I_r - C_\lambda) = \Phi_G(\lambda).$$
Because the augmented singular values lie inside $[\lambda / \sqrt{\sigma_1^2 + \lambda^2}, 1]$, **FANS** factors $X_k = \hat{G} Z_k$ and $C_k = \mu Z_k$ using strictly $r \times r$ odd-quintic updates $Z_{k+1} = Z_k P_{\mathrm{opt}}^{(k)}(B_k)$ on $B_k = Z_k^\top (S_0 + \mu^2 I_r) Z_k$. *(Verified in `AugmentedPolar.lean`.)*

### Theorem 4 (Quintic FANS Convergence, Feasibility, and Work-Matched MACs)
For standard Quintic NS $q(u) = \frac{15}{8}u - \frac{5}{4}u^3 + \frac{3}{8}u^5$: $1 - q(u) = \frac{1}{8}(1-u)^3(8 + 9u + 3u^2)$ contracts cubically ($1 - q(u) \le \frac{5}{2}(1-u)^3$) while preserving $[\mu_0, 1]$ invariance without overshoot. On $m = 4r$ FFN layers, FANS requires $31 r^3$ MACs at $K=3$ ($< 45 r^3$ for 5-step Muon at rank $r$). *(Verified in `AugmentedPolar.lean`.)*

### Theorem 5 (Certified Schatten-8 Spectral Envelope and Step-0 Gram Reuse)
Defining $\hat{G} = \alpha^{-1} G_n$ with $S_0 = G_n^\top G_n$ ($\mathrm{tr}(S_0) = 1$) and $g = \sigma(S_0)^{1/2}$, the matrix-free Schatten-8 scalar norm $\alpha = \min(1,\ \|S_0^2\|_F^{1/2})$ requires **zero extra matmuls** (reusing $S_0$), guarantees every rescaled squared singular value satisfies $\alpha^{-2}\sigma_i^2(G_n) \le 1$, and matches the exact spectral norm within $r^{1/8}$ worst-case. *(Verified in `AugmentedPolar.lean`.)*

### Theorem 6 (Unconditionally Non-Negative Log-Newton Denominator)
Solving $\Psi_{\hat{G}}(\mu) = \kappa$ in log-space $\theta = \ln \mu$ requires computing $-\Phi'(\mu)\mu = \mathrm{tr}(C - C^3)$ at the polar limit. Under polynomial approximation $C_K = \mu Z_K$, substituting $\mathrm{tr}(C_K - C_K^3)$ can flip sign under minimax overshoot ($100/100$ observed failures), whereas $d_K := \mathrm{tr}(C_K X_K^\top X_K) = \sum_i c_i x_i^2 \ge 0$ is **unconditionally non-negative** for all iterates and matches $\mathrm{tr}(C - C^3)$ identically at convergence. *(Verified in `AugmentedPolar.lean`.)*

### Theorem 7 (Universal Curvature Bound and Dimension-Free Quadratic Basin)
In $\theta = \ln \mu$, $g(\theta) = \Phi(\hat{G}, e^\theta)$ satisfies $|g''(\theta)| \le 2|g'(\theta)|$ universally across *all* dimensions $r$ and *all* nonzero spectra, certifying monotonic contraction for $|e_0| \le 0.62$ and dimension-free quadratic convergence $|e_{t+1}| \le 1.35\, e_t^2$ for $|e_t| \le 0.4$. *(Verified in `LogNewtonCurvature.lean`.)*

---

## 4. Breaking the Monotonicity Ceiling: `SAGION` & `SAGION+`

### Theorem 8 (Monotonicity Ceiling of Static Unitarily Invariant LMOs)
Let $\mathcal{D} \subset \mathbb{R}^{m\times n}$ be any compact symmetric gauge ball (unitarily and sign invariant, $|s_i| \le 1$). By von Neumann's trace inequality and coordinate-swap rearrangement, every maximizer $\Delta^* \in \arg\max_{S\in\mathcal{D}}\langle G, S\rangle$ preserves singular-value order: $\sigma_i(G) > \sigma_j(G) \implies s_i^* \ge s_j^*$. Consequently, *no* static LMO can weight an intermediate mode strictly higher than the top mode ($s_{\mathrm{mid}}^* / s_{\mathrm{hi}}^* \le 1$), making flat Muon ($1/1 = 1$) the tightest possible static ceiling against top-mode HVP curvature spikes. *(Verified in `StaticCeiling.lean`.)*

### Theorem 9 (Two-Sided Band-Pass Filter, Interior Peak, and Lipschitz Smoothness)
Composing FANS tail suppression with a shifted inverse-root top-curvature tilt ($\delta > 0, p \in (0,1)$) induces the scalar transfer:
$$g_{\lambda,\delta,p}(\sigma) := \frac{\sigma}{\sqrt{\sigma^2 + \lambda^2}}(\sigma + \delta)^{-p} \qquad (\sigma \ge 0).$$
Then: (1) $g(0) = 0$ and $0 \le g(\sigma) \le \min(\frac{\sigma}{\lambda\delta^p},\ (\sigma+\delta)^{-p}) \le \delta^{-p}$; (2) $g$ attains a unique interior global peak $\sigma_* \in (\lambda\sqrt{(1-p)/p},\ \lambda\sqrt{2(1-p)/p} + (2\lambda^2\delta/p)^{1/3} + 1)$ and strictly decays on $[\sigma_*, \infty)$; and (3) $g$ is globally $L_{\mathrm{BP}}$-Lipschitz with $L_{\mathrm{BP}} = \max(\frac{1}{\lambda\delta^p}, \frac{p}{\delta^{p+1}})$. *(Verified in `BandpassSagion.lean`.)*

### Theorem 10 (Schatten-4 Envelope on $B$, Polar Grams, Equivariance, and Sagitta Feasibility)
Given gradient/momentum matrix $M = U\mathrm{diag}(\sigma)V^\top$ and polar factor $P = UV^\top$:
1. **Linear-$\sigma$ spectral matrix:** $B := \frac{1}{2}(P^\top M + M^\top P) = V\mathrm{diag}(\sigma)V^\top$, whereas single-polar surrogates $X_\lambda^\top M + \lambda C_\lambda$ compute $\sqrt{\sigma_i^2 + \lambda^2}$ instead of linear $\sigma_i$, blurring low/mid-band conditioning (`+4.64` to `+5.05 mnats` loss regression).
2. **Certified Schatten-4 normalization:** Normalizing $B_n = B / \|B\|_F$ by $U_4 = \min(1, \|B_n^2\|_F^{1/2})$ bounds $\|B_n\|_{\mathrm{op}} \le U_4$ within $(U_4 / s_1)^4 \le \min(r, s_1^{-2})$, guaranteeing $T = (\widehat{B} + \delta I_r)^{-p}$ has spectrum strictly in $[(1+\delta)^{-p}, \delta^{-p}]$ with condition number $\le (1+\delta)/\delta$.
3. **Equivariance & Sagitta feasibility:** `(M, P) -> (Q_L M Q_R^T, Q_L P Q_R^T)` preserves $X T$ equivariantly, and contractive tilt $t_i = (\frac{\delta}{\hat{\sigma}_i+\delta})^p \in (0, 1]$ preserves $\Psi(t \odot s) \le \Psi(s) \le \kappa$. *(Verified in `BandpassSagion.lean`.)*

### Theorem 11 (Three-Band SNR Separation: `SAGION` vs. Muon & `Sagitta-LMO`)
For any three-band spectrum $0 < \varepsilon < \sigma_* < \Sigma_{\mathrm{hi}}$, `SAGION` strictly attenuates both the bottom noise $\varepsilon$ and top spike $\Sigma_{\mathrm{hi}}$ relative to the passband peak $\sigma_*$ ($g(\varepsilon) < g(\sigma_*)$, $g(\Sigma_{\mathrm{hi}}) < g(\sigma_*)$, ratio $g(\sigma_*)/g(\Sigma_{\mathrm{hi}}) > 1$), whereas monotone `Sagitta-LMO` strictly suppresses $\sigma_*$ relative to $\Sigma_{\mathrm{hi}}$ and Muon gives equal unit weight to all three bands. *(Verified in `BandpassSagion.lean`.)*

### Theorem 12 (`SAGION+` Energy Conservation and Role-Selective Smoothness)
`SAGION+` allocates Attention-vs-MLP curvature parameters (`Q/K`: $c=0.88, p=0.25, 0.85\times$; `V`: $c=0.92, p=0.35, 0.80\times$; `O`: $c=0.92, p=0.25, 0.95\times$; `MLP`: $c=0.96, p=0.20, 1.15\times$) paired with EMA row-variance normalization (`beta2 = 0.95`) on MLP rows, rescaled so $\|\mathrm{scaleRows}(\Delta, s)\|_F = \|\Delta\|_F$ identically and matched in RMS to the polar reference. Each role's quadratic smoothness shrinks strictly as $L_{\kappa_\ell} \le c_\ell(2-c_\ell) r_\ell L_{F,\ell} < r_\ell L_{F,\ell}$. *(Verified in `BandpassSagion.lean`.)*

---

## 5. Convergence, Spiked SNR, and $\mu$P Width Scaling

Let $f$ be $L_\kappa$-smooth in $\|\cdot\|_\kappa^* / \|\cdot\|_\kappa$ with bounded-variance unbiased stochastic gradients ($\sigma_F^2$) and $\delta$-inexact LMO steps:
- **Lemma 1 (Smoothness Tightening):** $L_\kappa \le \min(\gamma(\kappa)^2 L_{\mathrm{op}}, \beta(\kappa)^2 L_F)$. *(Verified in `Convergence.lean`.)*
- **Theorem 13 (Deterministic Rate):** Unconstrained deterministic `Sagitta-LMO` converges at $\frac{1}{T}\sum_t \|G_t\|_\kappa^* \le \frac{1+\delta}{1-\delta}\sqrt{\frac{2 L_\kappa \Delta_0}{T}} = \mathcal{O}(T^{-1/2})$. *(Verified in `Convergence.lean`.)*
- **Theorem 14 (Stochastic Momentum Rate):** With EMA momentum parameter $\alpha = \Theta(T^{-1/2})$ and $\eta = \Theta(T^{-3/4})$, $\frac{1}{T}\sum_t \mathbb{E}[\|\nabla f(W_t)\|_\kappa^*] = \mathcal{O}(T^{-1/4})$. *(Verified in `Convergence.lean`.)*
- **Theorem 15 (Weight-Decayed Frank--Wolfe Rate):** With decoupled decay ($R = \eta/\gamma$) and $W_0 \in R\mathcal{B}_\kappa$, iterates remain strictly invariant inside $R\mathcal{B}_\kappa$ ($\|W_t\|_{\mathrm{op}} \le \gamma(\kappa)R$, $\|W_t\|_F \le \beta(\kappa)R$) and converge in Frank--Wolfe gap at $\mathcal{O}(T^{-1/4}) + \varepsilon_{\mathrm{LMO}}$, with nested inclusion $\mathcal{B}_{\kappa_1} \subseteq \mathcal{B}_{\kappa_2}$ ($\kappa_1 \le \kappa_2$). *(Verified in `Convergence.lean`.)*
- **Theorem 16 (Spiked-Noise SNR Separation vs. Muon & F-Muon):** On a rank-$k$ spiked spectrum ($\sigma$ signal, $\varepsilon$ tail noise, $\kappa \in (k, r)$), `Sagitta-LMO` caps dimension-free noise energy $E_{\mathrm{noise}} \le 2(\kappa - k + k\xi)$, beating Muon's SNR by $\Omega(\frac{r-k}{\kappa-k})$ as $\varepsilon/\sigma \to 0$, whereas F-Muon retains $E_{\mathrm{noise}} \ge (1-\omega)^2(r-k) = \Theta(r)$. *(Verified in `SNRSeparation.lean`.)*
- **Proposition 3 ($\mu$P Width Scaling):** Setting $\eta = \eta_0 \sqrt{d_{\mathrm{out}}/d_{\mathrm{in}}}$ yields $\Theta(1)$ aligned feature learning and RMS-matched calibration $\eta_{\mathrm{SAGION}} = \eta_{\mathrm{Muon}} / \sqrt{c(2-c)}$. *(Verified in `SNRSeparation.lean`.)*

---

## 6. Empirical Validation (32-Chip TPU v4-64 on FineWeb-Edu)

### 6.1 Numerical Fidelity & Single-Chip TPU v4 Benchmarks ([analysis/REPORT.md](analysis/REPORT.md))
- **FANS LMO Accuracy ($n=75$ matrices/point, $m,n\in[256,1024]$):** Median static LMO error drops from `65.84%` to **`0.55%`** at $K=4$ (`0.58%` at $K=5$) with **0 NaNs**; 2,000-step non-stationary tracking maintains `0.04%–0.59%` $\lambda^*$ error with **0 negative denominators** (`100/100` failures under $\mathrm{tr}(C_K - C_K^3)$).
- **TPU v4 SwiGLU ($d=2048\to 8192$):** $K=3$ FANS executes in **`8.201 ms/step`** vs. 5-step `Muon-PE5` at `9.824 ms/step` (**`16.5%` faster**), improving iso-wall loss (`400 vs. 330 steps`) from `0.08833 ± 0.00028` to **`0.08575 ± 0.00028`**.

### 6.2 125M Causal Ablations (1.007B Tokens, 3,840 Steps)

![125M x 1B Causal Ablations and Knockouts](paper/figures/fig3_125m_ablations.png)

| Configuration (`wd=0.05`) | Val Loss ($\downarrow$) | Val PPL ($\downarrow$) | $\Delta$ vs. Muon (mnats) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `Muon-PE5` (`lr=0.025`, baseline) | `2.87041` | `17.644` | `0.00` | Calibrated baseline |
| `NorMuon-PE5` (`lr=0.025`) | `2.86933` | `17.625` | `-1.08` | Row normalization alone |
| `Sagitta-LMO` (`c=0.85, K=6`) | `2.87015` | `17.640` | `-0.26` | Monotone static ceiling |
| `Top-Tilt Only` (`p=0.25`, no FANS) | `2.86673` | `17.580` | `-3.68` | Unchecked tail noise |
| **`SAGION`** (`lr=0.025`, $c=0.90, p=0.25$) | `2.86059` | `17.472` | **`-9.83`** | **`2.5x` non-additive synergy** |
| **`SAGION`** (`lr=0.015`) | **`2.85666`** | **`17.403`** | **`-13.76`** | **`3.5x` synergy (`3.0x`+ beat)** |
| **`SAGION+`** (`lr=0.015`) | **`2.84818`** | **`17.256`** | **`-22.23`** | Role geometry + MLP row norm |
| *Knockouts (`lr=0.025` except SP)* | | | | |
| `SAGION+` (`lr=0.025`) | `2.85216` | `17.325` | `-18.26` | Role-selective Band-Pass + MLP norm |
| $\hookrightarrow$ minus MLP row-norm | `2.85353` | `17.349` | `-16.88` (`+1.37`) | Row normalization contributes `-1.37 mn` |
| $\hookrightarrow$ minus FANS tail trim | `2.85834` | `17.433` | `-12.07` (`+6.19`) | FANS tail suppression essential (`+6.19 mn`) |
| $\hookrightarrow$ Single-Polar $B_{\mathrm{fans}}$ (`lr=0.015`) | `2.85323` | `17.344` | `-17.18` (`+5.05`) | Linear-$\sigma$ $B$ critical (`+5.05 mn` vs. `SAGION+`) |
| $\hookrightarrow$ Fast-$S_0$ ($G^\top G$ approx) | `2.86841` | `17.609` | `-2.00` (`+16.25`) | Quadratic spectrum fails (`+16.25 mn`) |
| `Muon-PE5` + Role LR Multipliers Only | `2.87188` | `17.670` | `+1.47` (`+19.73`) | Naive LR scaling hurts Muon |

### 6.3 125M Multi-Seed Validation (3.004B Tokens, 3 Paired Seeds `{42, 1337, 2026}`)

![125M x 3B Validation Trajectories](paper/figures/fig4_125m_3b_trajectories.png)

| Optimizer (`lr=0.015, wd=0.05`) | Val Loss ($\downarrow$) | Val PPL ($\downarrow$) | $\Delta$ Muon (mn) | Tok Save | Wall Save vs. M / NM | ms/step (MFU) | `ZeroShot9` | `8T` (no `BoolQ`) | `LAMBADA` PPL ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Muon-PE5` | `2.72144 ± 0.00119` | `15.202 ± 0.018` | `0.00` | --- | --- | `95.15` (`24.12%`) | **`44.47 ± 0.56%`** | `42.50 ± 0.53%` | `83.28 ± 4.27` |
| `NorMuon-PE5` | `2.72007 ± 0.00086` | `15.181 ± 0.013` | `-1.37` | `+1.10 ± 0.27%` | `-0.30%` / --- | `96.50` (`23.78%`) | `43.88 ± 0.53%` | `41.85 ± 0.29%` | `89.95 ± 4.84` |
| **`SAGION`** | `2.71134 ± 0.00198` | `15.049 ± 0.030` | `-10.10` | `+6.08 ± 1.11%` | `+4.04%` / `+4.79%` | `97.22` (`23.60%`) | `44.11 ± 0.26%` | `42.22 ± 0.32%` | `82.53 ± 5.00` |
| **`SAGION+`** | **`2.70473 ± 0.00079`** | **`14.950 ± 0.012`** | **`-16.71`** | **`+8.71 ± 0.57%`** | **`+5.32%` / `+6.14%`** | `98.69` (`23.25%`) | `44.10 ± 0.65%` | **`42.93 ± 0.22%`** | **`76.63 ± 2.73`** |

### 6.4 350M Zero-Shot Scale-Up (10.000B Tokens, Zero Retuning)

![350M x 10B Scale-Up Pretraining](paper/figures/fig5_350m_10b_scaling.png)

| Optimizer (`lr=0.012, wd=0.05`) | Val Loss (PPL) | $\Delta$ Muon / NM (mn) | Tok Save | Wall Save | ms/step (MFU) | `ZeroShot9` | `8T` Avg | `MMLU 5-shot` | `MMLU-STEM` 5-shot |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Muon-PE5` | `2.43057` (`11.365`) | `0.00` / `+1.70` | --- | --- | `246.69` (`27.67%`) | `49.15%` | `47.68%` | `24.56%` | `25.09%` |
| `NorMuon-PE5` | `2.42887` (`11.346`) | `-1.70` / `0.00` | `+1.26%` | `+0.87%` | `247.67` (`27.56%`) | `48.94%` | `47.80%` | `24.41%` | `24.55%` |
| **`SAGION`** | `2.42790` (`11.335`) | `-2.67` / `-0.97` | `+1.73%` | `-0.48%` | `252.24` (`27.06%`) | `48.97%` | `47.44%` | `24.24%` | `24.87%` |
| **`SAGION+`** | **`2.42703` (`11.325`)** | **`-3.54` / `-1.84`** | **`+2.44%`** | `-0.25%` | `253.49` (`26.93%`) | **`49.33%`** | **`48.04%`** | **`25.83%`** | **`28.01%`** |

![Downstream Task Breakdown](paper/figures/fig6_downstream_radar_or_bars.png)

---

## Acknowledgments

This work was supported with Cloud TPUs provided by **Google's TPU Research Cloud (TRC)**. The author sincerely thanks the Google TRC team for providing the Cloud TPU v4-64 compute resources enabling all benchmarks and pretraining experiments reported in this manuscript.
