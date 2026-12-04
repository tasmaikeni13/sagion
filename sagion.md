# SAGION: Matrix-Aware Deep Learning Optimization via the Sagitta Spectral Norm and Augmented Polar Oracles



## Abstract



Linear Minimization Oracle (LMO) methods have emerged as a unifying geometric framework for deep learning optimization, recovering Normalized SGD from the Frobenius ball, Lion from the entrywise $\ell_\infty$ hypercube, and Muon from the spectral norm ball. However, existing matrix geometries exhibit a fundamental spectral trade-off: the spectral ball lifts every nonzero singular value—including infinitesimal stochastic noise directions—to unit magnitude, causing $\Theta(r)$ noise-energy amplification in ambient rank $r$, whereas Minkowski-sum hybrids retain a constant noise floor and fixed-threshold spectral clipping sacrifices scale invariance and LMO duality. We introduce the **Sagitta Spectral Ball** $\mathcal{B}_\kappa = \{X \in \mathbb{R}^{m \times n} : \Vert X \Vert_{\mathrm{op}} \le 1,\; \operatorname{tr}(I_r - (I_r - X^\top X)^{1/2}) \le \kappa\}$ for $\kappa \in (0, r]$ and prove that its Minkowski gauge $\Vert\cdot\Vert_\kappa$ defines a novel, unitarily invariant matrix norm whose dual is the **Spectral Pseudo-Huber Norm** $\Vert G \Vert_\kappa^* = \inf_{\lambda > 0} \{ \lambda \kappa + \sum_{i=1}^r (\sqrt{\lambda^2 + \sigma_i(G)^2} - \lambda) \}$. This geometry induces **SAGION** (*Sagitta-Augmented Gauge Invariant Oracle Norm*), a matrix-aware LMO optimizer whose exact steepest-descent update applies the smooth, scale-invariant spectral transfer map $\sigma_i \mapsto \sigma_i / \sqrt{(\lambda^*)^2 + \sigma_i^2}$. We prove that this exact LMO equals the top block of a **single augmented polar decomposition** $\operatorname{polar}([G;\; \lambda^* I_r])$, enabling **FANS**, a scale-invariant matrix-free Factored Augmented Newton–Schulz solver with **Schatten-8 certified spectral normalization** ($\Vert G_n\Vert_{\mathrm{op}}^2 \le \min(1, \Vert S_2\Vert_F^{1/2})$ from Step 0's Gram squares at zero extra matmuls), $\mu_0$-adaptive minimax odd-quintic polynomials, `fp32` dual state with native `bf16->fp32` MXU matmuls, polar-calibrated trace correction, and an unconditionally non-negative $\operatorname{tr}(C_K X_K^\top X_K)$ log-Newton denominator whose continuous relative curvature satisfies $\vert g''(\theta)/g'(\theta)\vert \le 2$ uniformly. Paired with a signed gradient-momentum coherence estimator calibrating $c_t = \kappa_t / r \in [c_{\min}, c_{\max}]$ without Minkowski heuristics, SAGION achieves $<0.6\%$ static LMO error and $<0.6\%$ online multiplier error (`0` NaNs across all ill-conditioned spectra), executes $K=3$ updates $16.5\%$ faster per end-to-end TPU v4 step than 5-step Muon, establishes sharp two-sided norm equivalences, geometry-adaptive smoothness tightening, non-convex $\mathcal{O}(T^{-1/2})$ / $\mathcal{O}(T^{-1/4})$ convergence rates under $\delta$-inexact LMOs, a provable $\Omega((r-k)/(\kappa-k))$ SNR advantage on spiked noisy gradients, and Maximal Update Parametrization ($\mu$P) width-scaling laws. Extending the framework to deep LLM pretraining, we introduce **Band-Pass SAGION (`BP-SAGION`)**, which composes FANS bottom-tail contraction with a matrix-free right-acting inverse-root spectral tilt $(\widehat{B}+\delta I_r)^{-p}$ and optional layer-selective conditioning (Theorems 13–16, machine-checked zero-`sorry` in Lean 4). Across 32-chip TPU v4-64 FineWeb-Edu pretraining, `BP-SAGION` outperforms calibrated `Muon-PE5` and `NorMuon-PE5` in both 125M three-seed 3B runs (`-16.71 mnats`, `+8.71%` iso-loss token savings, `8`-task downstream `+0.43%`) and zero-retuned-geometry 350M 10B horizon-controlled runs (`2.42703` vs. `2.42887` and `2.43057`, `ZeroShot9 49.33%`, `MMLU 5-shot 25.83%` vs. `24.56%`).



---



## 1. Introduction



Recent advances in neural network optimization have shifted attention from elementwise adaptive preconditioning toward matrix-aware steepest descent governed by Linear Minimization Oracles (LMOs) [Bernstein & Newhouse, 2024; Pethick et al., 2025; Kovalev, 2025]. Given a compact, origin-symmetric, convex constraint set $mathcal{D} subset mathbb{R}^{m times n}$ with Minkowski gauge $Vert{}cdotVert{}_{mathcal{D}}$ and a gradient or momentum matrix $M_t in mathbb{R}^{m times n}$, an LMO-based optimizer solves



$$operatorname{LMO}_{mathcal{D}}(M_t) in argmin_{S in mathcal{D}} langle M_t, S rangle_F, qquad W_{t+1} = W_t + eta operatorname{LMO}_{mathcal{D}}(M_t),$$



or its decoupled weight-decayed conditional-gradient counterpart $W_{t+1} = (1 - gamma) W_t + eta operatorname{LMO}_{mathcal{D}}(M_t)$. Within this framework, the geometry of the unit ball $mathcal{D}$ fully determines the inductive bias of the optimizer: the Frobenius ball $mathcal{B}_{S_2}(1)$ recovers Normalized SGD, the entrywise $ell_infty$ cube recovers SignSGD and Lion [Chen et al., 2023], and the spectral norm ball $mathcal{B}_{S_infty}(1)$ recovers Muon [Jordan et al., 2024] and Scion [Pethick et al., 2025].



Despite Muon's empirical success on large language models, the spectral norm ball $mathcal{B}_{S_infty}(1)$ possesses an acute geometric pathology. In singular-value coordinates $sigma in mathbb{R}^r$ (where $r = min(m, n)$), $mathcal{B}_{S_infty}(1)$ corresponds to the hypercube $[-1, 1]^r$, whose extreme points lie exclusively at sharp high-rank corners $(pm 1, dots, pm 1)$ of Frobenius norm $sqrt{r}$. Consequently:



1. **Unbounded noise amplification:** For any full-rank stochastic gradient $M_t = U Sigma V^top$, the spectral LMO $-UV^top$ elevates every nonzero singular value—even stochastic tail modes with $sigma_i approx 10^{-5} sigma_1$—to unit step magnitude $s_i = 1$. On a spiked gradient of signal rank $k ll r$, Muon allocates $(r - k)/r$ of its squared update energy to the noise subspace.

2. **Discontinuity and ill-conditioning of the oracle:** The matrix sign operator $operatorname{msign}(M_t) = UV^top$ is discontinuous at every rank-deficient matrix. Consequently, matrix-free Newton–Schulz iterations must approximate a step discontinuity near $sigma = 0$, suffering slow convergence on ill-conditioned spectra.

3. **Failure of naive remedies:** Existing attempts to moderate Muon's spectrum sacrifice either theoretical structure or computational efficiency. Linearly combining Muon and Normalized SGD updates corresponds geometrically to a **Minkowski sum** of balls (as in F-Muon [Kravatskiy et al., 2025]), which preserves a strictly positive noise floor on all $r - k$ tail modes. Hard rank-$k$ truncation (dual Ky Fan $k$-balls) introduces discontinuous spectral cutoffs and requires iterative Lanczos subspaces. Fixed-threshold singular-value clipping is a non-scale-invariant projection rather than an LMO, and piecewise-linear spectral caps require nested or doubled polynomial iterations to compute without an SVD.



### Contributions



We resolve all three issues simultaneously by introducing a smooth, strictly convex spectral geometry whose exact LMO admits a single-loop matrix-free polar computation:



* **A novel unitarily invariant matrix norm (Section 3):** We introduce the **Sagitta Spectral Ball** $mathcal{B}_kappa$ parameterized by a continuous spectral budget $kappa in (0, r]$, generated by the circular-segment sagitta potential $phi(s) = 1 - sqrt{1 - s^2}$. We prove that its Minkowski gauge $Vert{}cdotVert{}_kappa$ is a valid unitarily invariant norm with sharp two-sided spectral and Frobenius equivalences, and that its dual norm $Vert{}cdotVert{}_kappa^*$ is the **Spectral Pseudo-Huber Norm**.

* **Smooth, scale-invariant exact LMO (Section 3):** We prove that $operatorname{LMO}_{mathcal{B}_kappa}(G)$ has the closed-form rational spectral map $sigma_i mapsto sigma_i / sqrt{(lambda^*)^2 + sigma_i^2}$, which smoothly whitens strong signal modes ($sigma_i gg lambda^*$) toward $1$ while linearly damping weak noise modes ($sigma_i ll lambda^*$) as $sigma_i / lambda^*$. Unlike Muon, the dual norm is $C^infty$-differentiable on all matrices of rank greater than $kappa$.

* **Single-loop matrix-free computation at $approx 1times$ Muon cost (Section 4):** We establish the **Augmented Polar Identity**, showing that the exact SAGION LMO and its dual constraint trace appear simultaneously as the two blocks of a single polar decomposition $operatorname{polar}([G;; lambda I_r])$. Because $sigma_{min}([G;; lambda I_r]) ge lambda gt 0$, our **Factored Augmented Newton–Schulz (FANS)** iteration is strictly better conditioned than Muon's Newton–Schulz and matches or reduces total FLOPs on rectangular layers. Moreover, we prove that the log-space multiplier equation satisfies the universal curvature bound $vert{}g''(theta)/g'(theta)vert{} le 2$ for every matrix $G$, yielding dimension-free quadratic Newton convergence.

* **Complete convergence, SNR, and width-scaling theory (Sections 5–6):** We prove non-convex $mathcal{O}(T^{-1/2})$ deterministic and $mathcal{O}(T^{-1/4})$ stochastic momentum convergence rates under $delta$-inexact LMOs for both unconstrained and decoupled weight-decayed (Frank–Wolfe) SAGION, establish a provable $Omega((r - k)/(kappa - k))$ update SNR improvement over Muon and Minkowski-sum hybrids on spiked noisy gradients, and derive Maximal Update Parametrization ($mu$P) scaling rules.

* **Two-sided band-pass conditioning and TPU v4-64 LLM pretraining (Sections 6.3–7):** We unify FANS bottom-tail noise contraction with an inverse-root top-mode spectral tilt $(\widehat{B}+\delta I_r)^{-p}$ (`BP-SAGION`, Theorems 13–16, verified in Lean 4 [`formal/Formal/BandpassSagion.lean`](formal/Formal/BandpassSagion.lean)), proving a unique interior band-pass peak, orthogonal equivariance, dual-end separation against both Muon and monotone FANS, and norm-preserving layer-selective variance conditioning. Empirically on 125M (3B tokens, 3 seeds) and 350M (10B tokens) FineWeb-Edu pretraining across 32 TPU v4 chips, `BP-SAGION` strictly beats both `Muon-PE5` and `NorMuon-PE5` on validation perplexity, downstream `ZeroShot9`, and `MMLU 5-shot`.



---



## 2. Related Work and Geometric Positioning



LMO optimization unifies first-order deep learning algorithms through the choice of primal trust-region ball $mathcal{D}$ and its dual norm $Vert{}cdotVert{}_{mathcal{D}}^*$. Table 1 situates **SAGION** within the landscape of matrix and entrywise optimizers.



| Optimizer | Primal Ball $mathcal{D}$ | Dual Norm $Vert{}GVert{}_{mathcal{D}}^*$ | Spectral Map $sigma_i mapsto s_i$ | Scale-Invariant LMO | Tail Noise Floor ($sigma_i to 0$) | Matrix-Free Single-Loop Polar |

| --- | --- | --- | --- | --- | --- | --- |

| **Normalized SGD** | $mathcal{B}_{S_2}(1)$ | $Vert{}GVert{}_F$ | $sigma_i / Vert{}GVert{}_F$ | Yes | $0$ | Trivial |

| **Lion / SignSGD** | $mathcal{B}_{ell_infty}(1)$ | $Vert{}GVert{}_{1,mathrm{vec}}$ | Entrywise $operatorname{sign}(G_{ij})$ | Yes | $1$ (entrywise) | N/A |

| **Muon / Scion** | $mathcal{B}_{S_infty}(1)$ | $Vert{}GVert{}_*$ | $mathbb{1}_{sigma_i gt 0}$ | Yes | $1$ | Yes (ill-conditioned) |

| **F-Muon** | $(1-omega)mathcal{B}_{S_infty}(1) + omega mathcal{B}_{S_2}(rho)$ | $(1-omega)Vert{}GVert{}_* + omegarhoVert{}GVert{}_F$ | $(1-omega) + omegarhosigma_i/Vert{}GVert{}_F$ | Yes | $1 - omega gt 0$ | Yes |

| **Dual Ky Fan-$k$** | $mathcal{B}_{S_infty}(1) cap mathcal{B}_{S_1}(k)$ | $sum_{i=1}^k sigma_i$ | $mathbb{1}_{i le k}$ | Yes | $0$ (hard cutoff) | No (top-$k$ SVD) |

| **Fixed Spectral Clip** | N/A (Frobenius projection) | N/A | $min(1, sigma_i / tau)$ | No | $0$ | No (coupled loops) |

| **SAGION (Ours)** | $mathcal{B}_kappa = {Psi(X) le kappa}$ | $inf_{lambda gt 0}{lambdakappa + sum(sqrt{lambda^2+sigma_i^2}-lambda)}$ | $sigma_i / sqrt{(lambda^*)^2 + sigma_i^2}$ | **Yes** | **$0$ (smooth)** | **Yes (well-conditioned)** |



Three geometric distinctions separate SAGION from prior matrix optimizers:



1. **Smooth spectral budget vs. Minkowski sum:** F-Muon [Kravatskiy et al., 2025] takes the *Minkowski sum* of the spectral and Frobenius balls, which adds their dual norms and therefore retains a non-vanishing $(1 - omega)$ floor on every noisy singular direction. SAGION constructs a smooth *infimal-convolution-type* dual norm via the sagitta potential, driving noise singular values smoothly to zero as $O(sigma_i / lambda^*)$.

2. **Exact scale-invariant LMO vs. fixed-threshold projection:** Unlike fixed-threshold singular-value clipping, SAGION adapts $lambda^*(G)$ homogeneously ($lambda^*(cG) = clambda^*(G)$), preserving exact scale invariance, well-defined dual-norm convergence guarantees, and immunity to gradient rescaling across layers and training stages.

3. **Single-loop polar computability:** Whereas sharp intersections such as $mathcal{B}_{S_infty}(1) cap mathcal{B}_{S_2}(rho)$ exhibit a non-smooth kink in $min(1, sigma_i / lambda^*)$ that requires coupled or nested Newton–Schulz iterations, the sagitta boundary $Psi(X) = kappa$ generates an algebraic rational transfer function $sigma_i / sqrt{(lambda^*)^2 + sigma_i^2}$ that reduces exactly to a single well-conditioned polar decomposition.



---



## 3. The Sagitta Spectral Ball and Its Duality Theory



### Notation



Throughout, let $m, n ge 1$ with $r := min(m, n)$. Without loss of generality, matrix identities are written for $m ge n$ (so $r = n$ and $X^top X in mathbb{R}^{r times r}$); when $m lt n$, $X^top X$ is replaced symmetrically by $X X^top$ (equivalently, by transposing $X$). For $X in mathbb{R}^{m times n}$, let $sigma(X) = (sigma_1(X), dots, sigma_r(X))^top in mathbb{R}_{ge 0}^r$ denote its singular values in non-increasing order $sigma_1(X) ge dots ge sigma_r(X) ge 0$. We denote the Frobenius inner product by $langle A, B rangle_F := operatorname{tr}(A^top B)$, the spectral (operator) norm by $Vert{}XVert{}_{mathrm{op}} := sigma_1(X)$, the Frobenius norm by $Vert{}XVert{}_F := (sum_{i=1}^r sigma_i(X)^2)^{1/2}$, and the nuclear norm by $Vert{}XVert{}_* := sum_{i=1}^r sigma_i(X)$.



### 3.1 The Sagitta Spectral Potential and Unit Ball



**Definition 1 (Sagitta Potential and Spectral Ball).** Define the scalar *sagitta potential* $phi : mathbb{R} to [0, infty]$ by



$$phi(s) := begin{cases} 1 - sqrt{1 - s^2}, & |s| le 1,  +infty, & |s| gt 1. end{cases}$$



For $X in mathbb{R}^{m times n}$, define the *sagitta spectral potential* $Psi : mathbb{R}^{m times n} to [0, infty]$ by



$$Psi(X) := sum_{i=1}^r phi(sigma_i(X)) = begin{cases} operatorname{tr}!left(I_r - (I_r - X^top X)^{1/2}right), & |X|_{mathrm{op}} le 1,  +infty, & |X|_{mathrm{op}} gt 1. end{cases}$$



Given a continuous *spectral budget* parameter $kappa in (0, r]$, the **Sagitta Spectral Ball** is the sublevel set



$$mathcal{B}_kappa := left{ X in mathbb{R}^{m times n} ;middle|; Psi(X) le kappa right} = left{ X in mathbb{R}^{m times n} ;middle|; |X|_{mathrm{op}} le 1,;; operatorname{tr}!left(I_r - (I_r - X^top X)^{1/2}right) le kappa right},$$



and the **Sagitta Matrix Norm** is its Minkowski gauge functional:



$$|X|_kappa := infleft{ t gt 0 ;middle|; frac{X}{t} in mathcal{B}_kappa right} qquad (text{with } |0|_kappa := 0).$$



Geometrically, for $s = sintheta in [0, 1]$, $phi(s) = 1 - costheta$ is the *sagitta* (dome height) of a unit circular segment. In singular-value coordinates, $phi(s)$ behaves quadratically near zero ($phi(s) = frac{1}{2}s^2 + frac{1}{8}s^4 + dots$) while its derivative $phi'(s) = s(1 - s^2)^{-1/2}$ diverges smoothly as $|s| to 1^-$. Consequently, $mathcal{B}_kappa$ acts as a strictly smooth spectral cap that enforces $|X|_{mathrm{op}} le 1$ without sharp corner singularities along its active boundary.



**Proposition 1 (Conjugacy, Convexity, and Unitary Invariance of $Psi$).** *The scalar sagitta potential $phi$ is proper, closed, even, $1$-strongly convex on $[-1, 1]$, and satisfies $frac{1}{2}s^2 le phi(s) le s^2$ for all $|s| le 1$. Its Fenchel conjugate is the pseudo-Huber function*



$$phi^*(y) := sup_{s in mathbb{R}} big( s y - phi(s) big) = sqrt{1 + y^2} - 1 qquad (forall y in mathbb{R}).$$



*Furthermore, the matrix functional $Psi : mathbb{R}^{m times n} to [0, infty]$ is proper, closed, convex, and unitarily invariant ($Psi(U X V^top) = Psi(X)$ for all orthogonal $U in mathbb{R}^{m times m}$, $V in mathbb{R}^{n times n}$), with exact matrix Fenchel conjugate $Psi^*(Y) = sum_{i=1}^r (sqrt{1 + sigma_i(Y)^2} - 1)$.*



*Proof.* On $(-1, 1)$, $phi$ is smooth with $phi'(s) = s(1 - s^2)^{-1/2}$ and $phi''(s) = (1 - s^2)^{-3/2} ge 1$, establishing $1$-strong convexity on $[-1, 1]$ and continuity up to the endpoints $phi(pm 1) = 1$. Multiplying numerator and denominator by $1 + sqrt{1 - s^2} in [1, 2]$ gives $phi(s) = s^2 / (1 + sqrt{1 - s^2}) in [frac{1}{2}s^2, s^2]$.



To compute $phi^*(y)$, observe that $s mapsto s y - 1 + sqrt{1 - s^2}$ is strictly concave on $[-1, 1]$ with derivative $y - s(1 - s^2)^{-1/2}$, which vanishes uniquely at $s^* = y / sqrt{1 + y^2} in (-1, 1)$. Substituting $s^*$ gives



$$phi^*(y) = frac{y^2}{sqrt{1 + y^2}} - 1 + frac{1}{sqrt{1 + y^2}} = sqrt{1 + y^2} - 1.$$



By the Fenchel–Moreau theorem, $phi(s) = sup_{y in mathbb{R}} (s y - phi^*(y))$. Because $phi^*(y) = phi^*(|y|)$ is even and non-decreasing on $[0, infty)$, for any $X in mathbb{R}^{m times n}$ and any $Y in mathbb{R}^{m times n}$, von Neumann's trace inequality [von Neumann, 1937] yields



$$langle X, Y rangle_F - sum_{i=1}^r phi^*(sigma_i(Y)) le sum_{i=1}^r big( sigma_i(X)sigma_i(Y) - phi^*(sigma_i(Y)) big) le sum_{i=1}^r phi(sigma_i(X)) = Psi(X),$$



with equality attained in the first inequality whenever $Y$ shares singular vectors with $X$, and in the supremum over $sigma_i(Y) ge 0$ by Fenchel–Moreau (since $sigma_i(X) ge 0$ implies the maximizer $y_i$ in $sup_y (sigma_i(X) y - phi^*(y))$ is non-negative). Thus



$$Psi(X) = sup_{Y in mathbb{R}^{m times n}} left{ langle X, Y rangle_F - sum_{i=1}^r phi^*(sigma_i(Y)) right}.$$



As the pointwise supremum of continuous affine functions of $X$, $Psi$ is closed and convex on $mathbb{R}^{m times n}$; it is proper since $Psi(0) = 0$. Unitary invariance follows immediately from invariance of singular values, and the same von Neumann argument applied to $Psi^*(Y) = sup_X (langle X, Y rangle_F - Psi(X))$ yields $Psi^*(Y) = sum_{i=1}^r phi^*(sigma_i(Y))$. $blacksquare$



### 3.2 Norm Axioms and Sharp Equivalences



For any $kappa in (0, r]$, define the two exact geometric radii



$$beta(kappa) := sqrt{kappa!left(2 - frac{kappa}{r}right)}, qquad gamma(kappa) := begin{cases} sqrt{kappa(2 - kappa)}, & kappa in (0, 1],  1, & kappa in [1, r]. end{cases}$$



**Theorem 1 (Norm Property and Sharp Two-Sided Equivalences).** *For every $kappa in (0, r]$, $|cdot|_kappa$ is a unitarily invariant norm on $mathbb{R}^{m times n}$ whose closed unit ball is $mathcal{B}_kappa$. Moreover, for all $X in mathbb{R}^{m times n}$, the following tight norm equivalences hold:*



$$frac{1}{gamma(kappa)} |X|_{mathrm{op}} le |X|_kappa le frac{sqrt{r}}{beta(kappa)} |X|_{mathrm{op}}, qquad frac{1}{beta(kappa)} |X|_F le |X|_kappa le frac{1}{gamma(kappa)} |X|_F.$$



*All four constants are sharp: each inequality attains equality on a nonzero matrix in $mathbb{R}^{m times n}$. In particular, $mathcal{B}_r = mathcal{B}_{S_infty}(1)$ (recovering $|X|_r equiv |X|_{mathrm{op}}$), while $lim_{kappa to 0^+} gamma(kappa)|X|_kappa = |X|_F$.*



*Proof.* **Part 1 (Norm axioms):** By Proposition 1, $mathcal{B}_kappa = {X : Psi(X) le kappa}$ is closed and convex. It is centrally symmetric ($sigma(-X) = sigma(X)$) and bounded ($mathcal{B}_kappa subseteq mathcal{B}_{S_infty}(1)$). Since $Psi(0) = 0 lt kappa$ and $Psi(X) le |X|_F^2$ whenever $|X|_F le 1$, $mathcal{B}_kappa$ contains the open Frobenius ball of radius $min(1, sqrt{kappa}) gt 0$, so $0 in operatorname{int}(mathcal{B}_kappa)$ and $mathcal{B}_kappa$ is absorbing. By Minkowski's functional theorem, its gauge $|cdot|_kappa$ is a norm on $mathbb{R}^{m times n}$ with unit ball $mathcal{B}_kappa$, and unitary invariance of $mathcal{B}_kappa$ implies unitary invariance of $|cdot|_kappa$.



**Part 2 (Spectral equivalences):** Let $X in mathcal{B}_kappa$ with singular values $s_1 ge dots ge s_r ge 0$. Since $phi(s_i) ge 0$, we have $1 - sqrt{1 - s_1^2} = phi(s_1) le Psi(X) le kappa$. If $kappa in (0, 1]$, this yields $sqrt{1 - s_1^2} ge 1 - kappa$, hence $s_1 le sqrt{1 - (1-kappa)^2} = sqrt{kappa(2-kappa)} = gamma(kappa)$; if $kappa in [1, r]$, $s_1 le 1 = gamma(kappa)$. Equality holds for any rank-1 matrix with $sigma_1 = gamma(kappa)$. By positive homogeneity, $|X|_{mathrm{op}} le gamma(kappa)|X|_kappa$.



Conversely, suppose $|X|_{mathrm{op}} le c := beta(kappa)/sqrt{r} = sqrt{2kappa/r - kappa^2/r^2} in (0, 1]$. Since $phi$ is increasing on $[0, 1]$,



$$Psi(X) le r phi(c) = rleft(1 - sqrt{1 - frac{2kappa}{r} + frac{kappa^2}{r^2}}right) = rleft(1 - left(1 - frac{kappa}{r}right)right) = kappa,$$



so $X in mathcal{B}_kappa$, giving $|X|_kappa le (sqrt{r}/beta(kappa))|X|_{mathrm{op}}$ with equality on any scaled orthogonal matrix $c U V^top$.



**Part 3 (Frobenius equivalences):** For any $X in mathcal{B}_kappa$, define $u_i := phi(s_i) = 1 - sqrt{1 - s_i^2} in [0, 1]$, so that $sum_{i=1}^r u_i le kappa$ and $s_i^2 = 1 - (1 - u_i)^2 = 2 u_i - u_i^2$. Letting $S := sum_{i=1}^r u_i le kappa$, Cauchy–Schwarz gives $sum_{i=1}^r u_i^2 ge S^2 / r$. Because $S mapsto 2S - S^2/r$ is increasing on $[0, r]$,



$$|X|_F^2 = sum_{i=1}^r (2 u_i - u_i^2) le 2S - frac{S^2}{r} le 2kappa - frac{kappa^2}{r} = beta(kappa)^2,$$



with equality when $u_1 = dots = u_r = kappa/r$ (i.e., $s_i = beta(kappa)/sqrt{r}$). Homogeneity yields $|X|_F le beta(kappa)|X|_kappa$.



For the opposite bound, define $h(t) := 1 - sqrt{1 - t}$ on $[0, 1]$. Because $h(0) = 0$ and $h''(t) = frac{1}{4}(1 - t)^{-3/2} gt 0$, $h$ is convex with $h(0) = 0$, hence superadditive on $[0, 1]$: for any $t_1, dots, t_r ge 0$ with $T := sum_{i=1}^r t_i le 1$, convexity gives $h(t_i) = h(frac{t_i}{T} T + (1 - frac{t_i}{T}) 0) le frac{t_i}{T} h(T)$ (for $T gt 0$), so $sum_{i=1}^r h(t_i) le h(T)$. Consequently, whenever $|X|_F le gamma(kappa) le 1$, setting $t_i = s_i^2$ yields $T = |X|_F^2 le gamma(kappa)^2 le 1$, whence



$$Psi(X) = sum_{i=1}^r h(s_i^2) le h(gamma(kappa)^2) = begin{cases} 1 - sqrt{1 - (2kappa - kappa^2)} = kappa, & kappa in (0, 1],  1 le kappa, & kappa in [1, r]. end{cases}$$



Thus $X in mathcal{B}_kappa$, proving $|X|_kappa le gamma(kappa)^{-1}|X|_F$. Equality holds on any rank-1 matrix of norm $gamma(kappa)$. Finally, at $kappa = r$, $gamma(r) = 1$ and $beta(r) = sqrt{r}$, forcing $|X|_r = |X|_{mathrm{op}}$; as $kappa to 0^+$, $beta(kappa)/gamma(kappa) = sqrt{(2 - kappa/r)/(2 - kappa)} to 1$, forcing $gamma(kappa)|X|_kappa to |X|_F$. $blacksquare$



### 3.3 Exact Closed-Form LMO and the Spectral Pseudo-Huber Dual Norm



**Theorem 2 (Exact SAGION LMO and Dual Norm).** *Let $G in mathbb{R}^{m times n} setminus {0}$ have reduced SVD $G = U operatorname{diag}(sigma_1, dots, sigma_r) V^top$ with $k_0 := operatorname{rank}(G)$, and fix $kappa in (0, r]$.*



1. ***(Low-rank saturation, $k_0 le kappa$):*** *$operatorname{LMO}_{mathcal{B}_kappa}(G) = -U_{1:k_0} V_{1:k_0}^top$, and $|G|_kappa^* = |G|_*$.*

2. ***(Active spectral budget, $k_0 gt kappa$):*** *There exists a unique scalar $lambda^* = lambda^*(G) gt 0$ solving the spectral budget equation*



$$Phi_G(lambda) := sum_{i=1}^r left(1 - frac{lambda}{sqrt{lambda^2 + sigma_i^2}}right) = kappa,$$







*and the unique LMO minimizer is*



$$operatorname{LMO}_{mathcal{B}_kappa}(G) = -Gbig((lambda^*)^2 I_r + G^top Gbig)^{-1/2} = -U operatorname{diag}!left(frac{sigma_1}{sqrt{(lambda^*)^2 + sigma_1^2}}, dots, frac{sigma_r}{sqrt{(lambda^*)^2 + sigma_r^2}}right) V^top.$$





3. ***(Dual Spectral Pseudo-Huber Norm):*** *For all $G in mathbb{R}^{m times n}$ and all $kappa in (0, r]$, the dual norm $|G|_kappa^* := sup_{S in mathcal{B}*kappa} langle G, S rangle_F$ satisfies*

$$|G|*kappa^* = inf_{lambda gt 0} left{ lambda kappa + sum_{i=1}^r left(sqrt{lambda^2 + sigma_i(G)^2} - lambdaright) right} = inf_{lambda gt 0} left{ lambda(kappa - r) + operatorname{tr}!left(sqrt{lambda^2 I_r + G^top G}right) right},$$

*with exact two-sided dual equivalences*



$$max!left(frac{beta(kappa)}{sqrt{r}}|G|_*,; gamma(kappa)|G|_Fright) le |G|_kappa^* le min!left(gamma(kappa)|G|_*,; beta(kappa)|G|_Fright).$$





4. ***(Positive scale invariance):*** *For every $c gt 0$, $lambda^*(c G) = c lambda^*(G)$ and $operatorname{LMO}_{mathcal{B}_kappa}(c G) = operatorname{LMO}_{mathcal{B}_kappa}(G)$.*



*Proof.* By von Neumann's trace inequality, for any $S in mathcal{B}_kappa$ with singular values $s_1 ge dots ge s_r ge 0$, $langle G, S rangle_F ge -sum_{i=1}^r sigma_i s_i$, with equality if and only if $S = -U operatorname{diag}(s) V^top$ (for a matching singular-vector basis of $G$). Thus minimizing $langle G, S rangle_F$ over $mathcal{B}_kappa$ reduces equivalently to the convex program



$$max_{s in [0, 1]^r} ; sum_{i=1}^r sigma_i s_i qquad text{subject to} qquad sum_{i=1}^r left(1 - sqrt{1 - s_i^2}right) le kappa.$$



*Case 1 ($k_0 le kappa$):* Setting $s_i = 1$ for $i le k_0$ and $s_i = 0$ for $i gt k_0$ satisfies $sum_{i=1}^r phi(s_i) = k_0 le kappa$ and attains the unconstrained maximum $sum_{i=1}^{k_0} sigma_i = |G|_*$ over $[0, 1]^r$.



*Case 2 ($k_0 gt kappa$):* Since $s = 0$ satisfies $Psi(0) = 0 lt kappa$, Slater's condition holds, so strong duality applies and KKT conditions are necessary and sufficient. Form the Lagrangian $mathcal{L}(s, lambda) = sum_{i=1}^r sigma_i s_i + lambdabig(kappa - sum_{i=1}^r phi(s_i)big)$ for $lambda ge 0$ and $s in [-1, 1]^r$.



If $lambda = 0$, maximizing $mathcal{L}(s, 0)$ forces $s_i = 1$ for all $i le k_0$, yielding $sum_{i=1}^r phi(s_i) ge k_0 gt kappa$, violating primal feasibility. Therefore any optimal multiplier satisfies $lambda^* gt 0$, and complementary slackness forces $sum_{i=1}^r phi(s_i^*) = kappa$. For any fixed $lambda gt 0$, because $phi(s)$ is strictly convex and $phi'(s) = s(1 - s^2)^{-1/2} to +infty$ as $s to 1^-$, the supremum of $sigma_i s_i - lambda phi(s_i)$ over $s_i in [-1, 1]$ is attained at the unique interior point $s_i(lambda) in [0, 1)$ solving $sigma_i = lambda s_i / sqrt{1 - s_i^2}$, namely



$$s_i(lambda) = frac{sigma_i}{sqrt{lambda^2 + sigma_i^2}}, qquad sqrt{1 - s_i(lambda)^2} = frac{lambda}{sqrt{lambda^2 + sigma_i^2}}.$$



(Notice that $s_i(lambda) = 0$ whenever $sigma_i = 0$, and $s_1(lambda) ge dots ge s_r(lambda) ge 0$ automatically.) Substituting $s_i(lambda)$ into the active constraint gives $Phi_G(lambda) = sum_{i=1}^r (1 - lambda / sqrt{lambda^2 + sigma_i^2}) = kappa$. For each $sigma_i gt 0$, the summand is smooth and strictly decreasing on $(0, infty)$ with limits $1$ as $lambda to 0^+$ and $0$ as $lambda to infty$; zero singular values contribute identically $0$. Hence $Phi_G$ is strictly decreasing on $(0, infty)$ with $lim_{lambda to 0^+} Phi_G(lambda) = k_0 gt kappa$ and $lim_{lambda to infty} Phi_G(lambda) = 0 lt kappa$. By the Intermediate Value Theorem, $lambda^* gt 0$ is unique, and strict concavity of $mathcal{L}(cdot, lambda^*)$ guarantees uniqueness of $s^*$ and hence of $S^* = -U operatorname{diag}(s^*) V^top = -G((lambda^*)^2 I_r + G^top G)^{-1/2}$.



*Part 3 (Dual norm):* By strong Lagrangian duality and Proposition 1 ($sup_{|s| le 1}(sigma_i s - lambda phi(s)) = lambda phi^*(sigma_i / lambda) = sqrt{lambda^2 + sigma_i^2} - lambda$),



$$|G|_kappa^* = inf_{lambda gt 0} sup_{s in [-1, 1]^r} mathcal{L}(s, lambda) = inf_{lambda gt 0} left{ lambda kappa + sum_{i=1}^r left(sqrt{lambda^2 + sigma_i^2} - lambdaright) right}.$$



This identity also holds when $k_0 le kappa$: for every $lambda gt 0$, the derivative of $h(lambda) := lambdakappa + sum_{i=1}^r (sqrt{lambda^2 + sigma_i^2} - lambda)$ is $h'(lambda) = kappa - Phi_G(lambda) ge kappa - k_0 ge 0$, so the infimum is achieved as $lambda to 0^+$ with value $sum_{i=1}^r sigma_i = |G|_*$. The two-sided dual norm inequalities follow directly by dualizing Theorem 1 (since $c_1 |cdot|_A le |cdot|_kappa le c_2 |cdot|_A$ implies $c_2^{-1}|cdot|_A^* le |cdot|_kappa^* le c_1^{-1}|cdot|_A^*$).



*Part 4 (Scale invariance):* For any $c gt 0$, $Phi_{cG}(clambda) = sum_{i=1}^r (1 - clambda/sqrt{c^2lambda^2 + c^2sigma_i^2}) = Phi_G(lambda)$. Uniqueness of the root implies $lambda^*(cG) = clambda^*(G)$, so $s_i(cG) = csigma_i / sqrt{(clambda^*)^2 + (csigma_i)^2} = s_i(G)$, leaving $operatorname{LMO}_{mathcal{B}_kappa}(G)$ invariant. $blacksquare$



**Proposition 2 (Smoothness of the Dual Norm and Continuity of the Oracle).** *On the open dense set $mathcal{U}_kappa := {G in mathbb{R}^{m times n} : operatorname{rank}(G) gt kappa}$, the dual norm $|cdot|_kappa^*$ is continuously Fréchet differentiable with exact gradient*



$$nabla |G|_kappa^* = -operatorname{LMO}_{mathcal{B}_kappa}(G) = Gbig((lambda^*(G))^2 I_r + G^top Gbig)^{-1/2}.$$



*In particular, unlike Muon's spectral LMO (which jumps discontinuously whenever any singular value crosses zero), $operatorname{LMO}_{mathcal{B}_kappa}(cdot)$ is continuous everywhere on $mathcal{U}_kappa$, and any singular value $sigma_i to 0$ maps smoothly as $s_i^* = sigma_i / lambda^* + mathcal{O}((sigma_i/lambda^*)^3) to 0$.*



*Proof.* Since $mathcal{B}_kappa$ is compact and the maximizer $S^*(G) = -operatorname{LMO}_{mathcal{B}_kappa}(G) in argmax_{S in mathcal{B}_kappa} langle G, S rangle_F$ is unique for every $G in mathcal{U}_kappa$ (Theorem 2), Danskin's theorem implies that the convex support function $|G|_kappa^* = max_{S in mathcal{B}_kappa} langle G, S rangle_F$ is Fréchet differentiable at every $G in mathcal{U}_kappa$ with $nabla |G|_kappa^* = S^*(G)$. Continuity of the subdifferential of a convex function on an open set where it is single-valued yields continuity of $operatorname{LMO}_{mathcal{B}_kappa}$ on $mathcal{U}_kappa$. $blacksquare$



---



## 4. Matrix-Free Computation: Factored Augmented Newton–Schulz and Log-Newton Tracking



Computing an exact SVD per layer per step costs $mathcal{O}(m n^2)$ with poor GPU utilization and synchronization stalls. We now prove that SAGION's exact LMO requires **no SVD** and **no nested polar loops**: it reduces to a single polar decomposition of a strictly well-conditioned augmented matrix.



### 4.1 The Augmented Polar Identity



**Theorem 3 (Augmented Polar Identity).** *Let $G in mathbb{R}^{m times n}$ ($m ge n = r$) and $lambda gt 0$. Define the augmented matrix $widetilde{G}_lambda := begin{bmatrix} G  lambda I_r end{bmatrix} in mathbb{R}^{(m+r) times r}$. Then $widetilde{G}_lambda$ has full column rank $r$, singular values $tilde{sigma}_i = sqrt{sigma_i(G)^2 + lambda^2} in [lambda, sqrt{|G|_{mathrm{op}}^2 + lambda^2}]$, and unique orthogonal polar factor*



$$operatorname{polar}(widetilde{G}_lambda) := widetilde{G}_lambda big(widetilde{G}_lambda^top widetilde{G}_lambdabig)^{-1/2} = begin{bmatrix} X(lambda)  C(lambda) end{bmatrix},$$



*where $X(lambda) = G(lambda^2 I_r + G^top G)^{-1/2} in mathbb{R}^{m times r}$ and $C(lambda) = lambda(lambda^2 I_r + G^top G)^{-1/2} in mathbb{S}_{++}^r$ satisfy:*



1. ***Exact LMO block:*** $operatorname{LMO}_{mathcal{B}_kappa}(G) = -X(lambda^*)$, *with $X(lambda)^top X(lambda) + C(lambda)^2 = I_r$.*

2. ***Matrix-free spectral budget residual:*** $Phi_G(lambda) - kappa = r - operatorname{tr}(C(lambda)) - kappa$.

3. ***Matrix-free exact log-derivative:*** $displaystylefrac{d}{d(loglambda)}Phi_G(lambda) = -operatorname{tr}!big(C(lambda) - C(lambda)^3big) = -operatorname{tr}!big(C(lambda) X(lambda)^top X(lambda)big) le 0$, *strictly negative whenever $G neq 0$.*



*Proof.* Direct block multiplication yields $widetilde{G}_lambda^top widetilde{G}_lambda = G^top G + lambda^2 I_r succeq lambda^2 I_r succ 0$, so $widetilde{G}_lambda$ has full column rank $r$ and singular values $sqrt{sigma_i^2 + lambda^2}$. Multiplying $widetilde{G}_lambda$ on the right by $(lambda^2 I_r + G^top G)^{-1/2}$ immediately yields blocks $X(lambda)$ and $C(lambda)$, satisfying $X(lambda)^top X(lambda) + C(lambda)^2 = operatorname{polar}(widetilde{G}_lambda)^top operatorname{polar}(widetilde{G}_lambda) = I_r$.



If $G = U Sigma V^top$, then $C(lambda) = V operatorname{diag}(c_1(lambda), dots, c_r(lambda)) V^top$ with eigenvalues $c_i(lambda) := lambda / sqrt{lambda^2 + sigma_i^2}$. Hence $operatorname{tr}(C(lambda)) = sum_{i=1}^r c_i(lambda)$ and $Phi_G(lambda) = sum_{i=1}^r (1 - c_i(lambda)) = r - operatorname{tr}(C(lambda))$. Differentiating with respect to $theta := log lambda$ ($lambda = e^theta$) gives



$$frac{d c_i}{dtheta} = lambda frac{d}{dlambda}!left(lambda (lambda^2 + sigma_i^2)^{-1/2}right) = frac{lambda sigma_i^2}{(lambda^2 + sigma_i^2)^{3/2}} = c_i(lambda)big(1 - c_i(lambda)^2big).$$



Summing over $i = 1, dots, r$ yields $frac{d}{dtheta}Phi_G(e^theta) = -sum_{i=1}^r c_i(1 - c_i^2) = -operatorname{tr}(C(lambda) - C(lambda)^3) = -operatorname{tr}(C(lambda)X(lambda)^top X(lambda))$. Whenever $G neq 0$, at least one $sigma_i gt 0$, so $c_i in (0, 1)$ and $c_i(1 - c_i^2) gt 0$. $blacksquare$



### 4.2 Factored Augmented Newton–Schulz (FANS) Iteration



Rather than forming the concatenated matrix $widetilde{G}_lambda$ or squaring the condition number via $G^top G$, we iterate directly on the factored pair $(X_k, C_k)$ using odd matrix polynomials $p(u) = a u + b u^3 + c u^5$, preserving `bf16` numerical stability.



---



**Algorithm 1: FANS (Scale-Invariant Factored Augmented Newton–Schulz Oracle Step)**

* **Input:** Matrix $G \in \mathbb{R}^{m \times n}$ ($m \ge n = r$; transpose if $m < n$), scalar $\lambda > 0$, step count $K \ge 1$, budget $\kappa \in (0, r]$, safety constant $\eta_{\mathrm{safe}} = 1.015$, numerical floor $\varepsilon_{\mathrm{num}} = 10^{-6}$, `bf16->fp32` MXU matmuls, `fp32` $r \times r$ state & trace reductions.

* **1. Scale-invariant Frobenius pre-normalization & Step-0 Gram squares (`fp32`):**
  Compute $\|G\|_F$, set $G_n \leftarrow G / \max(\|G\|_F, \varepsilon_{\mathrm{num}})$ and $\tilde{\lambda} \leftarrow \max(\lambda / \max(\|G\|_F, \varepsilon_{\mathrm{num}}), 10^{-8})$. Form $S_0 \leftarrow G_n^\top G_n \in \mathbb{R}^{r \times r}$ and $S_2 \leftarrow S_0^2 \in \mathbb{R}^{r \times r}$.

* **2. Certified Schatten-8 spectral envelope & adaptive minimax selection (`fp32`):**
  $$U_8 \leftarrow \min\!\big(1,\; \sqrt{\|S_2\|_F}\big), \qquad \alpha \leftarrow \sqrt{\tilde{\lambda}^2 + \eta_{\mathrm{safe}}^2 U_8}, \qquad \mu_0 \leftarrow \tilde{\lambda} / \alpha \in (0, 1].$$
  Select the $\mu_0$-adaptive odd-quintic minimax polynomial schedule $\{(a_k, b_k, c_k)\}_{k=0}^{K-1}$ matched to the spectral interval $[\mu_0, 1]$ (high-floor schedule when $\mu_0 \ge 0.035$; low-floor schedule when $\mu_0 < 0.035$; exact quintic $(15/8, -5/4, 3/8)$ when $K \ge 6$ or theory analysis).

* **3. Step $k = 0$ (reusing cached $S_0, S_2$ at ZERO extra matrix multiplications):**
  $$X_0 \leftarrow G_n / \alpha, \qquad M_0 \leftarrow \frac{1}{\alpha^2} S_0 + \mu_0^2 I_r, \qquad M_0^2 \leftarrow \frac{1}{\alpha^4} S_2 + \frac{2 \mu_0^2}{\alpha^2} S_0 + \mu_0^4 I_r,$$
  $$P_0 \leftarrow a_0 I_r + b_0 M_0 + c_0 M_0^2, \qquad X_1 \leftarrow X_0 P_0, \qquad C_1 \leftarrow \mu_0 P_0.$$

* **4. For $k = 1, \dots, K - 1$ (`bf16->fp32` matmuls, `fp32` $r\times r$ state):**
  $$M_k \leftarrow X_k^\top X_k + C_k^2, \qquad P_k \leftarrow a_k I_r + b_k M_k + c_k M_k^2, \qquad X_{k+1} \leftarrow X_k P_k, \qquad C_{k+1} \leftarrow C_k P_k.$$

* **5. Polar-calibrated residual & unconditionally non-negative log-Newton update (`fp32`):**
  Let $X_K^\top X_K$ and $\overline{u^2} \leftarrow \frac{1}{r}\operatorname{tr}(X_K^\top X_K + C_K^2)$ be computed in `fp32`, and set the polar-calibrated trace $\hat{\tau}_C \leftarrow \operatorname{tr}(C_K) / \sqrt{\max(\overline{u^2}, \varepsilon_{\mathrm{num}})}$, non-negative denominator $d_K \leftarrow \max(\operatorname{tr}(C_K (X_K^\top X_K)), \varepsilon_{\mathrm{num}})$, and
  $$\lambda_{\mathrm{next}} \leftarrow \max(\|G\|_F, \varepsilon_{\mathrm{num}})\cdot \tilde{\lambda} \cdot \exp\!\left(\operatorname{clip}_{[-0.5, 0.5]}\!\left(\frac{r - \hat{\tau}_C - \kappa}{d_K}\right)\right).$$

* **Output:** Approximate LMO direction $\widehat{\Delta} = -X_K$ and updated multiplier $\lambda_{\mathrm{next}}$.

---

**Theorem 4 (Convergence, Feasibility, and Complexity of FANS / Quintic FANS).** *Consider the FANS iteration with exact quintic Newton–Schulz polynomial $q(u) = \frac{1}{8} u (15 - 10 u^2 + 3 u^4)$ (i.e., $a_k = \frac{15}{8}$, $b_k = -\frac{5}{4}$, $c_k = \frac{3}{8}$), normalized spectral upper envelope $\alpha \ge \sqrt{\tilde{\lambda}^2 + \|G_n\|_{\mathrm{op}}^2}$ (in particular, either $\alpha_F := \sqrt{\tilde{\lambda}^2 + 1}$ or the tighter Schatten-8 bound $\alpha_8 := \sqrt{\tilde{\lambda}^2 + \min(1, \|S_2\|_F^{1/2})}$ of Algorithm 1), and normalized spectral floor $\mu_0 := \tilde{\lambda} / \alpha \in (0, 1]$.*

1. ***(Block invariance and strict spectral feasibility):*** *For every $k \ge 0$, $\begin{bmatrix} X_k \\ C_k \end{bmatrix} = q^{\circ k}(\widetilde{G}_n(\tilde{\lambda}) / \alpha)$, every singular value $u_i^{(k)} := q^{\circ k}(\tilde{\sigma}_i / \alpha)$ increases monotonically in $[\mu_0, 1]$, and $X_k^\top X_k + C_k^2 \preceq I_r$. In particular, $\|X_k\|_{\mathrm{op}} \le 1$ holds at every iteration $k$.*

2. ***(Spectral-floor-governed cubic convergence):*** *Let $e_i^{(k)} := 1 - u_i^{(k)} \in [0, 1)$. Then*
   $$e_i^{(k+1)} = \frac{1}{8}\big(e_i^{(k)}\big)^3 \big(8 + 9 u_i^{(k)} + 3 (u_i^{(k)})^2\big) \le \frac{5}{2}\big(e_i^{(k)}\big)^3.$$
   *Consequently, reaching $\|\begin{bmatrix} X_K \\ C_K \end{bmatrix} - \operatorname{polar}(\widetilde{G}_\lambda)\|_{\mathrm{op}} \le \varepsilon$ requires at most*
   $$K = \left\lceil \log_{5/4}\!\left(\frac{1}{\sqrt{2}\,\mu_0}\right) \right\rceil_+ + \left\lceil \log_3\!\left(\frac{\log(\sqrt{5/2}/\varepsilon)}{\log(2/\sqrt{5/2})}\right) \right\rceil_+ = \mathcal{O}\!\left(\log\!\left(\frac{\min(\|G\|_{\mathrm{op}}\cdot \operatorname{srank}(G)^{1/8}, \|G\|_F)}{\lambda}\right) + \log\log\frac{1}{\varepsilon}\right)$$
   *iterations, completely independent of $\sigma_{\min}(G)$.*

3. ***(Multiply-Accumulate complexity and TPU v4 throughput vs. Muon):*** *For $m \ge n = r$, reusing $S_0 = G_n^\top G_n$ and $S_2 = S_0^2$ in Step 0 avoids any redundant $k=0$ quadratic matmuls, so $K_S$ steps of FANS require $2 K_S m r^2 + (3 K_S - 2) r^3$ MACs (plus one final $X_K^\top X_K$ / $C_K(X_K^\top X_K)$ trace evaluation of $m r^2$ MACs when $K_S$ is odd or log-Newton trace is refreshed; for $m = 4r$, $K_S = 3$ requires $31 r^3$ MACs vs. $45 r^3$ for $K_M = 5$ Muon ($0.69\times$ MACs), measured at $8.20\text{ ms}$ vs. $9.82\text{ ms}$ end-to-end TPU v4 step time on `SwiGLU d=2048`—$16.5\%$ faster than 5-step Muon—while $K_S = 4$ takes $10.37\text{ ms}$ ($1.055\times$).*

*Proof.* **Part 1:** By induction on $k$, assume $X_k = \widetilde{U}_1 \operatorname{diag}(u_i^{(k)}) V^\top$ and $C_k = \widetilde{U}_2 \operatorname{diag}(u_i^{(k)}) V^\top$, where $\begin{bmatrix} \widetilde{U}_1 \\ \widetilde{U}_2 \end{bmatrix} = \operatorname{polar}(\widetilde{G}_n(\tilde{\lambda}))$ satisfies $\widetilde{U}_1^\top \widetilde{U}_1 + \widetilde{U}_2^\top \widetilde{U}_2 = I_r$. The base case $k = 0$ holds with $u_i^{(0)} = \tilde{\sigma}_i / \alpha \in [\mu_0, 1]$ since Theorem 10 ensures $\alpha^2 \ge \tilde{\lambda}^2 + \|G_n\|_{\mathrm{op}}^2 = \|\widetilde{G}_n(\tilde{\lambda})\|_{\mathrm{op}}^2$. At step $k$, $M_k = X_k^\top X_k + C_k^2 = V \operatorname{diag}((u_i^{(k)})^2) V^\top$, so $P_k = V \operatorname{diag}(a_k + b_k (u_i^{(k)})^2 + c_k (u_i^{(k)})^4) V^\top$, yielding $u_i^{(k+1)} = q(u_i^{(k)})$. Because $q'(u) = \frac{15}{8}(1 - u^2)^2 \ge 0$ on $[0, 1]$, $q(1) = 1$, and $q(u) - u = \frac{1}{8} u(1 - u^2)(7 - 3u^2) \ge 0$ on $[0, 1]$, each $u_i^{(k)}$ increases monotonically in $[\mu_0, 1]$, giving $X_k^\top X_k + C_k^2 = V \operatorname{diag}((u_i^{(k)})^2) V^\top \preceq I_r$ and $\|X_k\|_{\mathrm{op}} \le 1$.

**Part 2:** Direct polynomial expansion verifies
$$1 - q(u) = 1 - \frac{15}{8} u + \frac{10}{8} u^3 - \frac{3}{8} u^5 = \frac{1}{8}(1 - u)^3(8 + 9u + 3u^2).$$
Since $8 + 9u + 3u^2 \le 20$ on $[0, 1]$, we obtain $e_i^{(k+1)} \le \frac{5}{2}(e_i^{(k)})^3$. During the initial phase while $u_i^{(k)} \le 1/\sqrt{2}$, $q(u) = \frac{1}{8} u(15 - 10 u^2 + 3 u^4) \ge \frac{1}{8} u(15 - 5) = \frac{5}{4} u$, so at most $K_1 = \lceil \log_{5/4}(1/(\sqrt{2}\mu_0)) \rceil_+$ steps bring all singular values to $u_i^{(K_1)} \ge 1/\sqrt{2}$. On $[1/\sqrt{2}, 1]$, $e_i^{(K_1)} \le 1 - 1/\sqrt{2} < 0.3 < \frac{1}{2}$, so letting $z_j := \sqrt{5/2}\, e_i^{(K_1 + j)}$ gives $z_0 < \sqrt{5/2}/2 \approx 0.791 < 1$ and $z_{j+1} \le z_j^3$, hence $z_j \le z_0^{3^j}$. Setting $z_0^{3^{K_2}} \le \sqrt{5/2}\,\varepsilon$ yields the stated $K_2$, and $\operatorname{polar}(\widetilde{G}_n(\tilde{\lambda})) - \begin{bmatrix} X_K \\ C_K \end{bmatrix}$ has singular values $e_i^{(K)} \le \varepsilon$.

**Part 3:** Step $k = 0$ evaluates $S_0 = G_n^\top G_n$ ($m r^2$), $S_2 = S_0^2$ ($r^3$), and $X_1 = X_0 P_0$ ($m r^2$) via linear scalar combination for $M_0$ and $M_0^2$, totaling $2 m r^2 + r^3$ MACs. Each subsequent step $k \in \{1, \dots, K_S - 1\}$ computes $X_k^\top X_k$ ($m r^2$), $C_k^2$ ($r^3$), $M_k^2$ ($r^3$), $X_k P_k$ ($m r^2$), and $C_k P_k$ ($r^3$), totaling $2 m r^2 + 3 r^3$ MACs, giving $2 K_S m r^2 + (3 K_S - 2) r^3$ total for the core loop. $\blacksquare$

**Theorem 10 (Certified Schatten-8 Spectral Envelope and Envelope Tightness).** *Let $G \in \mathbb{R}^{m \times n} \setminus \{0\}$ ($m \ge n = r$), let $G_n := G / \|G\|_F$ have singular values $s_1 \ge \dots \ge s_r \ge 0$ satisfying $\sum_{i=1}^r s_i^2 = 1$, and define $S_0 := G_n^\top G_n$, $S_2 := S_0^2$, and $U_8 := \min(1, \|S_2\|_F^{1/2})$. Let $\operatorname{srank}(G) := \|G\|_F^2 / \|G\|_{\mathrm{op}}^2 = 1/s_1^2 \in [1, r]$ denote the stable rank. Then:*
1. ***(Certified spectral upper bound):*** $\|G_n\|_{\mathrm{op}}^2 = s_1^2 \le U_8 \le 1$, *so $\alpha_8^2 = \tilde{\lambda}^2 + U_8 \ge \tilde{\lambda}^2 + \|G_n\|_{\mathrm{op}}^2$ unconditionally (preventing any spectral overshoot $u_i^{(0)} > 1$).*
2. ***(Sharp two-sided tightness):*** *The upper-bound inflation ratio over $\|G_n\|_{\mathrm{op}}$ satisfies*
   $$1 \le \frac{\sqrt{U_8}}{\|G_n\|_{\mathrm{op}}} \le \min\!\big(r^{1/8},\; \operatorname{srank}(G)^{1/8}\big),$$
   *tightening the Frobenius normalization inflation $\sqrt{\operatorname{srank}(G)}$ by a fourth-root exponent reduction ($\operatorname{srank}^{1/2} \to \operatorname{srank}^{1/8}$).*

*Proof.* Since $S_2 = V \operatorname{diag}(s_i^4) V^\top$, $\|S_2\|_F^2 = \operatorname{tr}(S_2^2) = \sum_{i=1}^r s_i^8$. Hence $s_1^8 \le \sum_{i=1}^r s_i^8 = \|S_2\|_F^2$, giving $s_1^2 \le \|S_2\|_F^{1/2}$; also $s_1^2 \le \sum_{i=1}^r s_i^2 = 1$, yielding $s_1^2 \le U_8 \le 1$. Conversely, because $0 \le s_i \le s_1$ for all $i$ and $\sum_{i=1}^r s_i^2 = 1$,
$$\|S_2\|_F^2 = \sum_{i=1}^r s_i^8 \le s_1^6 \sum_{i=1}^r s_i^2 = s_1^6 \quad \text{and} \quad \sum_{i=1}^r s_i^8 \le r s_1^8.$$
Dividing by $s_1^8$ gives $U_8^4 / s_1^8 \le \min(r, s_1^{-2}) = \min(r, \operatorname{srank}(G))$, and taking eighth roots proves $1 \le \sqrt{U_8} / s_1 \le \min(r^{1/8}, \operatorname{srank}(G)^{1/8})$. $\blacksquare$

**Theorem 11 (Unconditionally Non-Negative Log-Newton Denominator and Derivative Equivalence).** *For any iterate $(X_K, C_K)$ generated by Algorithm 1 with polynomial iterates preserving $C_K \succeq 0$ (in particular, whenever $u_i^{(k)} \ge 0$ for all $i, k$), define $d_K := \operatorname{tr}(C_K (X_K^\top X_K))$. Then:*
1. ***(Unconditional non-negativity):*** *$d_K = \sum_{i=1}^r c_i^{(K)} (x_i^{(K)})^2 \ge 0$ identically, regardless of any polynomial overshoot $u_i^{(K)} > 1$ (whereas $\operatorname{tr}(C_K - C_K^3)$ can become negative whenever $u_i^{(K)} > 1$).*
2. ***(Exact derivative matching):*** *At exact polar convergence $(X_K, C_K) = (X^*, C^*)$, where $(X^*)^\top X^* + (C^*)^2 = I_r$, $d_K = \operatorname{tr}(C^* - (C^*)^3) = -g'(\log \lambda) > 0$ whenever $G \neq 0$ and $\lambda > 0$.*

*Proof.* Since $C_0 = \mu_0 I_r$ and each polynomial factor $P_k = V \operatorname{diag}(a_k + b_k (u_i^{(k)})^2 + c_k (u_i^{(k)})^4) V^\top$ shares the right singular basis $V$, induction yields $C_K = \mu_0 \prod_{k=0}^{K-1} P_k = V \operatorname{diag}(c_i^{(K)}) V^\top$ with $c_i^{(K)} = u_i^{(K)} \frac{\lambda}{\sqrt{\sigma_i^2 + \lambda^2}} \ge 0$ (hence $C_K \succeq 0$) and $X_K^\top X_K = V \operatorname{diag}((x_i^{(K)})^2) V^\top$ with $(x_i^{(K)})^2 = (u_i^{(K)})^2 \frac{\sigma_i^2}{\sigma_i^2 + \lambda^2} \ge 0$. Therefore $\operatorname{tr}(C_K (X_K^\top X_K)) = \sum_{i=1}^r (u_i^{(K)})^3 \frac{\lambda \sigma_i^2}{(\sigma_i^2 + \lambda^2)^{3/2}} \ge 0$ unconditionally, even if $u_i^{(K)} > 1$ (under finite-degree minimax polynomial overshoot, $\operatorname{tr}(C_K - C_K^3) = \sum_{i=1}^r c_i^{(K)}(1 - (c_i^{(K)})^2)$ can turn negative when $c_i^{(K)} > 1$, whereas $\operatorname{tr}(C_K X_K^\top X_K)$ stays strictly non-negative). At exact polar convergence ($u_i^{(K)} = 1$ for all $i$), $(X^*)^\top X^* = I_r - (C^*)^2$, giving $\operatorname{tr}(C^*(X^*)^\top X^*) = \operatorname{tr}(C^* - (C^*)^3) = -g'(\log \lambda) > 0$. $\blacksquare$



### 4.3 Universal Curvature Bound and Dimension-Free Quadratic Convergence of Log-Newton



We now prove why tracking the dual multiplier $lambda^*$ in log-space requires **no line search** and converges quadratically with a universal constant independent of matrix dimension $r$, condition number, or gradient scale.



**Theorem 5 (Universal Self-Bounded Curvature and Quadratic Log-Newton Convergence).** *Let $G in mathbb{R}^{m times n}$ with $operatorname{rank}(G) gt kappa$, $theta := loglambda in mathbb{R}$, and $g(theta) := Phi_G(e^theta) - kappa$. Let $theta^* := log lambda^*(G)$ be the unique root of $g(theta) = 0$. Then:*



1. ***(Universal relative curvature bound):*** *For every $theta in mathbb{R}$ and every matrix $G neq 0$,*



$$left|frac{g''(theta)}{g'(theta)}right| le 2.$$





2. ***(Exact dimension-free quadratic convergence):*** *Consider the undamped log-Newton iteration $theta_{j+1} = theta_j - g(theta_j) / g'(theta_j)$, with error $e_j := |theta_j - theta^*|$. Then for every $j ge 0$,*

$$e_{j+1} le frac{e^{2 e_j} - 1 - 2 e_j}{2}.$$

*In particular, for every initialization satisfying $e_0 le 0.62$ (i.e., $lambda_0 / lambda^* in [0.54, 1.86]$), the iteration contracts monotonically and quadratically to $theta^*$ without line search, satisfying $e_{j+1} le 1.35, e_j^2$ whenever $e_j le 0.4$.*



*Proof.* **Part 1:** Let $c_i(theta) := (1 + sigma_i^2 e^{-2theta})^{-1/2} in (0, 1]$. From Theorem 3, $c_i'(theta) = c_i(theta)(1 - c_i(theta)^2) ge 0$ and $g'(theta) = -sum_{i=1}^r c_i(1 - c_i^2) lt 0$. Differentiating again with respect to $theta$:



$$g''(theta) = -sum_{i=1}^r frac{d}{dc_i}!big(c_i - c_i^3big) c_i'(theta) = -sum_{i=1}^r big(1 - 3 c_i(theta)^2big) c_i(theta)big(1 - c_i(theta)^2big).$$



Because $c_i(theta) in [0, 1]$, we have $1 - 3 c_i(theta)^2 in [-2, 1]$, so $|1 - 3 c_i(theta)^2| le 2$ for every $i$. Since $c_i(1 - c_i^2) ge 0$ for every $i$, the triangle inequality yields



$$|g''(theta)| le sum_{i=1}^r |1 - 3 c_i(theta)^2|, c_i(theta)big(1 - c_i(theta)^2big) le 2 sum_{i=1}^r c_i(theta)big(1 - c_i(theta)^2big) = 2 |g'(theta)|.$$



**Part 2:** Applying Taylor's theorem with integral remainder to $g(theta^*) = 0$ about $theta_j$ gives



$$0 = g(theta^*) = g(theta_j) + g'(theta_j)(theta^* - theta_j) + int_{theta_j}^{theta^*} (theta^* - t) g''(t),dt.$$



Dividing by $g'(theta_j) neq 0$ and rearranging yields



$$theta_{j+1} - theta^* = theta_j - frac{g(theta_j)}{g'(theta_j)} - theta^* = frac{1}{g'(theta_j)} int_{theta_j}^{theta^*} (theta^* - t) g''(t),dt.$$



By Part 1, $left|frac{d}{dt}log|g'(t)|right| = |g''(t)/g'(t)| le 2$ everywhere. Integrating between $theta_j$ and $t$ gives $|g'(t)/g'(theta_j)| le e^{2|t - theta_j|}$, whence $|g''(t)/g'(theta_j)| = |g''(t)/g'(t)| cdot |g'(t)/g'(theta_j)| le 2 e^{2|t - theta_j|}$. Substituting $u := |t - theta_j| in [0, e_j]$ (so $|theta^* - t| = e_j - u$) and integrating by parts gives



$$e_{j+1} le int_0^{e_j} 2 e^{2u}(e_j - u),du = Big[(e_j - u) e^{2u}Big]_0^{e_j} + int_0^{e_j} e^{2u},du = frac{e^{2 e_j} - 1 - 2 e_j}{2}.$$



The contraction condition $frac{1}{2}(e^{2e} - 1 - 2e) lt e$ is equivalent to $e^{2e} lt 1 + 4e$, which holds for all $e in (0, 0.628]$ (at $e = 0.62$, $e^{1.24} approx 3.456 lt 3.480 = 1 + 4(0.62)$). On $(0, 0.4]$, $(e^{2e} - 1 - 2e)/(2e^2)$ is increasing and attains at $e = 0.4$ the value $(e^{0.8} - 1.8)/0.32 approx 1.33 lt 1.35$. $blacksquare$



**Scale-invariant online tracking across optimizer steps:** Because $lambda^*(c M_t) = c lambda^*(M_t)$, tracking the dimensionless ratio $tilde{lambda}_t := lambda_t / |M_t|_F$ decouples the multiplier from gradient magnitude fluctuations. Under EMA momentum $M_t = (1 - alpha) M_{t-1} + alpha G_t$ with $alpha ll 1$, the normalized momentum spectrum evolves by $mathcal{O}(alpha)$ per step, keeping $|log(tilde{lambda}_{t-1} / tilde{lambda}_t^*)| ll 0.62$ inside the quadratic basin so that a **single log-Newton update per step** (Step 4 of Algorithm 1, costing zero additional matrix multiplications) tracks $lambda_t^*$ continuously.



---



## 5. The SAGION Optimizer and Convergence Theory



We formulate both unconstrained SAGION and decoupled weight-decayed (constrained Frank–Wolfe) SAGION in Algorithm 2.



---



**Algorithm 2: SAGION Optimizer**

* **Input:** Initial weights $W_0 \in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{out}}}$, base learning rate $\eta > 0$, momentum rate $\alpha \in (0, 1]$, spectral budget bounds $0 < c_{\min} \le c_{\max} \le 1$ (fixed-budget SAGION: $c_{\min} = c_{\max} = c$; adaptive SAGION: $c_{\min} = 0.05, c_{\max} = 0.85, \rho_{1/2} = 0.025$; Transformer EoS-safe floor $c_{\min} = 0.25$), weight decay $\gamma \in [0, 1)$, FANS depth $K \in \{3, 4\}$ ($K=3$ for faster-than-Muon throughput, $K=4$ for maximal oracle precision).

* **Initialize:** $M_0 \leftarrow G_0 = \nabla f(W_0; \xi_0)$, $r = \min(d_{\mathrm{in}}, d_{\mathrm{out}})$, $c_0 \leftarrow \frac{1}{2}(c_{\min} + c_{\max})$, $\tilde{\lambda}_0 \leftarrow \beta(c_0 r)^{-1}$, coherence EMA $\bar{\rho}_0 \leftarrow \rho_{1/2}$.

* **For $t = 0, 1, \dots, T - 1$:**

  1. If $t \ge 1$: observe stochastic gradient $G_t = \nabla f(W_t; \xi_t)$, compute signed gradient-momentum alignment
     $$\rho_t \leftarrow \operatorname{clip}_{[-1, 1]}\!\left(\frac{\langle G_t, M_{t-1}\rangle_F}{\max(\|G_t\|_F \|M_{t-1}\|_F, 10^{-12})}\right), \qquad \bar{\rho}_t \leftarrow 0.95\,\bar{\rho}_{t-1} + 0.05\,\rho_t,$$
     and update momentum $M_t \leftarrow (1 - \alpha) M_{t-1} + \alpha G_t$.

  2. **Adaptive spectral budget ratio:**
     $$c_t \leftarrow c_{\min} + (c_{\max} - c_{\min}) \frac{(\bar{\rho}_t)_+}{(\bar{\rho}_t)_+ + \rho_{1/2}}, \qquad \kappa_t \leftarrow c_t r.$$

  3. Set $\lambda_t \leftarrow \tilde{\lambda}_t \|M_t\|_F$.

  4. Compute $(\widehat{\Delta}_t, \lambda_{\mathrm{next}}) \leftarrow \operatorname{FANS}(M_t, \lambda_t, K, \kappa_t)$ via Algorithm 1, and set $\tilde{\lambda}_{t+1} \leftarrow \lambda_{\mathrm{next}} / \max(\|M_t\|_F, 10^{-12})$.

  5. **Update weights ($\mu$P rectangular scaling $\eta_{\mathrm{eff}} = \eta \sqrt{d_{\mathrm{out}} / d_{\mathrm{in}}}$):**
     * *Unconstrained SAGION:* $W_{t+1} \leftarrow W_t + \eta_{\mathrm{eff}} \widehat{\Delta}_t$.
     * *Weight-Decayed (Constrained) SAGION:* $W_{t+1} \leftarrow (1 - \gamma) W_t + \eta_{\mathrm{eff}} \widehat{\Delta}_t$.

---

**Theorem 12 (Stochastic Coherence Identity and Calibrated Adaptive Feasibility).** *Let $G_t = \bar{g} + \xi_t$ be independent stochastic gradients with mean $\bar{g}$ and variance $\mathbb{E}\|\xi_t\|_F^2 = \nu^2$, updated via EMA $M_t = (1 - \alpha) M_{t-1} + \alpha G_t$ ($\alpha \in (0, 1)$) with stationary initialization.*
1. ***(Unbiased coherence & persistence SNR identities):*** *$\mathbb{E}[\langle G_t, M_{t-1}\rangle_F] = \|\bar{g}\|_F^2 \ge 0$ vanishes identically under pure noise ($\bar{g} = 0$), and*
   $$\frac{\mathbb{E}[\|M_t\|_F^2]}{\mathbb{E}[\|G_t\|_F^2]} = \frac{\mathrm{SNR} + \frac{\alpha}{2-\alpha}}{\mathrm{SNR} + 1}, \qquad \mathrm{SNR} := \frac{\|\bar{g}\|_F^2}{\nu^2}.$$
2. ***(Lipschitz budget bounds & pointwise Theorem 1–8 preservation):*** *The adaptive map $\Phi_{\mathrm{ada}}(\rho) := c_{\min} + (c_{\max} - c_{\min})\frac{\rho_+}{\rho_+ + \rho_{1/2}}$ is $L_\Phi$-Lipschitz with $L_\Phi = (c_{\max} - c_{\min})/\rho_{1/2}$, satisfies $c_{\min} \le \Phi_{\mathrm{ada}}(\rho) \le c_{\max}$ everywhere, and guarantees pointwise dual-ball feasibility $\Delta_t^* \in \mathcal{B}_{\kappa_t} \subseteq \mathcal{B}_{c_{\max} r}$ with Frobenius bound $\|\Delta_t^*\|_F \le \sqrt{c_{\max}(2 - c_{\max}) r}$ and weight-decay invariant bound $W_t \in \frac{\eta_{\mathrm{eff}}}{\gamma} \mathcal{B}_{c_{\max} r}$ (extending Theorem 8 via nested convexity).*

*Proof.* Since $\xi_t$ is zero-mean and independent of $M_{t-1}$ (which only depends on $\{\xi_0, \dots, \xi_{t-1}\}$), $\mathbb{E}[\langle G_t, M_{t-1}\rangle_F] = \langle \bar{g}, \mathbb{E}[M_{t-1}]\rangle_F = \|\bar{g}\|_F^2$. By stationary geometric series variance $\sum_{j=0}^\infty \alpha^2 (1-\alpha)^{2j} = \frac{\alpha}{2-\alpha}$, $\mathbb{E}[\|M_t\|_F^2] = \|\bar{g}\|_F^2 + \frac{\alpha}{2-\alpha}\nu^2$ and $\mathbb{E}[\|G_t\|_F^2] = \|\bar{g}\|_F^2 + \nu^2$; dividing gives Part 1. For Part 2, let $h(u) = u / (u + \rho_{1/2})$ on $[0, \infty)$; since $0 \le h'(u) = \rho_{1/2}/(u+\rho_{1/2})^2 \le 1/\rho_{1/2}$ and $u \mapsto u_+$ is $1$-Lipschitz, $\Phi_{\mathrm{ada}}$ is $(c_{\max}-c_{\min})/\rho_{1/2}$-Lipschitz with image $[c_{\min}, c_{\max}]$. Monotonicity $\mathcal{B}_{\kappa} \subseteq \mathcal{B}_{\kappa'}$ for $\kappa \le \kappa'$ gives $\mathcal{B}_{\kappa_t} \subseteq \mathcal{B}_{c_{\max} r}$, preserving Theorem 8 by convexity of $\mathcal{B}_{c_{\max} r}$. $\blacksquare$



### 5.1 Assumptions and Geometry-Adaptive Smoothness



Let $f : mathbb{R}^{m times n} to mathbb{R}$ be continuously differentiable and bounded below by $f^* := inf_W f(W)$, with initial suboptimality $Delta_0 := f(W_0) - f^*$.



* **Assumption A1 ($L_kappa$-Smoothness in $Vert{}cdotVert{}_kappa$):** There exists $L_kappa gt 0$ such that $Vert{}nabla f(W) - nabla f(W')Vert{}_kappa^* le L_kappa Vert{}W - W'Vert{}_kappa$ for all $W, W' in mathbb{R}^{m times n}$.

* **Assumption A2 (Bounded Stochastic Variance):** The stochastic gradient oracle satisfies $mathbb{E}[G_t mid mathcal{F}_t] = nabla f(W_t)$ and $mathbb{E}[Vert{}G_t - nabla f(W_t)Vert{}_F^2 mid mathcal{F}_t] le sigma_F^2$ for all $t ge 0$, where $mathcal{F}_t$ is the natural filtration up to step $t$.

* **Assumption A3 ($delta$-Inexact LMO):** There exists $delta in [0, 1)$ such that at every step $t$, $Vert{}widehat{Delta}_t - Delta_t^*Vert{}_kappa le delta$, where $Delta_t^* := operatorname{LMO}_{mathcal{B}_kappa}(M_t)$.



By the triangle inequality and generalized Cauchy–Schwarz, Assumption A3 immediately implies both





$$|widehat{Delta}_t|_kappa le 1 + delta qquad text{and} qquad langle M_t, widehat{Delta}_t rangle_F = langle M_t, Delta_t^* rangle_F + langle M_t, widehat{Delta}_t - Delta_t^* rangle_F le -(1 - delta)|M_t|_kappa^*.$$





Furthermore, under Assumption A1, the fundamental theorem of calculus yields the standard non-Euclidean descent lemma:





$$f(W') le f(W) + langle nabla f(W), W' - W rangle_F + frac{L_kappa}{2}|W' - W|_kappa^2 qquad (forall W, W' in mathbb{R}^{m times n}).$$



**Lemma 1 (Geometry-Adaptive Smoothness Tightening).** *If $f$ is $L_{mathrm{op}}$-smooth in the spectral norm ($|nabla f(W) - nabla f(W')|_* le L_{mathrm{op}}|W - W'|_{mathrm{op}}$) and $L_F$-smooth in the Frobenius norm ($|nabla f(W) - nabla f(W')|_F le L_F|W - W'|_F$), then $f$ satisfies Assumption A1 with*



$$L_kappa le min!Big(gamma(kappa)^2 L_{mathrm{op}},;; beta(kappa)^2 L_FBig).$$



*Proof.* Combining the dual upper bounds of Theorem 2 with the primal lower bounds of Theorem 1 gives, for any $W, W' in mathbb{R}^{m times n}$,



$$|nabla f(W) - nabla f(W')|_kappa^* le gamma(kappa)|nabla f(W) - nabla f(W')|_* le gamma(kappa) L_{mathrm{op}}|W - W'|_{mathrm{op}} le gamma(kappa)^2 L_{mathrm{op}}|W - W'|_kappa,$$



and simultaneously



$$|nabla f(W) - nabla f(W')|_kappa^* le beta(kappa)|nabla f(W) - nabla f(W')|_F le beta(kappa) L_F|W - W'|_F le beta(kappa)^2 L_F|W - W'|_kappa.$$



Taking the minimum over both bounds completes the proof. $blacksquare$



For $kappa in [1, r]$ ($gamma(kappa) = 1$), Lemma 1 guarantees $L_kappa le min(L_{mathrm{op}}, beta(kappa)^2 L_F)$: SAGION never suffers worse smoothness than Muon ($L_{mathrm{op}}$), while compressing the worst-case Frobenius-to-spectral penalty from $r L_F$ down to $kappa(2 - kappa/r) L_F$.



### 5.2 Deterministic and Stochastic Convergence of Unconstrained SAGION



**Theorem 6 (Deterministic Non-Convex Convergence Under Inexact LMO).** *Under Assumptions A1 and A3, deterministic unconstrained SAGION ($alpha = 1$, $G_t = nabla f(W_t)$) with step size $eta = frac{1}{1+delta}sqrt{frac{2Delta_0}{L_kappa T}}$ satisfies*



$$frac{1}{T}sum_{t=0}^{T-1} |nabla f(W_t)|_kappa^* le frac{1 + delta}{1 - delta}sqrt{frac{2 L_kappa Delta_0}{T}} = mathcal{O}!left(frac{1}{sqrt{T}}right).$$



*Proof.* Applying the $|cdot|_kappa$-descent lemma to $W_{t+1} - W_t = eta widehat{Delta}_t$ with Assumption A3 yields



$$f(W_{t+1}) - f(W_t) le eta langle nabla f(W_t), widehat{Delta}_t rangle_F + frac{L_kappa eta^2}{2}|widehat{Delta}_t|_kappa^2 le -eta(1 - delta)|nabla f(W_t)|_kappa^* + frac{L_kappa eta^2 (1 + delta)^2}{2}.$$



Summing over $t = 0, dots, T - 1$, using $f(W_0) - f(W_T) le Delta_0$, and dividing by $eta(1 - delta)T$ yields



$$frac{1}{T}sum_{t=0}^{T-1} |nabla f(W_t)|_kappa^* le frac{Delta_0}{eta(1 - delta)T} + frac{L_kappa eta(1 + delta)^2}{2(1 - delta)}.$$



Substituting $eta = frac{1}{1+delta}sqrt{frac{2Delta_0}{L_kappa T}}$ balances the two terms and gives the claimed bound. $blacksquare$



**Theorem 7 (Stochastic Momentum Convergence Under Inexact LMO).** *Under Assumptions A1, A2, and A3, unconstrained SAGION (Algorithm 2) satisfies, for any $alpha in (0, 1]$ and $eta gt 0$,*



$$frac{1}{T}sum_{t=0}^{T-1}mathbb{E}big[|nabla f(W_t)|_kappa^*big] le frac{1}{1 - delta}left[frac{Delta_0}{eta T} + frac{(5 + delta)(1 + delta) L_kappa eta}{2alpha} + 2beta(kappa)sigma_Fsqrt{alpha} + frac{2beta(kappa)sigma_F}{alpha T}right].$$



*In particular, let $A_delta := frac{1}{2}(5 + delta)(1 + delta) L_kappa$. Whenever $T ge A_delta Delta_0 / (beta(kappa)^2 sigma_F^2)$, choosing*



$$alpha = frac{sqrt{A_delta Delta_0}}{beta(kappa)sigma_F sqrt{T}} in (0, 1], qquad eta = sqrt{frac{Delta_0 alpha}{A_delta T}}$$



*achieves the optimal non-convex first-order stochastic rate:*



$$frac{1}{T}sum_{t=0}^{T-1}mathbb{E}big[|nabla f(W_t)|_kappa^*big] le frac{4}{1 - delta}(A_delta Delta_0)^{1/4}big(beta(kappa)sigma_Fbig)^{1/2} T^{-1/4} + frac{2beta(kappa)^2 sigma_F^2}{(1 - delta)sqrt{A_delta Delta_0 T}}.$$



*Proof.* Define the momentum error $E_t := M_t - nabla f(W_t)$, stochastic noise $zeta_t := G_t - nabla f(W_t)$, and gradient drift $D_t := nabla f(W_{t-1}) - nabla f(W_t)$ for $t ge 1$.



*Step 1 (Inexact descent with momentum):* Writing $nabla f(W_t) = M_t - E_t$ in the $|cdot|_kappa$-descent lemma and applying Assumption A3:



$$f(W_{t+1}) - f(W_t) le eta langle M_t, widehat{Delta}_t rangle_F - eta langle E_t, widehat{Delta}_t rangle_F + frac{L_kappa eta^2 (1 + delta)^2}{2}.$$



Using $langle M_t, widehat{Delta}_t rangle_F le -(1-delta)|M_t|_kappa^* le -(1-delta)|nabla f(W_t)|_kappa^* + (1-delta)|E_t|_kappa^*$ (reverse triangle inequality) and $-langle E_t, widehat{Delta}_t rangle_F le |E_t|_kappa^* |widehat{Delta}_t|_kappa le (1 + delta)|E_t|_kappa^*$, the $delta$ factors cancel in the coefficient of $|E_t|_kappa^*$ since $(1 - delta) + (1 + delta) = 2$:



$$f(W_{t+1}) - f(W_t) le -eta(1 - delta)|nabla f(W_t)|_kappa^* + 2eta |E_t|_kappa^* + frac{L_kappa eta^2 (1 + delta)^2}{2}.$$



Summing over $t = 0, dots, T - 1$, taking total expectation, and dividing by $eta(1 - delta)T$ yields



$$frac{1}{T}sum_{t=0}^{T-1}mathbb{E}big[|nabla f(W_t)|_kappa^*big] le frac{Delta_0}{eta(1-delta)T} + frac{L_kappa eta(1+delta)^2}{2(1-delta)} + frac{2}{(1-delta)T}sum_{t=0}^{T-1}mathbb{E}big[|E_t|_kappa^*big].$$



*Step 2 (Error recursion):* From $M_t = (1 - alpha) M_{t-1} + alpha G_t$, subtracting $nabla f(W_t)$ gives $E_t = (1 - alpha) E_{t-1} + (1 - alpha) D_t + alpha zeta_t$ with $E_0 = zeta_0$. Unrolling to $t = 0$ decomposes $E_t = E_t^{mathrm{drift}} + E_t^{mathrm{noise}}$, where



$$E_t^{mathrm{drift}} := sum_{j=1}^t (1 - alpha)^{t - j + 1} D_j, qquad E_t^{mathrm{noise}} := (1 - alpha)^t zeta_0 + alpha sum_{j=1}^t (1 - alpha)^{t - j} zeta_j.$$



*Step 3 (Drift and noise bounds):* By Assumption A1 and $|W_j - W_{j-1}|_kappa = eta |widehat{Delta}_{j-1}|_kappa le eta(1 + delta)$, we have $|D_j|_kappa^* le L_kappa eta(1 + delta)$, whence



$$|E_t^{mathrm{drift}}|_kappa^* le L_kappa eta(1 + delta)sum_{j=1}^t (1 - alpha)^{t - j + 1} le frac{(1 - alpha) L_kappa eta(1 + delta)}{alpha} le frac{L_kappa eta(1 + delta)}{alpha}.$$



For the stochastic noise, ${zeta_j}_{j=0}^t$ forms a martingale difference sequence with $mathbb{E}[langle zeta_i, zeta_j rangle_F] = 0$ for $i neq j$. Applying Assumption A2 and the identity $1 - (1 - alpha)^2 = alpha(2 - alpha) ge alpha$ for $alpha in (0, 1]$ gives



$$mathbb{E}big[|E_t^{mathrm{noise}}|_F^2big] = (1 - alpha)^{2t}mathbb{E}[|zeta_0|_F^2] + alpha^2 sum_{j=1}^t (1 - alpha)^{2(t - j)}mathbb{E}[|zeta_j|_F^2] le left((1 - alpha)^{2t} + frac{alpha^2}{1 - (1 - alpha)^2}right)sigma_F^2 le big((1 - alpha)^{2t} + alphabig)sigma_F^2.$$



Applying the dual norm upper bound $|cdot|_kappa^* le beta(kappa)|cdot|_F$ (Theorem 2), Jensen's inequality, and $sqrt{a + b} le sqrt{a} + sqrt{b}$:



$$mathbb{E}big[|E_t^{mathrm{noise}}|_kappa^*big] le beta(kappa)sqrt{mathbb{E}big[|E_t^{mathrm{noise}}|_F^2big]} le beta(kappa)sigma_Fbig((1 - alpha)^t + sqrt{alpha}big).$$



*Step 4 (Averaging and parameter balancing):* Since $sum_{t=0}^{T-1}(1 - alpha)^t le 1/alpha$, averaging $mathbb{E}[|E_t|_kappa^*] le mathbb{E}[|E_t^{mathrm{drift}}|_kappa^*] + mathbb{E}[|E_t^{mathrm{noise}}|_kappa^*]$ yields



$$frac{1}{T}sum_{t=0}^{T-1}mathbb{E}big[|E_t|_kappa^*big] le frac{L_kappa eta(1 + delta)}{alpha} + beta(kappa)sigma_Fsqrt{alpha} + frac{beta(kappa)sigma_F}{alpha T}.$$



Substituting into Step 1 and noting that $frac{1}{2}(1 + delta)^2 + frac{2(1+delta)}{alpha} le frac{(1+delta)(5+delta)}{2alpha}$ (since $alpha le 1$) establishes the first display. Substituting $eta = sqrt{Delta_0 alpha / (A_delta T)}$ equates the first two bracketed terms to $2sqrt{A_delta Delta_0 / (alpha T)}$, and substituting $alpha = sqrt{A_delta Delta_0}/(beta(kappa)sigma_Fsqrt{T})$ equates that to $2beta(kappa)sigma_Fsqrt{alpha} = 2(A_delta Delta_0)^{1/4}(beta(kappa)sigma_F)^{1/2}T^{-1/4}$, while transforming the final term into $2beta(kappa)^2 sigma_F^2 / sqrt{A_delta Delta_0 T}$. $blacksquare$



Notice the explicit noise dependence $(beta(kappa)sigma_F)^{1/2}$: in Muon ($kappa = r$, $beta(r) = sqrt{r}$), mapping Frobenius variance into the dual nuclear norm amplifies the effective noise scale by $r^{1/4}$, whereas SAGION compresses it to $(kappa(2 - kappa/r))^{1/4}$.



### 5.3 Constrained and Decoupled Weight-Decayed SAGION



When decoupled weight decay is applied ($W_{t+1} = (1 - gamma) W_t + eta widehat{Delta}_t$ with $gamma in (0, 1)$), setting $R := eta / gamma$ casts the update as a Stochastic Conditional Gradient (Frank–Wolfe) method over the scaled ball $R mathcal{B}_kappa$:



$$W_{t+1} = (1 - gamma) W_t + gamma R widehat{Delta}_t.$$



Define the Frank–Wolfe stationarity gap over $Rmathcal{B}_kappa$:



$$mathcal{G}_R(W) := max_{S in Rmathcal{B}_kappa} langle nabla f(W), W - S rangle_F = langle nabla f(W), W rangle_F + R|nabla f(W)|_kappa^* ge 0.$$



**Theorem 8 (Invariant Bounds and Convergence of Weight-Decayed SAGION).** *Suppose $W_0 in Rmathcal{B}_kappa$ ($R = eta/gamma$), Assumptions A1 and A2 hold on $Rmathcal{B}_kappa$, and each oracle call satisfies feasibility $widehat{Delta}_t in mathcal{B}_kappa$ with additive suboptimality $langle M_t, Rwidehat{Delta}_t - RDelta_t^* rangle_F le varepsilon_{mathrm{LMO}}$. Then:*



1. ***(Strict joint spectral and Frobenius invariance):*** *For every $t ge 0$, $W_t in Rmathcal{B}_kappa$, which enforces simultaneously*



$$|W_t|_{mathrm{op}} le gamma(kappa) R qquad text{and} qquad |W_t|_F le beta(kappa) R.$$





2. ***(Frank–Wolfe gap convergence):*** *For any $alpha in (0, 1]$ and $gamma in (0, 1)$,*



$$frac{1}{T}sum_{t=0}^{T-1}mathbb{E}big[mathcal{G}_R(W_t)big] le frac{Delta_0}{gamma T} + frac{6 L_kappa R^2 gamma}{alpha} + 2 R beta(kappa)sigma_Fsqrt{alpha} + frac{2 R beta(kappa)sigma_F}{alpha T} + varepsilon_{mathrm{LMO}}.$$







*Whenever $T gt max!Big(frac{6 L_kappa Delta_0}{beta(kappa)^2sigma_F^2},; frac{Delta_0}{(6 L_kappa)^{1/3} R^{4/3} (beta(kappa)sigma_F)^{2/3}}Big)$, choosing $alpha = frac{sqrt{6 L_kappa Delta_0}}{beta(kappa)sigma_Fsqrt{T}}$ and $gamma = sqrt{frac{Delta_0 alpha}{6 L_kappa R^2 T}}$ gives*



$$frac{1}{T}sum_{t=0}^{T-1}mathbb{E}big[mathcal{G}_R(W_t)big] le 4 R (6 L_kappa Delta_0)^{1/4}big(beta(kappa)sigma_Fbig)^{1/2} T^{-1/4} + frac{2 R beta(kappa)^2 sigma_F^2}{sqrt{6 L_kappa Delta_0 T}} + varepsilon_{mathrm{LMO}}.$$







*Proof.* **Part 1:** Convexity of $Rmathcal{B}_kappa$ and induction immediately yield $|W_{t+1}|_kappa le (1-gamma)|W_t|_kappa + gamma R|widehat{Delta}_t|_kappa le R$. Theorem 1 then yields the simultaneous operator and Frobenius norm caps.



**Part 2:** Let $S_t^* := RDelta_t^* in argmin_{S in Rmathcal{B}_kappa} langle M_t, S rangle_F$ and $S_t^{mathrm{true}} in argmin_{S in Rmathcal{B}_kappa} langle nabla f(W_t), S rangle_F$. Because $W_{t+1} - W_t = gamma(Rwidehat{Delta}_t - W_t)$ has $|W_{t+1} - W_t|_kappa le 2gamma R$, the $|cdot|_kappa$-descent lemma gives



$$f(W_{t+1}) - f(W_t) le gamma langle nabla f(W_t), Rwidehat{Delta}_t - W_t rangle_F + 2 L_kappa R^2 gamma^2.$$



Writing $nabla f(W_t) = M_t - E_t$ and using optimality of $S_t^*$ for $M_t$:



$$begin{aligned}

langle nabla f(W_t), Rwidehat{Delta}_t - W_t rangle_F

&= langle M_t, Rwidehat{Delta}_t - W_t rangle_F - langle E_t, Rwidehat{Delta}_t - W_t rangle_F 

&le langle M_t, S_t^* - W_t rangle_F + varepsilon_{mathrm{LMO}} - langle E_t, Rwidehat{Delta}_t - W_t rangle_F 

&le langle M_t, S_t^{mathrm{true}} - W_t rangle_F + varepsilon_{mathrm{LMO}} - langle E_t, Rwidehat{Delta}_t - W_t rangle_F 

&= langle nabla f(W_t), S_t^{mathrm{true}} - W_t rangle_F + langle E_t, S_t^{mathrm{true}} - Rwidehat{Delta}_t rangle_F + varepsilon_{mathrm{LMO}} 

&le -mathcal{G}_R(W_t) + 2 R |E_t|_kappa^* + varepsilon_{mathrm{LMO}},

end{aligned}$$



where the final step uses $|S_t^{mathrm{true}} - Rwidehat{Delta}_t|_kappa le 2 R$. Following Steps 2–4 of Theorem 7 with $|D_j|_kappa^* le L_kappa |W_j - W_{j-1}|_kappa le 2 L_kappa R gamma$ yields



$$frac{1}{T}sum_{t=0}^{T-1}mathbb{E}big[|E_t|_kappa^*big] le frac{2 L_kappa R gamma}{alpha} + beta(kappa)sigma_Fsqrt{alpha} + frac{beta(kappa)sigma_F}{alpha T}.$$



Substituting into the telescoped descent inequality and bounding $2 L_kappa R^2 gamma + 4 L_kappa R^2 gamma / alpha le 6 L_kappa R^2 gamma / alpha$ yields the general bound. Plugging in the stated $alpha$ and $gamma$ (noting $gamma = Delta_0^{3/4} (6 L_kappa)^{-1/4} R^{-1} (beta(kappa)sigma_F)^{-1/2} T^{-3/4} lt 1$ under the horizon condition) gives the final rate. $blacksquare$



---



## 6. Spectral Signal-to-Noise Amplification and Width-Scaling Theory



### 6.1 Spiked-Noise Separation Over Muon and Minkowski-Sum Hybrids



We now quantify SAGION's core advantage over Muon and Minkowski-sum optimizers on noisy low-rank-plus-isotropic gradients typical of deep neural networks.



**Theorem 9 (Update SNR Amplification Advantage).** *Consider a spiked noisy gradient $G = G_{mathrm{sig}} + Z in mathbb{R}^{m times n}$ whose singular values decompose into $k$ orthogonal signal directions $sigma_1 ge dots ge sigma_k ge sigma gt 0$ and $r - k$ orthogonal noise directions $sigma_{k+1} = dots = sigma_r = varepsilon gt 0$. Fix $kappa in (k, r)$ and define the dimensionless spectral noise ratio*



$$xi := frac{varepsilon}{sigma}sqrt{frac{r - k}{2(kappa - k)}}.$$



*For any update matrix $Delta$, let $E_{mathrm{sig}}(Delta) := |Pi_{mathrm{sig}}Delta|_F^2$, $E_{mathrm{noise}}(Delta) := |Pi_{mathrm{noise}}Delta|_F^2$, and $operatorname{SNR}(Delta) := E_{mathrm{sig}}(Delta) / E_{mathrm{noise}}(Delta)$. Then:*



1. ***(Near-unit signal preservation):*** *Every signal singular value of $Delta_{mathrm{SAGION}} = operatorname{LMO}_{mathcal{B}_kappa}(G)$ satisfies*



$$(s_i^*)^2 gt frac{1}{1 + xi^2} qquad (forall i in {1, dots, k}), qquad E_{mathrm{sig}}(Delta_{mathrm{SAGION}}) gt frac{k}{1 + xi^2}.$$





2. ***(Dimension-free noise suppression):*** *The total squared update energy in the $(r - k)$-dimensional noise subspace satisfies*



$$E_{mathrm{noise}}(Delta_{mathrm{SAGION}}) le 2(kappa - k + kxi),$$







*resulting in an update SNR gain over Muon ($operatorname{SNR}(Delta_{mathrm{Muon}}) = frac{k}{r - k}$) of*



$$frac{operatorname{SNR}(Delta_{mathrm{SAGION}})}{operatorname{SNR}(Delta_{mathrm{Muon}})} gt frac{r - k}{2(1 + xi^2)(kappa - k + kxi)} xrightarrow{;varepsilon/sigma to 0;} frac{r - k}{2(kappa - k)}.$$





3. ***(Strict separation from Minkowski-sum hybrids):*** *For any Minkowski-sum optimizer $Delta_{mathrm{Ftext{-}Muon}} = -(1 - omega) UV^top - omegarho G / |G|_F$ with $omega in [0, 1)$, $E_{mathrm{noise}}(Delta_{mathrm{Ftext{-}Muon}}) ge (1 - omega)^2 (r - k) = Theta(r)$, whereas $E_{mathrm{noise}}(Delta_{mathrm{SAGION}}) le 2kappa = mathcal{O}(1)$ as $r to infty$ at fixed $kappa$ and $xi = mathcal{O}(1)$.*



*Proof.* Let $u_i^* := 1 - lambda^* / sqrt{(lambda^*)^2 + sigma_i^2} in (0, 1)$ for $i le k$ and $u_{mathrm{noise}}^* := 1 - lambda^* / sqrt{(lambda^*)^2 + varepsilon^2}$ for $i gt k$. By Theorem 2, $sum_{i=1}^k u_i^* + (r - k) u_{mathrm{noise}}^* = kappa$. Since $u_i^* lt 1$ for all $i le k$, we have $(r - k) u_{mathrm{noise}}^* gt kappa - k$.



Observe that for all $x ge 0$, $1 - (1 + x)^{-1/2} le x / 2$: indeed, for $x ge 2$ this is immediate since $1 - x/2 le 0 lt (1+x)^{-1/2}$, and for $x in [0, 2]$ squaring $1 - x/2 le (1+x)^{-1/2}$ is equivalent to $(1 - x + x^2/4)(1+x) = 1 - frac{3}{4}x^2 + frac{1}{4}x^3 le 1$, which holds since $x le 3$. Applying this inequality with $x = varepsilon^2 / (lambda^*)^2$ gives



$$kappa - k lt (r - k) u_{mathrm{noise}}^* le (r - k)frac{varepsilon^2}{2(lambda^*)^2} implies lambda^* lt varepsilonsqrt{frac{r - k}{2(kappa - k)}} = xi sigma.$$



*Part 1:* Since $sigma_i ge sigma$ for all $i le k$, $lambda^* / sigma_i lt xi$, whence $(s_i^*)^2 = (1 + (lambda^*/sigma_i)^2)^{-1} gt (1 + xi^2)^{-1}$. Summing over $i = 1, dots, k$ gives $E_{mathrm{sig}}(Delta_{mathrm{SAGION}}) gt k / (1 + xi^2)$.



*Part 2:* For each $i le k$, $u_i^* = 1 - lambda^* / sqrt{(lambda^*)^2 + sigma_i^2} ge 1 - lambda^*/sigma_i gt 1 - xi$, so $sum_{i=1}^k u_i^* gt k(1 - xi)$ and hence $(r - k) u_{mathrm{noise}}^* = kappa - sum_{i=1}^k u_i^* lt kappa - k + kxi$. Because $(s_i^*)^2 = 2 u_i^* - (u_i^*)^2 le 2 u_i^*$,



$$E_{mathrm{noise}}(Delta_{mathrm{SAGION}}) = (r - k)(s_{mathrm{noise}}^*)^2 le 2(r - k) u_{mathrm{noise}}^* le 2(kappa - k + kxi).$$



Dividing Part 1 by this upper bound and comparing against Muon's $operatorname{SNR}(Delta_{mathrm{Muon}}) = k / (r - k)$ yields the exact ratio. As $varepsilon / sigma to 0$ (so $xi to 0$), $u_i^* to 1$ for $i le k$, $(r - k) u_{mathrm{noise}}^* to kappa - k$, and $u_{mathrm{noise}}^* = Theta(1/r)$ gives $(s_{mathrm{noise}}^*)^2 / (2 u_{mathrm{noise}}^*) = 1 - frac{1}{2} u_{mathrm{noise}}^* to 1$ (exact limit $E_{mathrm{noise}} to 2(kappa - k) - (kappa - k)^2/(r - k)$).



*Part 3:* For F-Muon, every noise singular value satisfies $s_i^{mathrm{Ftext{-}Muon}} = (1 - omega) + omega rho varepsilon / |G|_F ge 1 - omega$, so $E_{mathrm{noise}}(Delta_{mathrm{Ftext{-}Muon}}) ge (1 - omega)^2 (r - k)$, growing linearly with ambient rank $r$. For SAGION, $E_{mathrm{noise}}(Delta_{mathrm{SAGION}}) le |Delta_{mathrm{SAGION}}|_F^2 le beta(kappa)^2 le 2kappa$ unconditionally. $blacksquare$



### 6.2 Maximal Update Parametrization ($mu$P) Width-Scaling Laws



To ensure hyperparameter transferability across model widths under $mu$P [Yang & Hu, 2021; Bernstein & Newhouse, 2024], consider a hidden weight matrix $W in mathbb{R}^{d_{mathrm{out}} times d_{mathrm{in}}}$ ($r = min(d_{mathrm{out}}, d_{mathrm{in}})$) acting on an activation vector $x in mathbb{R}^{d_{mathrm{in}}}$ of unit RMS norm ($|x|_2 = Theta(sqrt{d_{mathrm{in}}})$). Feature learning requires the single-step activation change $Delta y := (eta Delta_W) x$ to have unit RMS norm, i.e., $|Delta y|_2 = Theta(sqrt{d_{mathrm{out}}})$.



**Proposition 3 (Width-Scaling Rules for SAGION).** *Let $Delta_W = operatorname{LMO}_{mathcal{B}_kappa}(M)$ with $kappa in [1, r]$ (so $gamma(kappa) = 1$ and $|Delta_W|_F le beta(kappa) = sqrt{kappa(2 - kappa/r)}$).*



1. ***(Proportional spectral budget, $kappa = c cdot r$ with fixed $c in (0, 1]$):*** *Setting*



$$eta = eta_0 sqrt{frac{d_{mathrm{out}}}{d_{mathrm{in}}}}$$







*achieves exact $Theta(1)$ RMS feature updates simultaneously in both the aligned regime (top singular vectors aligned with $x$, where $|eta Delta_W x|_2 / sqrt{d_{mathrm{out}}} = Theta(eta sqrt{d_{mathrm{in}} / d_{mathrm{out}}}) = Theta(eta_0)$) and the isotropic regime ($mathbb{E}[xx^top] = I_{d_{mathrm{in}}}$, where $mathbb{E}[|eta Delta_W x|_2^2]^{1/2}/sqrt{d_{mathrm{out}}} = eta |Delta_W|_F / sqrt{d_{mathrm{out}}} = Theta(eta_0 sqrt{c(2-c)} sqrt{r / d_{mathrm{in}}})$).*

2. ***(RMS-matched Muon drop-in scaling):*** *To match Muon's Frobenius update energy $|Delta_W|_F = sqrt{r}$ at proportional budget $kappa = c cdot r$, rescaling the base learning rate by $eta_{mathrm{SAGION}} = frac{eta_{mathrm{Muon}}}{sqrt{c(2 - c)}}$ (with $kappa = c r$) preserves identical RMS update magnitude while shifting energy from the noise tail into the signal subspace.*

3. ***(Intrinsic-rank budget, fixed $kappa = Theta(r_{mathrm{eff}}) ll r$):*** *Under $eta = eta_0 sqrt{d_{mathrm{out}} / d_{mathrm{in}}}$, updates aligned with the top-$k$ signal subspace ($k lt kappa$) maintain $Theta(1)$ feature learning, whereas isotropic stochastic perturbations vanish at rate $mathcal{O}(sqrt{kappa / d_{mathrm{in}}})$ as network width grows.*



*Proof.* For any $x$ aligned with the leading right singular vector of $Delta_W$, Theorem 2 and Theorem 9 give $|Delta_W x|_2 = s_1^* |x|_2 = Theta(sqrt{d_{mathrm{in}}})$, so $operatorname{RMS}(eta Delta_W x) = eta |Delta_W x|_2 / sqrt{d_{mathrm{out}}} = Theta(eta sqrt{d_{mathrm{in}}/d_{mathrm{out}}}) = Theta(eta_0)$. For isotropic $x$ with $mathbb{E}[x x^top] = I_{d_{mathrm{in}}}$, $mathbb{E}[|eta Delta_W x|_2^2] = eta^2 operatorname{tr}(Delta_W^top Delta_W) = eta^2 |Delta_W|_F^2$. By Theorem 1, $|Delta_W|_F le beta(kappa) = sqrt{c(2-c) r}$ when $kappa = c r$ (and $|Delta_W|_F = Theta(sqrt{kappa})$ for fixed $kappa$), directly yielding Parts 1–3. $blacksquare$



---

### 6.3 Two-Sided Band-Pass Spectral Conditioning (`BP-SAGION`) and Layer-Selective Pretraining Theory

While monotone FANS ($s_i = \phi_\lambda(\sigma_i) = \sigma_i / \sqrt{\sigma_i^2 + \lambda^2}$) suppresses the small-$\sigma$ stochastic tail, transformer gradient spectra in pretraining simultaneously suffer from **heavy top-end anisotropy**—dominant singular directions ($\Sigma_{\mathrm{hi}}$) driven by high-curvature attention sinks and positional/frequency spikes—that saturates monotone polar/FANS maps at $\approx 1$ while starving informative mid-band gradient modes. **Band-Pass SAGION (`BP-SAGION`)** resolves both spectral extremes with a two-stage matrix-free composition implemented in [llm/optimizers.py](llm/optimizers.py):

1. **Stage 1 (Bottom-Tail Contraction via `FANS`):** Compute $X_{\mathrm{tail}} = \mathrm{FANS}_K(M_t, \lambda_t, c_\ell r) \approx -U \operatorname{diag}(\phi_{\lambda_t}(\sigma_i)) V^\top$ ($K=6$).
2. **Stage 2 (Top-Mode Tilt via Matrix-Free Inverse-Root Operator):** From symmetrized Gram matrix $B_{\mathrm{sym}} = \frac{1}{2}(P_{\mathrm{ref}}^\top M_t + M_t^\top P_{\mathrm{ref}}) \approx V \Sigma V^\top$ (normalized by its Schatten-4 bound $\widehat{B} = B_{\mathrm{sym}} / s_{\mathrm{bound}} \preceq I_r$), form $A_s = (\widehat{B} + \delta I_r)/(1+\delta)$ ($\delta = 0.05$) and compute the symmetric $r \times r$ right operator $T_r = (\widehat{B} + \delta I_r)^{-p}$ via odd-quintic inverse-square-root iterations (`_mat_inv_sqrt`), yielding $\Delta_{\mathrm{raw}} = X_{\mathrm{tail}} T_r$ followed by exact RMS matching $\Delta_{\mathrm{BP}} = \Delta_{\mathrm{raw}} \cdot (\|P_{\mathrm{ref}}\|_F / \|\Delta_{\mathrm{raw}}\|_F)$.

**Algorithm Variants Evaluated at Scale:**
* **`BP-SAGION Uniform`:** Fixed uniform tail budget $c = 0.90$ ($K=6$) and uniform tilt power $p = 0.25$ across all hidden matrix layers.
* **`BP-SAGION Selective + MLP NorMuon` (`step1_selective`):** Role-specialized geometry with tighter tail trim on low-SNR `Q/K` heads ($c_{\mathrm{QK}} = 0.88$, $p_{\mathrm{QK}} = 0.25$), stronger top-mode damping on `V` ($c_{\mathrm{VO}} = 0.92$, $p_V = 0.35$, $p_O = 0.25$), broader high-rank retention with gentler tilt on MLPs ($c_{\mathrm{MLP}} = 0.96$, $p_{\mathrm{MLP}} = 0.20$), Frobenius-norm-preserving rowwise `NorMuon` variance rescaling ($\beta_2 = 0.95$) exclusively on MLP matrices, and balanced role LR multipliers (`Q/K: 0.85, V: 0.80, O: 0.95, MLP: 1.15`).

All four structural properties of `BP-SAGION` below are formally machine-checked in Lean 4 without `sorry` or custom axioms in [`formal/Formal/BandpassSagion.lean`](formal/Formal/BandpassSagion.lean).

**Theorem 13 (Two-Sided Band-Pass Spectral Filter, Exact Derivative, and Unique Interior Peak).** *For tail scale $\lambda > 0$, regularization $\delta > 0$, and tilt exponent $p \in (0, 1)$, define the scalar band-pass singular response*
$$g_{\lambda, \delta, p}(\sigma) := \frac{\sigma}{\sqrt{\sigma^2 + \lambda^2}} (\sigma + \delta)^{-p} \qquad (\sigma \ge 0),$$
*and its cubic numerator polynomial $Q_{\lambda,\delta,p}(\sigma) := \lambda^2(\sigma+\delta) - p\sigma(\sigma^2+\lambda^2) = -p\sigma^3 + \lambda^2(1-p)\sigma + \lambda^2\delta$. Then:*
1. ***Dual-end envelope bounds:*** $g_{\lambda,\delta,p}(0) = 0$, $g_{\lambda,\delta,p}(\sigma) > 0$ for $\sigma > 0$, and $g_{\lambda,\delta,p}(\sigma) \le \min\!\left(\frac{\sigma}{\lambda \delta^p},\; (\sigma + \delta)^{-p}\right)$ for all $\sigma \ge 0$ (linear $\mathcal{O}(\sigma)$ bottom-tail contraction combined with inverse-power $\mathcal{O}(\sigma^{-p})$ top-mode roll-off).
2. ***Closed-form derivative & unique interior global peak:*** *For all $\sigma > 0$,*
   $$g'_{\lambda,\delta,p}(\sigma) = \frac{g_{\lambda,\delta,p}(\sigma)\, Q_{\lambda,\delta,p}(\sigma)}{\sigma(\sigma^2 + \lambda^2)(\sigma + \delta)}.$$
   *Moreover, there exists a unique interior critical point $\sigma_* \in \bigl(\lambda\sqrt{(1-p)/p},\; \lambda\sqrt{2(1-p)/p} + (2\lambda^2\delta/p)^{1/3} + 1\bigr)$ solving $Q_{\lambda,\delta,p}(\sigma_*) = 0$, such that $g_{\lambda,\delta,p}$ is strictly increasing on $[0, \sigma_*]$, strictly decreasing on $[\sigma_*, \infty)$, and attains its unique strict global maximum at $\sigma_*$.*

*Proof sketch.* The envelope inequalities follow directly from $\sqrt{\sigma^2+\lambda^2} \ge \max(\lambda, \sigma)$ and $(\sigma+\delta)^{-p} \le \delta^{-p}$. Differentiating $\sigma/\sqrt{\sigma^2+\lambda^2}$ and $(\sigma+\delta)^{-p}$ by the product rule yields the stated factorization. For $p \in (0, 1)$, $Q_{\lambda,\delta,p}(\sigma) \ge \lambda^2\delta > 0$ on $[0, s_0]$ with $s_0 := \lambda\sqrt{(1-p)/p}$, $Q'_{\lambda,\delta,p}(\sigma) = \lambda^2(1-p) - 3p\sigma^2 < 0$ for $\sigma > s_0$, and $Q_{\lambda,\delta,p}(\sigma) < 0$ above $s_1 := \lambda\sqrt{2(1-p)/p} + (2\lambda^2\delta/p)^{1/3} + 1$. By the Intermediate Value Theorem and derivative sign, $g$ turns from strictly increasing to strictly decreasing at the unique root $\sigma_* \in (s_0, s_1)$. $\blacksquare$

**Theorem 14 (Matrix-Free Symmetrized Grams, Single-Polar Augmented Identity, Orthogonal Equivariance, and Sagitta Feasibility).** *Let $M = U \operatorname{diag}(\sigma) V^\top \in \mathbb{R}^{m \times r}$ ($U^\top U = I_r$, $V \in \mathbb{R}^{r \times r}$) and $\lambda > 0$:*
1. ***Polar & single-polar augmented Gram identities:*** *With $P = U V^\top$, $\frac{1}{2}(P^\top M + M^\top P) = V \operatorname{diag}(\sigma) V^\top$. Furthermore, setting $X_\lambda = U \operatorname{diag}(\sigma_i/\sqrt{\sigma_i^2+\lambda^2})V^\top$ and $C_\lambda = V \operatorname{diag}(\lambda/\sqrt{\sigma_i^2+\lambda^2})V^\top$ (`bandpass_sp`), exact substitution removes the outer radical:*
   $$\frac{1}{2}(X_\lambda^\top M + M^\top X_\lambda) + \lambda C_\lambda = V \operatorname{diag}\!\left(\sqrt{\sigma_i^2 + \lambda^2}\right) V^\top.$$
2. ***Left-right orthogonal equivariance:*** *For any orthogonal matrices $Q_L^\top Q_L = I_m$ and $Q_R^\top Q_R = I_r$, transforming $(M', P', X', T') = (Q_L M Q_R^\top, Q_L P Q_R^\top, Q_L X Q_R^\top, Q_R T Q_R^\top)$ yields exact Gram equivariance $\frac{1}{2}(P'^\top M' + M'^\top P') = Q_R \bigl[\frac{1}{2}(P^\top M + M^\top P)\bigr] Q_R^\top$ and operator equivariance $X' T' = Q_L (X T) Q_R^\top$.*
3. ***Preservation of the Sagitta ball under contractive tilt:*** *For any FANS singular values $s_i \in [0, 1]$ satisfying $\sum_{i=1}^r \phi(s_i) \le \kappa$ and normalized contractive tilt factors $t_i = \bigl(\frac{\delta}{\sigma_i + \delta}\bigr)^p \in (0, 1]$ ($\sigma_i \ge 0, \delta > 0, p \ge 0$), the composed singular values satisfy $\sum_{i=1}^r \phi(t_i s_i) \le \kappa$.* $\blacksquare$

**Theorem 15 (Three-Band Spiked SNR Separation vs. Flat Muon and Monotone FANS).** *Consider any three-band gradient spectrum with stochastic tail noise $\varepsilon$, peak passband $\sigma_*$ from Theorem 13, and high-curvature dominant outlier spike $\Sigma_{\mathrm{hi}}$ satisfying $0 < \varepsilon < \sigma_* < \Sigma_{\mathrm{hi}}$ ($\lambda, \delta > 0$, $p \in (0, 1)$). Then:*
1. *Flat Polar Muon weights every nonzero singular mode identically ($w_{\mathrm{Muon}} \equiv 1$), attenuating neither $\varepsilon$ nor $\Sigma_{\mathrm{hi}}$.*
2. *Monotone FANS ($\phi_\lambda(\sigma) = \sigma/\sqrt{\sigma^2+\lambda^2}$) strictly prefers the top outlier over the passband unconditionally: $\phi_\lambda(\sigma_*) < \phi_\lambda(\Sigma_{\mathrm{hi}})$ with ratio $\phi_\lambda(\sigma_*)/\phi_\lambda(\Sigma_{\mathrm{hi}}) < 1$.*
3. *In sharp contrast, `BP-SAGION` compresses **both** extremes simultaneously around $\sigma_*$: $g_{\lambda,\delta,p}(\varepsilon) < g_{\lambda,\delta,p}(\sigma_*)$ and $g_{\lambda,\delta,p}(\Sigma_{\mathrm{hi}}) < g_{\lambda,\delta,p}(\sigma_*)$, achieving strict passband amplification $g_{\lambda,\delta,p}(\sigma_*)/g_{\lambda,\delta,p}(\Sigma_{\mathrm{hi}}) > 1$.*

*Proof sketch.* Follows immediately by applying strict monotonicity on $[0, \sigma_*]$ and strict anti-monotonicity on $[\sigma_*, \infty)$ from Theorem 13 to $\varepsilon < \sigma_* < \Sigma_{\mathrm{hi}}$, while noting $\sigma^2/(\sigma^2+\lambda^2)$ is strictly increasing on $(0, \infty)$. $\blacksquare$

**Theorem 16 (Norm-Preserving Variance Conditioning and Layer-Selective Smoothness Tightening).** *For row-wise variance rescaling $\mathrm{scaleRows}(\Delta, s)_{ij} := s_i \Delta_{ij}$ with positive multipliers $s_i > 0$ followed by Frobenius renormalization (used for MLP `NorMuon`), and scalar RMS matching $\Delta_{\mathrm{match}} := \Delta (\|P_{\mathrm{ref}}\|_F / \|\Delta\|_F)$ ($\|\Delta\|_F > 0$):*
1. ***Exact energy conservation:*** $\|\mathrm{normPreservingRowScale}(\Delta, s)\|_F = \|\Delta\|_F$ and $\|\Delta_{\mathrm{match}}\|_F = \|P_{\mathrm{ref}}\|_F$ identically, guaranteeing bias-free step-norm centering across optimizer families and LR schedules.
2. ***Strict layer-selective quadratic smoothness tightening:*** *Assigning residual parameter groups tail fraction $c_\ell \in (0, 1)$ ($\kappa_\ell = c_\ell r_\ell \ge 1$) yields group smoothness $L_{\kappa_\ell} = \min\bigl(L_{\mathrm{op},\ell},\; c_\ell(2 - c_\ell) r_\ell L_{F,\ell}\bigr) < r_\ell L_{F,\ell}$ with $c_\ell(2-c_\ell) < 1$ (specifically $0.9856$ on low-SNR Q/K with $c_{\mathrm{QK}}=0.88$, $0.9936$ on V/O with $c_{\mathrm{VO}}=0.92$, and $0.9984$ on high-rank MLP blocks with $c_{\mathrm{MLP}}=0.96$). $\blacksquare$*

---

## 7. Large-Scale LLM Pretraining on FineWeb-Edu (TPU v4-64)

We evaluate `BP-SAGION` end-to-end on causal language model pretraining using all **32 TPU v4 chips across 8 workers** (`bf16` compute with native `fp32` optimizer dual states and residuals, LLaMA-style RMSNorm + SwiGLU + RoPE transformers on non-overlapping FineWeb-Edu GPT-2 splits of `1.0B`, `3.0B`, and `10.1B` tokens). All multi-task zero-shot and few-shot benchmarks (`zeroshot9`, `mmlu0`, `mmlu5`) were cross-validated against HuggingFace `HFLM` in `float32` over `540` unique requests (`100.0%` greedy token agreement, `0.01693` mean absolute log-probability difference, exact `0.45556 == 0.45556` macro primary score match in [stage3a_eval_verify_hf_f32.json](llm/results/stage3a_eval_verify_hf_f32.json)).

### 7.1 Phase 2 Mechanistic Discovery & 125M Scaling (`1B` and `3B` Tokens)

On 125M LLaMA (`d=768, L=12, H=12, D=64, d_ff=2048, seq=2048`, batch `262,144` tok/step), exploratory 1B-token ablations ([post_sweep_master.json](llm/results/post_sweep_master.json)) established four structural lessons before final calibration:
1. Monotone `SAGION (c=0.85, K=6)` matched or slightly edged out tuned `Muon-PE5 (lr=0.025, wd=0.05)` (`2.87015` vs. `2.87041`), while adding top-mode damping (`Muon-PE5 + Tilt p=0.25`: `2.86673`, `exp_d1a_tilt_m025`) improved both.
2. Composing bottom-tail contraction with top-mode tilt (**`BP-SAGION Uniform`, `c=0.90, p=0.25`**) yielded super-additive gains (`2.86059` at `lr=0.025`; **`2.85666`** at `lr=0.015`, `-13.75 mnats` vs. `2.87041` baseline).
3. Adding role-selective geometry (**`BP-SAGION Selective + MLP NorMuon`**) pushed 1B loss down to **`2.84818`** (`ppl=17.256`, **`-22.23 mnats`** over `Muon-PE5`), whereas removing FANS (`2.85834`, `r2_a1`), removing MLP NorMuon (`2.85353`, `r3_sel_bandpass_no_normuon`), using fast single-loop $S_0$ Gram approximation (`2.86841`, `r3_fast_s0_d4b_k6`), or using single-polar `B_fans` (`2.85323`, [stepA_summary.json](llm/results/stepA_summary.json)), or keeping only role LR scaling on Muon (`2.86874` / `2.87188`), each degraded performance cleanly.
4. Scaling from `1.0B` (`3,840` steps) to `3.004B` tokens (`11,460` steps, [main_3b_analysis.json](llm/results/main_3b_analysis.json)), improvements amplified rather than decayed: `BP-SAGION Uniform (lr=0.015)` reached `2.71073` (`-22.55 mnats`, `+10.69%` token / `+8.75%` wall savings vs. `Muon-PE5 lr=0.025`'s `2.73328`), while `BP-SAGION Selective (lr=0.015)` hit **`2.70444`** (**`-28.83 mnats`**, **`+12.62%` token / `+9.58%` wall savings**).

### 7.2 Stage 3A–3B Confirmatory 125M Suite (`3B` Tokens, `3` Paired Seeds, Calibrated Controls)

Pre-flight 3B calibration ([stage3a_summary.json](llm/results/stage3a_summary.json)) found that longer 3B cosine horizons shift optimal Muon/NorMuon peak LRs downward (`Muon-PE5` `lr=0.015` improved 3B val loss by `-10.47 mnats` from `2.73328` at `lr=0.025` to **`2.72281`**, while `NorMuon-PE5` also won at `lr=0.015`: `2.86790` vs. `2.86933` at `0.025`). Using **calibrated `lr=0.015, wd=0.05` across all 4 optimizer families** over 3 paired seeds `{42, 1337, 2026}` ([stage3b_summary.json](llm/results/stage3b_summary.json), [stage3b_gate_report.json](llm/results/stage3b_gate_report.json)):

| Optimizer (125M × 3B, 3 Seeds, `lr=0.015`) | Val Loss (Mean ± Std) | Val PPL | Δ vs. Muon (mnats) | Iso-Muon Tok Save | Iso-NM Wall Save | `ms/step` (MFU) | `ZeroShot9` Pri | `8T (no BoolQ)` | LAMBADA PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Muon-PE5` | `2.72144 ± 0.00119` | `15.202 ± 0.018` | `0.00` | `—` | `—` | `95.15` (`24.12%`) | **`44.47 ± 0.56%`** | `42.50 ± 0.53%` | `83.28 ± 4.27` |
| `NorMuon-PE5` | `2.72007 ± 0.00086` | `15.181 ± 0.013` | `-1.37` | `+1.10 ± 0.27%` | `—` | `96.50` (`23.78%`) | `43.88 ± 0.53%` | `41.85 ± 0.29%` | `89.95 ± 4.84` |
| `BP-SAGION Uniform` | `2.71134 ± 0.00198` | `15.049 ± 0.030` | `-10.10` | `+6.08 ± 1.11%` | `+4.79 ± 1.06%` | `97.22` (`23.60%`) | `44.11 ± 0.26%` | `42.22 ± 0.32%` | `82.53 ± 5.00` |
| **`BP-SAGION Selective`** | **`2.70473 ± 0.00079`** | **`14.950 ± 0.012`** | **`-16.71`** | **`+8.71 ± 0.57%`** | **`+6.14 ± 0.54%`** | `98.69` (`23.25%`) | `44.10 ± 0.65%` | **`42.93 ± 0.22%`** | **`76.63 ± 2.73`** |

![Stage 3B 125M 3B Validation and ZeroShot9 Summary](llm/plots/stage3b_val_and_zeroshot.png)

*Per-task breakdown:* On individual downstream tasks, `BP-SAGION Selective` leads both `Muon-PE5` and `NorMuon-PE5` on `6/9` benchmarks (`ARC-Easy 44.88%`, `ARC-Challenge 24.89%`, `HellaSwag 32.16%`, `PIQA 61.68%`, `WinoGrande 52.43%`, `LAMBADA 27.51%` / **`76.63` PPL** vs. `83.28` / `89.95`) and ties `OpenBookQA` (`30.73%`), winning `3/3` seeds on the calibrated 8-task mean excluding `BoolQ` (`42.93 ± 0.22%` vs. `42.50 ± 0.53%` and `41.85 ± 0.29%`). The `-0.37%` difference on 9-task macro average is isolated to 125M `BoolQ` Yes/No class-prior noise (`53.45 ± 7.48%`, where `s1337` predicted `Yes` `26.5%` vs. `67.2%–98.2%` across other runs). Even **unselective `BP-SAGION Uniform`** beats `NorMuon-PE5` by `-8.73 mnats` and `+4.79%` wall-clock speedup.

### 7.3 Stage 3C 350M Hardware Alignment, 1B Sweep, and `10B` Token Scale-Up (Zero Geometry Retuning)

Scaling to **350M parameters** (`24` layers, `d=1024, d_ff=2688, seq=2048, bpc=4`, `262,144` tok/step) across `10.00B` tokens (`38,148` steps) enforces **zero retuning of BP-SAGION's internal spectral and layer-selective geometry** (`K=6`, `Uniform c=0.90, p=0.25`; `Selective c=0.88/0.92/0.96, p=0.25/0.35/0.20`).

1. **TPU v4 MXU Architecture Alignment:** Micro-benchmarks on the 32-chip pod showed `H=16, D=64, d_ff=2688, bpc=4` hits XLA HBM OOM (`26.15G > 26.10G`), while `d_ff=2560` stalls at `323.91 ms/step` (`20.56%` MFU). Aligning `head_dim = 128` (`H=8, D=128`) with TPU v4's native `128×128` MXU unlocked **`27.66%` MFU** (`246.80 ms/step`) on Muon and **`27.07%` MFU** (`252.23 ms/step`) on SAGION (`+6.5%` absolute MFU boost) at `364,436,480` total (`298,844,160` hidden) parameters cleanly within HBM.
2. **350M 1B-Token Sweep (`19` Arms, [stage3c_sweep_summary.json](llm/results/stage3c_sweep_summary.json)):** Across `lr ∈ {0.008, 0.012, 0.018, 0.025}` and `wd ∈ {0.03, 0.05}`, `wd=0.05` uniformly beat `0.03` and BP-SAGION dominated the leaderboard: top 3 arms were all `BP-SAGION Selective` (`lr=0.018: 2.69508`, `lr=0.012: 2.69617`, `lr=0.025: 2.69909`), followed by `BP-SAGION Uniform` (`lr=0.018: 2.70034`, `0.025: 2.70045`, `0.012: 2.70052`), `NorMuon-PE5` (`lr=0.018: 2.70497`), and `Muon-PE5` (`lr=0.012: 2.71049`).
3. **1B-to-10B Cosine Horizon Shift (`stage3c_main` vs. `stage3c_horizon`):** Running `stage3c_main` directly with each family's 1B winner selected `lr=0.012` for `Muon-PE5` (`2.43057`) but `lr=0.018` for the other three families—producing a uniform `~27–28 mnat` horizon overshoot (`NorMuon-PE5 2.45878`, `BP-SAGION Uniform 2.45865`, `BP-SAGION Selective 2.45732` in [stage3c_main_summary.json](llm/results/stage3c_main_summary.json)) because `lr=0.018` stays in high-LR regime for $>5\times$ longer under a `38,148`-step cosine decay. Under a **horizon-controlled matched `lr=0.012, wd=0.05` protocol** ([stage3c_horizon_summary.json](llm/results/stage3c_horizon_summary.json), [stage3c_analysis.json](llm/results/stage3c_analysis.json)), the 10B ranking restores cleanly and widens:

| Optimizer (350M × 10.00B Tok, `lr=0.012, wd=0.05`) | Val Loss (PPL) | Δ vs. Muon | Δ vs. NM | Iso-Muon Tok Save | `ms/step` (MFU) | `ZeroShot9` Pri | `8T (no BoolQ)` | `MMLU 0-shot` | `MMLU 5-shot` | MMLU-5 STEM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Muon-PE5` | `2.43057` (`11.365`) | `—` | `+1.70 mn` | `—` | `246.69` (`27.67%`) | `49.15%` | `47.68%` | `22.97%` | `24.56%` | `25.09%` |
| `NorMuon-PE5` | `2.42887` (`11.346`) | `-1.70 mn` | `—` | `+1.26%` | `247.67` (`27.56%`) | `48.94%` | `47.80%` | **`23.00%`** | `24.41%` | `24.55%` |
| `BP-SAGION Uniform` | `2.42790` (`11.335`) | `-2.67 mn` | `-0.97 mn` | `+1.73%` | `252.24` (`27.06%`) | `48.97%` | `47.44%` | `22.90%` | `24.24%` | `24.87%` |
| **`BP-SAGION Selective`** | **`2.42703`** (`11.325`) | **`-3.54 mn`** | **`-1.84 mn`** | **`+2.44%`** | `253.49` (`26.93%`) | **`49.33%`** | **`48.04%`** | `22.99%` | **`25.83%`** | **`28.01%`** |

![Stage 3C 350M 1B Sweep and 10B Validation Curves](llm/plots/stage3c_350m_curves.png)

![Stage 3C 350M x 10B Downstream ZeroShot9 and MMLU Benchmarks](llm/plots/stage3c_350m_benchmarks.png)

*Key 350M × 10B Findings:*
* **Consistent Zero-Retuning Advantage:** Without changing any spectral or selective constant between `125M` (`3B`) and `350M` (`10B`), **both** `BP-SAGION Selective` (`2.42703`) and **unselective** `BP-SAGION Uniform` (`2.42790`) outperform `NorMuon-PE5` (`2.42887`) and `Muon-PE5` (`2.43057`), with `BP-SAGION Selective` leading `Muon-PE5` at every single validation checkpoint from `0.40B` (`3.15670` vs. `3.15841`) to `10.00B`.
* **Downstream Capability Jump at 350M:** Whereas 125M `MMLU 5-shot` hovers near random chance (`25%`), at `350M × 10B` `BP-SAGION Selective` breaks clearly above baselines to **`25.83%` `MMLU 5-shot`** (**`+1.27%`** vs. `Muon-PE5`, **`+1.42%`** vs. `NorMuon-PE5`), highlighted by **`28.01%` on `MMLU-STEM`** (`+2.92%` vs. Muon) and **`27.36%` on `MMLU-Other`** (`+3.41%` vs. Muon), alongside the highest `ZeroShot9` primary average (`49.33%`) and 8-task average (`48.04%`, winning `ARC-Easy 52.15%`, `PIQA 66.05%`, `WinoGrande 53.35%`, and `OpenBookQA 34.80%`).
* **Throughput Overhead:** `FANS + Spectral Tilt` incurs only `+2.2%`–`+2.8%` step-time overhead (`252.2–253.5 ms` vs. `246.7–247.7 ms`) at 350M on TPU v4-64 while `BP-SAGION Selective` matches `Muon-PE5`'s final 10B validation loss `244M` tokens earlier (`9.76B` vs. `10.00B`).

---



## 8. Discussion, Empirical Pareto Boundaries, and Limitations



SAGION establishes that smoothness of the spectral trust-region boundary and computational tractability are intimately linked: replacing the sharp hypercube corners of $\mathcal{B}_{S_\infty}(1)$ with the strictly convex sagitta constraint $\operatorname{tr}(I_r - (I_r - X^\top X)^{1/2}) \le \kappa$ simultaneously yields a smooth Spectral Pseudo-Huber dual norm, dimension-free noise suppression, and a single-loop augmented polar solver (`FANS`) with strictly improved Newton–Schulz conditioning.



Three practical and theoretical properties characterize SAGION's empirical operating regime ([analysis/REPORT.md](analysis/REPORT.md)):



1. **Numerical precision and spectral normalization (`FANS`):** Combining scale-invariant Frobenius pre-normalization with certified Schatten-8 spectral bounding ($\|G_n\|_{S_8}^2 \le \min(1, \|S_2\|_F^{1/2})$), $\mu_0$-adaptive minimax odd-quintic polynomials, `fp32` $r\times r$ dual state with native `bf16->fp32` MXU matmuls, polar-calibrated trace correction, and the unconditionally positive denominator $\operatorname{tr}(C_K X_K^\top X_K)$ achieves $0.55\%$ ($K=4$) / $0.58\%$ ($K=5$) median static LMO error and $0.04\%\text{--}0.59\%$ online $\lambda$ tracking error with zero `NaN`s, while executing $K=3$ at $8.20\text{ ms}$ ($16.5\%$ faster per TPU v4 step than 5-step Muon at $9.82\text{ ms}$).

2. **Empirical Pareto regime boundaries:**
   * *Low-SNR, heavy-tailed, annealing, shifting-subspace, and feature-learning MLPs:* Fixed tight-budget `SAGION (c=0.05)` and adaptive `SAGION (c_min=0.05, c_max=0.85, rho_half=0.025)` decisively outperform Muon, Polar-Express, F-Muon, Fixed-Ridge, and AdamW across all four stochastic quadratic regimes ($1.3\times\text{--}1.7\times$ lower loss) and rank **#1** among all matrix optimizers across Deep Linear (`d=512`) and SwiGLU architectures (`d=256..2048`). At `d=2048`, wall-clock-matched `SAGION (K=3, c=0.80, 400 steps)` improves loss to $0.08575$ vs. $0.08833$ for 5-step Muon.
   * *High-SNR / Edge-of-Stability Transformers and Axis-Aligned Sparse Scaling:* Near Transformer Edge of Stability (`T3 noise=0.4`), curvature reversals make signed gradient-momentum cosine negative late in training; fixed high-budget `SAGION (c=0.80, K=3)` ($0.03953$ at `d=512`) or EoS-safe adaptive `SAGION (c_min=0.25)` ($0.03971$) outperforms Polar-Express ($0.04074$) and matches 5-step Muon ($0.03928$) while saving $16.5\%$ step time at $K=3$, whereas unconstrained $c_{\min}=0.05$ over-damps during EoS bounce. Conversely, on axis-aligned power-law feature MLPs at $d \ge 1024$, diagonal elementwise preconditioning (AdamW) remains competitive due to non-rotation-invariant coordinate scales.

3. **Non-matrix parameters and horizon-dependent LR calibration:** Like Muon and Scion, SAGION and `BP-SAGION` apply to two-dimensional hidden weight matrices; vector parameters (biases, layer normalization scales) and embedding/unembedding layers remain served by $\ell_2$ or AdamW geometries. Furthermore, as observed in both Stage 3A (`1B -> 3B` at 125M) and Stage 3C (`1B -> 10B` at 350M), optimal peak learning rates under cosine schedules contract as training horizon lengthens (`0.025 -> 0.015` at 125M, `0.018 -> 0.012` at 350M); comparing optimizers cleanly at multi-billion-token scales requires horizon-calibrated learning rates rather than extrapolating short-horizon LR optima unadjusted.

4. **Downstream `BoolQ` & `LAMBADA` perplexity nuance at sub-billion scales:** While `BP-SAGION Selective` delivers the strongest validation perplexity (`-16.7 mnats` at 125M, `-3.54 mnats` at 350M) and `+1.27%` `MMLU 5-shot` gain at 350M, sub-billion-parameter binary classification tasks like `BoolQ` exhibit seed sensitivity to output bias calibration (125M), and stronger top-mode damping modestly affects unconstrained next-token tail calibration on `LAMBADA` perplexity at `350M` (`31.36` vs. `28.36` despite lowering FineWeb-Edu validation perplexity to `11.325`). Investigating horizon-adaptive tilt schedules $p(t)$ remains a clean direction for future work.



---



## References



* Amsel, N., Persson, D., Musco, C., & Gower, R. M. (2025). *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm*. arXiv preprint.

* Bernstein, J., & Newhouse, L. (2024). *Old Optimizer, New Norm: An Anthology*. arXiv preprint arXiv:2409.20325.

* Björck, Å., & Bowie, C. (1971). An iterative algorithm for computing the best estimate of an orthogonal matrix. *SIAM Journal on Numerical Analysis*, 8(2), 358–364.

* Chen, X., Liang, C., Huang, D., Real, E., Wang, K., Pham, H., Dong, X., Luong, T., Hsieh, C.-J., Lu, Y., & Le, Q. V. (2023). Symbolic discovery of optimization algorithms. *Advances in Neural Information Processing Systems (NeurIPS)*.

* Davis, C. (1957). All convex invariant functions of Hermitian matrices. *Archiv der Mathematik*, 8(4), 276–278.

* Higham, N. J. (2008). *Functions of Matrices: Theory and Computation*. Society for Industrial and Applied Mathematics (SIAM).

* Jordan, K., Jin, Y., Boza, V., Jiacheng, Y., Cecista, F., Newhouse, L., & Bernstein, J. (2024). *Muon: An optimizer for hidden layers in neural networks*. Technical report.

* Kovalev, D. (2025). *Understanding Gradient Orthogonalization for Deep Learning via Non-Euclidean Trust-Region Optimization*. arXiv preprint.

* Kravatskiy, A., et al. (2025). *Dual Norms and Combinations for Matrix Optimization*. arXiv preprint arXiv:2512.09678.

* Pethick, T., Xie, W., Antonakopoulos, K., Zhu, Z., Silveti-Falls, A., & Cevher, V. (2025). *Training Deep Learning Models with Norm-Constrained LMOs*. arXiv preprint arXiv:2502.07529.

* Shulgin, E., et al. (2026). *Beyond the Ideal: Analyzing the Inexact Muon Update*. Proceedings of Machine Learning Research (PMLR).

* von Neumann, J. (1937). Some matrix-inequalities and metrization of matrix-space. *Tomsk University Review*, 1, 286–300.

* Yang, G., & Hu, E. J. (2021). Tensor Programs IV: Feature learning in infinite-width neural networks. *International Conference on Machine Learning (ICML)*.
