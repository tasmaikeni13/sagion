# SAGION: Band-Pass Spectral Optimization via the Sagitta Norm and Augmented Polar Oracles

[![Lean 4 Verification](https://img.shields.io/badge/Lean%204-Zero%20sorry%20(16%20theorems)-blue)](formal/THEOREM_MAP.md)
[![Paper](https://img.shields.io/badge/Paper-PDF-red)](paper/main.pdf)
[![Tests](https://img.shields.io/badge/Tests-30%20passed-brightgreen)](tests/test_optimizers.py)

**Author:** Tasmai Keni (`tasmaikeni@gmail.com`)  
**Resources:** [Paper (PDF)](paper/main.pdf) · [LaTeX Source](paper/main.tex) · [Markdown Manuscript](sagion.md) · [Lean 4 Theorem Map](formal/THEOREM_MAP.md) · [Numerical & Kernel Benchmarks](analysis/REPORT.md)

---

## Overview

Linear Minimization Oracle (LMO) optimizers such as **Muon** orthogonalize matrix momentum updates ($UV^\top$), projecting all singular values to unit amplitude. During Transformer pretraining, flat spectral orthogonalization encounters two competing geometric failures at opposite ends of the spectrum:

1. **Bottom-tail noise amplification:** Lifting tiny singular modes ($\sigma_i \ll \sigma_1$) to magnitude $1$ injects isotropic gradient noise and creates jump discontinuities at zero.
2. **Top-mode curvature spikes:** Hessian-vector product measurements across 125M LLaMA models show that the top four singular modes carry **$53\times\text{--}221\times$ higher curvature per mode** than mid-band modes (and up to $10^4\times$ higher than the noise tail). Flat orthogonalization over-steps these directions, triggering Edge-of-Stability oscillations.

**SAGION** (*Band-Pass Spectral Optimizer*) resolves both extremes simultaneously in a scale-invariant, matrix-free update:

| Method | Spectral Filter | Bottom Tail ($\sigma_i \to 0$) | Top Modes ($\sigma_i \approx \sigma_1$) | Transformer Adaptation | Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muon-PE5`** | Flat sign ($\mathbf{1}_{\sigma_i > 0}$) | $1$ (flat) | $1$ (flat) | Uniform | Standard spectral baseline |
| **`NorMuon-PE5`** | Flat sign + neuron row $\ell_2$ norm | $1$ (flat) | $1$ (flat) | Post-polar row norm | Normalized spectral baseline |
| **`Sagitta-LMO`** | $\frac{\sigma_i}{\sqrt{(\lambda^*)^2 + \sigma_i^2}}$ (`FANS`) | $0$ (smooth) | $1$ (monotone ceiling) | Uniform | Monotone trust-region ablation |
| **`SAGION`** | $\frac{\sigma_i}{\sqrt{(\lambda^*)^2 + \sigma_i^2}}(\hat{\sigma}_i + \delta)^{-p}$ | **$0$ (smooth)** | **Damped $\propto (\hat{\sigma}_i + \delta)^{-p}$** | Uniform (`c=0.90, p=0.25`) | **Core Band-Pass optimizer** |
| **`SAGION+`** | Role-selective Band-Pass + MLP row norm | **$0$ (smooth)** | **Role-damped** | Attention (`Q/K/V/O`) vs. MLP | **Transformer configuration** |

<p align="center">
  <img src="paper/figures/fig1_spectral_transfer.png" alt="SAGION Band-Pass Spectral Transfer and Geometry" width="95%">
</p>

### Key Technical Ideas
- **Sagitta Spectral Ball & Duality:** Using the circular-segment potential $\phi(s) = 1 - \sqrt{1 - s^2}$, the unit ball $\mathcal{B}_\kappa = \{X : \|X\|_{\mathrm{op}} \le 1,\ \sum_i \phi(\sigma_i(X)) \le \kappa\}$ defines a unitarily invariant norm whose dual is the **Spectral Pseudo-Huber Norm** and whose exact LMO (`Sagitta-LMO`) equals the augmented polar block $\mathrm{polar}([G;\; \lambda^* I_r])_{\mathrm{top}}$.
- **FANS (Factored Augmented Newton--Schulz):** Computes `Sagitta-LMO` matrix-free using a zero-extra-matmul **Schatten-8 spectral envelope**, $\mu_0$-adaptive minimax quintic polynomials, an unconditionally non-negative trace denominator $\mathrm{tr}(C_K X_K^\top X_K) \ge 0$, and quadratic **log-Newton** dual-multiplier updates ($|g''(\theta)/g'(\theta)| \le 2$).
- **Breaking the Monotonicity Ceiling:** By von Neumann's trace inequality, every static unitarily invariant LMO is monotonically non-decreasing in singular values ($s_1^* \ge \dots \ge s_r^*$), capping Muon as the flattest boundary. `SAGION` composes FANS tail regularization with a symmetrized linear-$\sigma$ inverse-root spectral tilt $(\widehat{B} + \delta I_r)^{-p}$ normalized via a **Schatten-4 envelope**, creating a unimodal band-pass response with **$2.5\times\text{--}3.5\times$ non-additive synergy** over isolated tail or top filtering.

---

## Headline Empirical Results (32-Chip TPU v4-64, FineWeb-Edu)

All experiments enforce strict parameter initialization parity, identical deterministic data streams, matched global batch sizes ($262{,}144$ tokens/step, sequence length $2048$), Pre-RMSNorm + per-head QK-Norm ($D=128$) + RoPE + SwiGLU LLaMA architectures in `bfloat16`/`float32`, and downstream evaluation cross-checked against HuggingFace `float32` `lm-evaluation-harness` (`100.0%` greedy token agreement over 540 requests).

<p align="center">
  <img src="paper/figures/fig4_125m_3b_trajectories.png" alt="125M x 3B Multi-Seed Training Curves" width="95%">
</p>

### 125M LLaMA on 3.004B Tokens (3 Paired Seeds: `{42, 1337, 2026}`, Calibrated `lr=0.015, wd=0.05`)

| Optimizer | Val Loss ($\downarrow$) | Val PPL ($\downarrow$) | $\Delta$ vs. Muon (mnats) | Token Savings vs. Muon | True TPU Wall-Clock Savings vs. Muon / NorMuon | ms/step (MFU) | `ZeroShot9` | 8-Task Avg (no `BoolQ`) | `LAMBADA` PPL ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Muon-PE5` | $2.72144 \pm 0.00119$ | $15.202 \pm 0.018$ | $0.00$ | --- | --- | $95.15$ ($24.12\%$) | **$44.47 \pm 0.56\%$** | $42.50 \pm 0.53\%$ | $83.28 \pm 4.27$ |
| `NorMuon-PE5` | $2.72007 \pm 0.00086$ | $15.181 \pm 0.013$ | $-1.37$ | $+1.10 \pm 0.27\%$ | $-0.30\%$ / --- | $96.50$ ($23.78\%$) | $43.88 \pm 0.53\%$ | $41.85 \pm 0.29\%$ | $89.95 \pm 4.84$ |
| **`SAGION`** | $2.71134 \pm 0.00198$ | $15.049 \pm 0.030$ | $-10.10$ | $+6.08 \pm 1.11\%$ | $+4.04\%$ / $+4.79\%$ | $97.22$ ($23.60\%$) | $44.11 \pm 0.26\%$ | $42.22 \pm 0.32\%$ | $82.53 \pm 5.00$ |
| **`SAGION+`** | **$2.70473 \pm 0.00079$** | **$14.950 \pm 0.012$** | **$-16.71$** | **$+8.71 \pm 0.57\%$** | **$+5.32\%$ / $+6.14\%$** | $98.69$ ($23.25\%$) | $44.10 \pm 0.65\%$ | **$42.93 \pm 0.22\%$** | **$76.63 \pm 2.73$** |

*Note: `ZeroShot9` on 125M reflects single-seed binary `Yes/No` calibration variance on `BoolQ` for `SAGION+` seed 1337 (`45.66%` vs. `60.58%` on seed 2026); on the 8 calibrated tasks excluding `BoolQ`, `SAGION+` wins `3/3` paired seeds.*

### 350M Scale-Up on 10.000B Tokens (Horizon-Controlled `lr=0.012, wd=0.05`, Zero Retuning)

| Optimizer | Val Loss (PPL) | $\Delta$ vs. Muon (mn) | $\Delta$ vs. NM (mn) | Token Savings vs. Muon | Wall-Clock Savings vs. Muon | ms/step (MFU) | `ZeroShot9` | 8-Task Avg | `MMLU` 5-shot | `MMLU-STEM` 5-shot |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Muon-PE5` | $2.43057$ ($11.365$) | $0.00$ | $+1.70$ | --- | --- | $246.69$ ($27.67\%$) | $49.15\%$ | $47.68\%$ | $24.56\%$ | $25.09\%$ |
| `NorMuon-PE5` | $2.42887$ ($11.346$) | $-1.70$ | $0.00$ | $+1.26\%$ | $+0.87\%$ | $247.67$ ($27.56\%$) | $48.94\%$ | $47.80\%$ | $24.41\%$ | $24.55\%$ |
| **`SAGION`** | $2.42790$ ($11.335$) | $-2.67$ | $-0.97$ | $+1.73\%$ | $-0.48\%$ | $252.24$ ($27.06\%$) | $48.97\%$ | $47.44\%$ | $24.24\%$ | $24.87\%$ |
| **`SAGION+`** | **$2.42703$ ($11.325$)** | **$-3.54$** | **$-1.84$** | **$+2.44\%$** | $-0.25\%$ | $253.49$ ($26.93\%$) | **$49.33\%$** | **$48.04\%$** | **$25.83\%$** | **$28.01\%$** |

---

## Quickstart (JAX)

### Single-Matrix API

```python
import jax
import jax.numpy as jnp
from llm import SAGION, SAGIONPlus, init_sagion_state, sagion_update

cfg = SAGION(lr=0.015, wd=0.05)       # or SAGIONPlus(lr=0.015, wd=0.05) for Transformer role geometry
W = jax.random.normal(jax.random.PRNGKey(0), (512, 256), dtype=jnp.float32) * 0.02
state = init_sagion_state(W.shape, cfg)

G = jax.random.normal(jax.random.PRNGKey(1), W.shape, dtype=jnp.float32)
W_next, state, diag = jax.jit(sagion_update, static_argnames=("cfg",))(
    W, G, state, lr=0.015, cfg=cfg, mup_scale=1.0, role_id=4
)
```

### Distributed TPU Training CLI

```bash
# Select optimizer preset directly via --optimizer
python -m llm.train --optimizer sagion  --lr 0.015 --wd 0.05 --total-steps 11460
python -m llm.train --optimizer sagion+ --lr 0.015 --wd 0.05 --total-steps 11460
python -m llm.train --optimizer sagitta-lmo --lr 0.015 --wd 0.05 --total-steps 11460
```

### Verification Tests & Lean 4 Formalization

```bash
# Run JAX unit & JIT tests (CPU/TPU)
pytest -v tests/test_optimizers.py

# Verify all 16 Lean 4 theorems, propositions, and lemmas cleanly (zero sorry/admit/custom axioms)
cd formal && lake build Formal
```

---

## Repository Structure

```text
sagion/
├── llm/                    # Distributed JAX/XLA optimizer, LLaMA-TPU training, evaluation & plotting scripts
│   ├── optimizers.py       # SAGION, SAGION+, SagittaLMO, MuonPE5, NorMuonPE5 & FANS JAX implementation
│   ├── model.py            # 125M / 350M LLaMA with Pre-RMSNorm, QK-Norm, RoPE, SwiGLU & SplashAttention
│   ├── train.py            # ZeRO-1 sharded TPU training loop and CLI runner
│   ├── eval_tasks_lm.py    # HuggingFace-verified lm-evaluation-harness runner
│   └── results/            # Raw JSON / JSONL training & downstream evaluation logs
├── analysis/               # NumPy/JAX numerical checks, quadratic benchmarks & TPU microbenchmarks
│   ├── fans_v1.py          # Core FANS & dual-multiplier solvers
│   ├── REPORT.md           # Empirical accuracy, stability & TPU kernel latency report
│   └── results/            # Saved numerical & synthetic benchmark JSON outputs
├── formal/                 # Lean 4 (v4.36.0) + Mathlib formalization (zero sorry)
│   ├── Formal/             # 9 machine-checked modules covering all 16 theorems, 3 propositions & 1 lemma
│   └── THEOREM_MAP.md      # Exact paper-to-Lean declaration table
├── paper/                  # Publication LaTeX manuscript & 300 DPI figures generated strictly from saved logs
│   ├── main.pdf            # Compiled paper (15 pages, two-column)
│   ├── main.tex            # LaTeX source
│   ├── references.bib      # Bibliography
│   ├── generate_figures.py # Reproducible 300 DPI figure generator from raw JSON/JSONL logs
│   └── figures/            # Six publication PNG figures
├── tests/                  # Pytest suite verifying presets, JIT compilation, role geometry & padding slots
├── sagion.md               # Markdown companion to the paper
└── README.md
```

---

## Citation

If you build upon SAGION, please cite:

```bibtex
@misc{keni2026sagion,
  author       = {Tasmai Keni},
  title        = {{SAGION}: Band-Pass Spectral Optimization via the Sagitta Norm and Augmented Polar Oracles},
  year         = {2026},
  howpublished = {\url{https://github.com/tasmaikeni13/sagion}},
  note         = {Email: tasmaikeni@gmail.com}
}
```

## Acknowledgments

This research was supported with Cloud TPUs provided by **Google's TPU Research Cloud (TRC)**. I gratefully thank the Google TRC team for providing the Cloud TPU v4-64 compute resources that made all numerical microbenchmarks, curvature diagnostics, multi-seed 125M studies, and 350M 10B-token pretraining runs possible.
