"""Realistic neural-network gradient and Hessian spectrum generators."""

from __future__ import annotations

import numpy as np


def random_orthonormal(rng: np.random.Generator, m: int, k: int) -> np.ndarray:
    """Generate m x k matrix with orthonormal columns via QR."""
    A = rng.standard_normal((m, k))
    Q, _ = np.linalg.qr(A, mode="reduced")
    return Q


def make_matrix_from_spectrum(
    rng: np.random.Generator,
    m: int,
    n: int,
    sigma: np.ndarray,
) -> np.ndarray:
    r = min(m, n)
    assert len(sigma) == r
    U = random_orthonormal(rng, m, r)
    V = random_orthonormal(rng, n, r)
    return (U * sigma[None, :]) @ V.T


def generate_spectrum(
    kind: str,
    r: int,
    rng: np.random.Generator,
    gamma: float = 1.0,
    spike_rank: int = 16,
    spike_scale: float = 1.0,
    noise_std: float = 0.05,
    cond: float = 1e3,
    low_rank: int = 8,
) -> np.ndarray:
    idx = np.arange(1, r + 1, dtype=np.float64)
    if kind == "power_law":
        # Clean power law sigma_i = i^{-gamma}
        return idx ** (-gamma)
    if kind == "power_law_noisy":
        # Power-law signal + isotropic Marchenko-Pastur-like bulk tail
        sig = idx ** (-gamma)
        # Add bulk singular noise floor
        noise = noise_std * (1.0 + 0.1 * rng.standard_normal(r))
        noise = np.clip(noise, 1e-8, None)
        return np.sort(np.sqrt(sig**2 + noise**2))[::-1]
    if kind == "spiked":
        s = np.full(r, noise_std, dtype=np.float64)
        k_sp = min(spike_rank, r)
        s[:k_sp] = spike_scale * np.linspace(1.0, 0.5, k_sp)
        return s
    if kind == "two_scale_outlier":
        # Bulk + outlier spectrum typical of Transformer Hessians/gradients
        s = noise_std * np.exp(-np.linspace(0, 2.0, r))
        k_sp = min(spike_rank, r)
        s[:k_sp] = spike_scale * (np.arange(1, k_sp + 1) ** (-0.5))
        return np.sort(s)[::-1]
    if kind == "flat":
        return np.ones(r, dtype=np.float64)
    if kind == "ill_cond_exp":
        return np.geomspace(1.0, 1.0 / cond, r)
    if kind == "low_rank":
        s = np.zeros(r, dtype=np.float64)
        s[:low_rank] = np.linspace(1.0, 0.2, low_rank)
        return s
    if kind == "rank1":
        s = np.zeros(r, dtype=np.float64)
        s[0] = 1.0
        return s
    raise ValueError(f"Unknown spectrum kind: {kind}")


def sample_noisy_matrix(
    rng: np.random.Generator,
    G_true: np.ndarray,
    noise_scale: float,
    heavy_tailed: bool = False,
    df: float = 3.0,
) -> np.ndarray:
    m, n = G_true.shape
    if noise_scale <= 0.0:
        return G_true.copy()
    if not heavy_tailed:
        Z = rng.standard_normal((m, n))
    else:
        # Student-t heavy-tailed mini-batch noise normalized to unit per-entry variance
        Z = rng.standard_t(df, size=(m, n))
        if df > 2.0:
            Z = Z / np.sqrt(df / (df - 2.0))
    return G_true + (noise_scale / np.sqrt(max(m, n))) * Z
