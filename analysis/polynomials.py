"""Odd degree-5 polynomial schedules for Newton-Schulz and Polar Express / FANS."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.optimize import minimize


# Exact quintic Newton-Schulz: q(u) = (15/8) u - (5/4) u^3 + (3/8) u^5
EXACT_QUINTIC = (15.0 / 8.0, -5.0 / 4.0, 3.0 / 8.0)

# Jordan et al. (2024) tuned Muon 5-step coefficients (repeated 5 times)
JORDAN_MUON_5 = (3.4445, -4.7750, 2.0315)

# Published Polar Express 5-step coefficients from Amsel et al. (2025) Table / code
# Note: we also provide an exact minimax optimizer below to generate schedules for any [l0, 1] and K.
POLAR_EXPRESS_5_OFFICIAL = [
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
]


def eval_odd_quintic(x: np.ndarray | float, coeffs: tuple[float, float, float]) -> np.ndarray | float:
    a, b, c = coeffs
    x2 = x * x
    return x * (a + x2 * (b + c * x2))


def eval_schedule(x: np.ndarray | float, schedule: Sequence[tuple[float, float, float]]) -> np.ndarray | float:
    y = x
    for coeffs in schedule:
        y = eval_odd_quintic(y, coeffs)
    return y


def _optimal_single_step_quintic(l: float, u: float, cushion: float = 0.0) -> tuple[tuple[float, float, float], float, float]:
    """
    Find odd degree-5 polynomial p(x) = a x + b x^3 + c x^5 minimizing max_{x in [l, u]} |p(x) - 1|.
    Uses dense minimax / Chebyshev-seeded minimax optimization via scipy.optimize.minimize (Nelder-Mead / Powell)
    after exact analytical/remez initialization.
    In Amsel et al. (2025) Algorithm 1 (Polar Express), for an odd cubic/quintic on [l, u]:
    the equioscillation points have alternating errors +-E at endpoints and interior extrema.
    We solve directly with exact Remez exchange for odd degree-5 polynomial approximating 1 on [l, u]!
    """
    # Remez exchange for span{x, x^3, x^5} approximating f(x)=1 on [l, u].
    # 3 basis functions => 4 alternation nodes: l = x0 < x1 < x2 < x3 = u.
    nodes = np.linspace(l, u, 4)
    # Use cosine spacing for interior nodes
    nodes[1] = l + 0.25 * (u - l)
    nodes[2] = l + 0.75 * (u - l)

    grid = np.unique(np.concatenate([
        np.geomspace(max(l, 1e-12), u, 2000),
        np.linspace(l, u, 2000),
    ]))

    a, b, c = 1.0, 0.0, 0.0
    E = 0.0
    for _ in range(40):
        # Solve A [a, b, c, E]^T = [1, 1, 1, 1]^T
        # where p(x_j) + (-1)^j E = 1
        A = np.column_stack([nodes, nodes**3, nodes**5, np.array([1.0, -1.0, 1.0, -1.0])])
        rhs = np.ones(4)
        sol = np.linalg.solve(A, rhs)
        a, b, c, E = float(sol[0]), float(sol[1]), float(sol[2]), abs(float(sol[3]))

        # Find critical points of p(x) in (l, u): p'(x) = a + 3 b x^2 + 5 c x^4 = 0
        # Solve quadratic in z = x^2: 5 c z^2 + 3 b z + a = 0
        cand = [l, u]
        if abs(c) > 1e-18:
            disc = (3.0 * b) ** 2 - 4.0 * (5.0 * c) * a
            if disc >= 0.0:
                sqrt_d = math.sqrt(disc)
                for z in [(-3.0 * b - sqrt_d) / (10.0 * c), (-3.0 * b + sqrt_d) / (10.0 * c)]:
                    if z > 0.0:
                        xv = math.sqrt(z)
                        if l < xv < u:
                            cand.append(xv)
        elif abs(b) > 1e-18:
            z = -a / (3.0 * b)
            if z > 0.0:
                xv = math.sqrt(z)
                if l < xv < u:
                    cand.append(xv)

        # Evaluate error on candidates + grid
        vals = a * grid + b * (grid**3) + c * (grid**5)
        errs = np.abs(vals - 1.0)
        max_err = float(np.max(errs))
        if max_err <= E * (1.0 + 1e-12) + 1e-14:
            break

        # Update nodes using local extrema from cand sorted
        cand_arr = np.array(sorted(cand))
        if len(cand_arr) == 4:
            new_nodes = cand_arr
        else:
            # Fallback: pick 4 alternation extrema from grid
            s_errs = vals - 1.0
            signs = np.sign(s_errs)
            # Pick endpoints and max opposite-sign interior peaks
            idx_max_neg = int(np.argmin(s_errs))
            idx_max_pos = int(np.argmax(s_errs))
            new_nodes = np.unique([l, grid[idx_max_neg], grid[idx_max_pos], u])
            if len(new_nodes) < 4:
                new_nodes = np.linspace(l, u, 4)
        if np.max(np.abs(new_nodes - nodes)) < 1e-12:
            nodes = new_nodes
            break
        nodes = new_nodes

    # Compute exact image interval of [l, u] under p(x)
    crit = [l, u]
    if abs(c) > 1e-18:
        disc = (3.0 * b) ** 2 - 4.0 * (5.0 * c) * a
        if disc >= 0.0:
            sqrt_d = math.sqrt(disc)
            for z in [(-3.0 * b - sqrt_d) / (10.0 * c), (-3.0 * b + sqrt_d) / (10.0 * c)]:
                if z > 0.0:
                    xv = math.sqrt(z)
                    if l < xv < u:
                        crit.append(xv)
    crit_vals = [float(eval_odd_quintic(x, (a, b, c))) for x in crit]
    p_min = min(crit_vals)
    p_max = max(crit_vals)

    # Apply safety factor if requested (Polar Express uses cushion/safety 1/1.01 etc.)
    if cushion > 0.0:
        scale = 1.0 / (1.0 + cushion)
        a, b, c = a * scale, b * scale, c * scale
        p_min *= scale
        p_max *= scale

    return (a, b, c), p_min, p_max


def compute_minimax_schedule(
    l0: float,
    K: int,
    u0: float = 1.0,
    safety_factor: float = 1.0 / 1.01,
    damping_end: bool = True,
) -> list[tuple[float, float, float]]:
    """
    Compute K-step Polar-Express-style greedy minimax odd-quintic schedule on [l0, u0].
    Note: at step k, [l_k, u_k] is mapped to [1 - E_k, 1 + E_k]; if safety_factor < 1
    is applied on early steps (to prevent bf16 overshoot), we track exact bounds.
    """
    l, u = float(l0), float(u0)
    schedule: list[tuple[float, float, float]] = []
    for k in range(K):
        # First compute exact minimax on [l, u]
        (a, b, c), p_min, p_max = _optimal_single_step_quintic(l, u, cushion=0.0)
        # Apply safety divisor only if u - l is non-trivial and (not final step or damping_end)
        if safety_factor < 1.0 and (k < K - 1 or damping_end):
            # In Polar Express (Amsel et al. 2025), x is divided by safety factor at step k
            # OR polynomial output is scaled by safety_factor so p_max <= 1 + eps instead of overflowing bf16
            # Scaling polynomial output by s keeps u_next <= 1 when p_max <= 1/s; equivalently rescale input:
            # Wait: scaling output by sf maps [p_min, p_max] -> [sf*p_min, sf*p_max].
            sf = safety_factor
            # Only apply safety if p_max > 1.0 + 1e-4
            if p_max > 1.0 + 1e-4:
                a, b, c = a * sf, b * sf, c * sf
                p_min *= sf
                p_max *= sf
        schedule.append((a, b, c))
        l, u = max(1e-12, p_min), p_max
    return schedule


def verify_schedule_error(schedule: Sequence[tuple[float, float, float]], l0: float, u0: float = 1.0) -> dict[str, float]:
    grid = np.unique(np.concatenate([np.geomspace(max(l0, 1e-12), u0, 5000), np.linspace(l0, u0, 5000)]))
    y = eval_schedule(grid, schedule)
    err = np.abs(y - 1.0)
    return {
        "l0": float(l0),
        "u0": float(u0),
        "max_abs_err": float(np.max(err)),
        "min_val": float(np.min(y)),
        "max_val": float(np.max(y)),
        "val_at_l0": float(eval_schedule(l0, schedule)),
        "val_at_u0": float(eval_schedule(u0, schedule)),
    }


if __name__ == "__main__":
    print("Verifying official Polar Express 5-step on [1e-3, 1.0]:", verify_schedule_error(POLAR_EXPRESS_5_OFFICIAL, 1e-3, 1.0))
    for l0 in [1e-3, 1e-2, 0.03, 0.05, 0.1, 0.2]:
        for K in [3, 4, 5]:
            sched = compute_minimax_schedule(l0, K, 1.0, safety_factor=0.99, damping_end=False)
            stats = verify_schedule_error(sched, l0, 1.0)
            print(f"Minimax l0={l0:.3g}, K={K}: max_err={stats['max_abs_err']:.3e}, range=[{stats['min_val']:.4f}, {stats['max_val']:.4f}]")
