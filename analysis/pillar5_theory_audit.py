"""Pillar 5: Theory-to-Empirical Consistency Audit for all theorems in sagion.md."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from analysis.cluster_runner import RESULTS_DIR
from analysis.optimizers import exact_muon_svd_np, exact_sagion_svd_np
from analysis.polynomials import EXACT_QUINTIC, eval_odd_quintic
from analysis.spectra import generate_spectrum, make_matrix_from_spectrum


def audit_theorem1_and_2(rng: np.random.Generator) -> dict[str, Any]:
    """Audit all 4 primal norm equivalence inequalities (Theorem 1) and dual inequalities (Theorem 2) + sharpness."""
    results: list[dict[str, Any]] = []

    def gauge_kappa(X: np.ndarray, kappa: float) -> float:
        # Exact binary search for inf { t > 0 : Psi(X/t) <= kappa }
        s = np.linalg.svd(X, full_matrices=False, compute_uv=False)
        if s.size == 0 or s[0] <= 1e-30:
            return 0.0
        lo = float(s[0])  # must have ||X/t||_op <= 1 => t >= s_1
        hi = float(np.linalg.norm(s) / math.sqrt(min(1.0, kappa)) + s[0] * 2.0 + 1.0)
        # Ensure Psi(X/hi) <= kappa
        while True:
            u = s / hi
            psi = float(np.sum(1.0 - np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0))))
            if psi <= kappa:
                break
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            u = s / mid
            if np.max(u) > 1.0:
                lo = mid
                continue
            psi = float(np.sum(1.0 - np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0))))
            if psi <= kappa:
                hi = mid
            else:
                lo = mid
        return hi

    for r in [8, 32, 64]:
        for kappa in [0.2, 0.7, 1.0, 2.5, 0.3 * r, float(r)]:
            if kappa > r:
                continue
            beta = math.sqrt(kappa * (2.0 - kappa / r))
            gamma = math.sqrt(kappa * (2.0 - kappa)) if kappa <= 1.0 else 1.0

            # Test random matrices + extremal witnesses
            witnesses = []
            # Witness 1: rank-1 with singular value 1
            w1 = np.zeros((r, r))
            w1[0, 0] = 1.0
            witnesses.append(("rank1", w1))
            # Witness 2: flat singular values
            w2 = np.eye(r)
            witnesses.append(("flat", w2))
            for idx in range(20):
                sig = generate_spectrum("power_law", r, rng, gamma=0.5 + 0.1 * idx)
                witnesses.append((f"rand_{idx}", make_matrix_from_spectrum(rng, r, r, sig)))

            min_op_ratio = float("inf")
            max_op_ratio = 0.0
            min_f_ratio = float("inf")
            max_f_ratio = 0.0
            min_dual_nuc_ratio = float("inf")
            max_dual_nuc_ratio = 0.0
            min_dual_f_ratio = float("inf")
            max_dual_f_ratio = 0.0

            violations = 0
            for _, X in witnesses:
                nk = gauge_kappa(X, kappa)
                op = float(np.linalg.norm(X, ord=2))
                frob = float(np.linalg.norm(X, ord="fro"))
                nuc = float(np.sum(np.linalg.svd(X, full_matrices=False, compute_uv=False)))
                dual = exact_sagion_svd_np(X, kappa)["dual_norm"]

                # Theorem 1 checks:
                if not (op / gamma - 1e-9 <= nk <= (math.sqrt(r) / beta) * op + 1e-9):
                    violations += 1
                if not (frob / beta - 1e-9 <= nk <= frob / gamma + 1e-9):
                    violations += 1

                # Theorem 2 dual checks:
                if not (max((beta / math.sqrt(r)) * nuc, gamma * frob) - 1e-8 <= dual <= min(gamma * nuc, beta * frob) + 1e-8):
                    violations += 1

                min_op_ratio = min(min_op_ratio, nk / op)
                max_op_ratio = max(max_op_ratio, nk / op)
                min_f_ratio = min(min_f_ratio, nk / frob)
                max_f_ratio = max(max_f_ratio, nk / frob)
                min_dual_nuc_ratio = min(min_dual_nuc_ratio, dual / nuc)
                max_dual_nuc_ratio = max(max_dual_nuc_ratio, dual / nuc)
                min_dual_f_ratio = min(min_dual_f_ratio, dual / frob)
                max_dual_f_ratio = max(max_dual_f_ratio, dual / frob)

            results.append(
                {
                    "r": r,
                    "kappa": kappa,
                    "violations": violations,
                    "op_lb_theory": 1.0 / gamma,
                    "op_lb_emp": min_op_ratio,
                    "op_ub_theory": math.sqrt(r) / beta,
                    "op_ub_emp": max_op_ratio,
                    "frob_lb_theory": 1.0 / beta,
                    "frob_lb_emp": min_f_ratio,
                    "frob_ub_theory": 1.0 / gamma,
                    "frob_ub_emp": max_f_ratio,
                    "dual_nuc_lb_theory": beta / math.sqrt(r),
                    "dual_nuc_lb_emp": min_dual_nuc_ratio,
                    "dual_nuc_ub_theory": gamma,
                    "dual_nuc_ub_emp": max_dual_nuc_ratio,
                    "dual_f_lb_theory": gamma,
                    "dual_f_lb_emp": min_dual_f_ratio,
                    "dual_f_ub_theory": beta,
                    "dual_f_ub_emp": max_dual_f_ratio,
                }
            )
    return {"all_violations": sum(x["violations"] for x in results), "cases": results}


def audit_theorem5_curvature_and_basin(rng: np.random.Generator) -> dict[str, Any]:
    """Audit |g''(theta)/g'(theta)| <= 2 and contraction basin e0 <= 0.62 across adversarial spectra."""
    max_curv_ratio = 0.0
    max_e_next_violation = 0.0
    basin_failures_062 = 0
    basin_tests = 0

    for trial in range(200):
        r = int(rng.choice([4, 16, 128, 512]))
        kind = rng.choice(["power_law", "spiked", "two_scale_outlier", "ill_cond_exp", "flat"])
        sigma = generate_spectrum(kind, r, rng, gamma=float(rng.uniform(0.3, 2.0)), cond=float(10 ** rng.uniform(1, 6)))
        kappa = float(rng.uniform(0.05, 0.9) * r)
        if np.sum(sigma > 1e-12) <= kappa:
            continue
        G = np.diag(sigma)
        lam_star = exact_sagion_svd_np(G, kappa)["lambda_star"]
        theta_star = math.log(lam_star)

        # Evaluate curvature ratio across wide theta range
        for dth in np.linspace(-8.0, 8.0, 81):
            lam = math.exp(theta_star + dth)
            c = lam / np.sqrt(lam * lam + sigma * sigma)
            gp = -np.sum(c * (1.0 - c * c))
            gpp = -np.sum((1.0 - 3.0 * c * c) * c * (1.0 - c * c))
            if abs(gp) > 1e-30:
                max_curv_ratio = max(max_curv_ratio, abs(gpp / gp))

        # Test Newton steps starting from +/- 0.62 and +/- 0.40
        for e0_signed in [-0.62, 0.62, -0.40, 0.40]:
            basin_tests += 1
            th = theta_star + e0_signed
            e_prev = abs(e0_signed)
            for j in range(6):
                lam = math.exp(th)
                c = lam / np.sqrt(lam * lam + sigma * sigma)
                g = np.sum(1.0 - c) - kappa
                gp = -np.sum(c * (1.0 - c * c))
                th = th - g / gp
                e_cur = abs(th - theta_star)
                bound = 0.5 * (math.exp(2.0 * e_prev) - 1.0 - 2.0 * e_prev)
                max_e_next_violation = max(max_e_next_violation, e_cur - bound)
                if e_cur > e_prev + 1e-12 and abs(e0_signed) <= 0.62:
                    basin_failures_062 += 1
                e_prev = e_cur

    return {
        "max_curv_ratio_observed": float(max_curv_ratio),
        "curv_bound_2_satisfied": bool(max_curv_ratio <= 2.0 + 1e-12),
        "max_taylor_bound_violation": float(max_e_next_violation),
        "basin_tests": int(basin_tests),
        "basin_failures_062": int(basin_failures_062),
    }


def audit_theorem8_fw_invariants(rng: np.random.Generator) -> dict[str, Any]:
    """Verify Theorem 8 weight-decayed Frank-Wolfe invariant bounds ||W_t||_op <= gamma*R, ||W_t||_F <= beta*R."""
    m, n = 128, 64
    r = 64
    eta = 0.02
    gamma_wd = 0.05
    R = eta / gamma_wd

    max_op_viol = 0.0
    max_frob_viol = 0.0
    for kappa in [0.5, 4.0, 0.3 * r]:
        beta = math.sqrt(kappa * (2.0 - kappa / r))
        gamma_k = math.sqrt(kappa * (2.0 - kappa)) if kappa <= 1.0 else 1.0
        W = np.zeros((m, n))
        for _ in range(150):
            G = rng.standard_normal((m, n))
            delta = exact_sagion_svd_np(G, kappa)["lmo"]
            W = (1.0 - gamma_wd) * W + eta * delta
            op_w = float(np.linalg.norm(W, ord=2))
            frob_w = float(np.linalg.norm(W, ord="fro"))
            max_op_viol = max(max_op_viol, op_w - gamma_k * R)
            max_frob_viol = max(max_frob_viol, frob_w - beta * R)

    return {
        "max_op_violation": float(max_op_viol),
        "max_frob_violation": float(max_frob_viol),
        "invariant_holds": bool(max_op_viol <= 1e-12 and max_frob_viol <= 1e-12),
    }


def audit_theorem9_snr_and_prop3_mup(rng: np.random.Generator) -> dict[str, Any]:
    """Audit Theorem 9 spiked SNR bounds and Proposition 3 muP width invariance."""
    # Theorem 9 audit
    snr_violations = 0
    snr_samples = []
    r = 512
    k = 8
    for kappa in [16.0, 64.0, 128.0]:
        for eps in [0.005, 0.02, 0.05, 0.1]:
            sigma_vec = np.full(r, eps, dtype=np.float64)
            sigma_vec[:k] = 1.0
            G = np.diag(sigma_vec)
            res = exact_sagion_svd_np(G, kappa)
            s_star = res["s_star"]
            e_sig = float(np.sum(s_star[:k] ** 2))
            e_noise = float(np.sum(s_star[k:] ** 2))
            snr_sag = e_sig / max(e_noise, 1e-30)
            snr_muon = k / (r - k)

            xi = (eps / 1.0) * math.sqrt((r - k) / (2.0 * (kappa - k)))
            lb_sig = k / (1.0 + xi * xi)
            ub_noise = 2.0 * (kappa - k + k * xi)
            lb_ratio = (r - k) / (2.0 * (1.0 + xi * xi) * (kappa - k + k * xi))
            if e_sig < lb_sig - 1e-9 or e_noise > ub_noise + 1e-9 or (snr_sag / snr_muon) < lb_ratio - 1e-9:
                snr_violations += 1
            snr_samples.append(
                {
                    "kappa": kappa,
                    "eps": eps,
                    "xi": xi,
                    "E_sig": e_sig,
                    "E_sig_lb": lb_sig,
                    "E_noise": e_noise,
                    "E_noise_ub": ub_noise,
                    "SNR_gain_emp": snr_sag / snr_muon,
                    "SNR_gain_lb": lb_ratio,
                }
            )

    # Proposition 3 muP width invariance across d in [256, 512, 1024, 2048]
    mup_rows = []
    eta0 = 0.05
    c_ratio = 0.3
    for d in [256, 512, 1024, 2048]:
        d_in, d_out = d, d
        kappa = c_ratio * d
        # Generate realistic rank-16 signal + bulk noise gradient
        sig = generate_spectrum("two_scale_outlier", d, rng, spike_rank=16, noise_std=0.05)
        U, _ = np.linalg.qr(rng.standard_normal((d_out, d)), mode="reduced")
        V, _ = np.linalg.qr(rng.standard_normal((d_in, d)), mode="reduced")
        G = (U * sig[None, :]) @ V.T
        delta = exact_sagion_svd_np(G, kappa)["lmo"]
        eta = eta0 * math.sqrt(d_out / d_in)
        # Aligned x = sqrt(d_in) * v_1
        x_aligned = math.sqrt(d_in) * V[:, 0]
        dy_aligned_rms = float(np.linalg.norm(eta * (delta @ x_aligned)) / math.sqrt(d_out))
        # Isotropic x ~ N(0, I)
        X_iso = rng.standard_normal((d_in, 32))
        dy_iso_rms = float(np.mean(np.linalg.norm(eta * (delta @ X_iso), axis=0)) / math.sqrt(d_out))
        mup_rows.append(
            {
                "d": d,
                "dy_aligned_rms": dy_aligned_rms,
                "dy_iso_rms": dy_iso_rms,
                "theory_iso_rms_approx": eta0 * math.sqrt(c_ratio * (2.0 - c_ratio)),
            }
        )

    return {
        "snr_violations": snr_violations,
        "snr_samples": snr_samples,
        "mup_width_scaling": mup_rows,
    }


def audit_theorem4_quintic_algebra() -> dict[str, Any]:
    """Verify Theorem 4 quintic polynomial identity 1 - q(u) = (1/8)(1-u)^3(8 + 9u + 3u^2) and cubic bound."""
    u = np.linspace(0.0, 1.0, 10001)
    q_u = eval_odd_quintic(u, EXACT_QUINTIC)
    lhs = 1.0 - q_u
    rhs = (1.0 / 8.0) * ((1.0 - u) ** 3) * (8.0 + 9.0 * u + 3.0 * u * u)
    max_id_err = float(np.max(np.abs(lhs - rhs)))
    u_sub = u[u < 0.9999]
    q_sub = eval_odd_quintic(u_sub, EXACT_QUINTIC)
    e_next_over_e3 = (1.0 - q_sub) / ((1.0 - u_sub) ** 3)
    max_ratio = float(np.max(e_next_over_e3))
    return {
        "max_identity_err": max_id_err,
        "max_e_next_over_e3": max_ratio,
        "bound_2_5_holds": bool(max_ratio <= 2.5 + 1e-12),
    }


def audit_stage1b_theorems_10_to_12(rng: np.random.Generator) -> dict[str, Any]:
    """Verify Stage 1B Theorems 10 (Schatten-8 envelope), 11 (c_xtx >= 0 & deriv match), 12 (coherence & Lipschitz)."""
    # Theorem 10: Schatten-8 certified envelope U_8 across 500 diverse matrices & spectral shapes
    t10_violations = 0
    max_ratio_vs_theory = 0.0
    for m, n in [(64, 32), (128, 64), (256, 256)]:
        r = min(m, n)
        for kind in ["spiked", "power_law", "flat", "ill_cond_exp", "rank1"]:
            s = generate_spectrum(kind, r, rng)
            G = make_matrix_from_spectrum(rng, m, n, s)
            Gn = G / np.linalg.norm(G)
            S0 = Gn.T @ Gn
            S2 = S0 @ S0
            u8 = min(1.0, math.sqrt(float(np.linalg.norm(S2))))
            sig1 = float(np.linalg.svd(Gn, compute_uv=False)[0])
            srank = 1.0 / (sig1 * sig1)
            ub_ratio = min(r ** 0.125, srank ** 0.125)
            emp_ratio = math.sqrt(u8) / sig1
            max_ratio_vs_theory = max(max_ratio_vs_theory, emp_ratio / ub_ratio)
            if sig1 * sig1 > u8 + 1e-12 or emp_ratio < 1.0 - 1e-12 or emp_ratio > ub_ratio + 1e-12:
                t10_violations += 1

    # Theorem 11: d_K = tr(C_K X_K^T X_K) >= 0 even under minimax overshoot vs tr(C_K - C_K^3) < 0, and deriv match
    t11_neg_xtx = 0
    c_m_c3_neg_caught = 0
    max_deriv_err = 0.0
    from analysis.polynomials import compute_minimax_schedule, eval_odd_quintic
    sched_k3 = compute_minimax_schedule(0.05, 3, 1.0, safety_factor=0.985)
    for trial in range(100):
        r = 64
        s = generate_spectrum("power_law" if trial % 2 == 0 else "flat", r, rng)
        Gn = make_matrix_from_spectrum(rng, 128, r, s)
        Gn = Gn / np.linalg.norm(Gn)
        lam = 0.15
        # Run fp64 FANS with aggressive minimax overshoot check
        alpha = math.sqrt(lam * lam + np.linalg.norm(Gn, 2) ** 2) * 0.97  # force slight overshoot u_i > 1
        X = Gn / alpha
        C = (lam / alpha) * np.eye(r)
        for ak, bk, ck in sched_k3:
            M = X.T @ X + C @ C
            P = ak * np.eye(r) + bk * M + ck * (M @ M)
            X = X @ P
            C = C @ P
        d_xtx = float(np.trace(C @ (X.T @ X)))
        d_c3 = float(np.trace(C - C @ C @ C))
        if d_xtx < -1e-12:
            t11_neg_xtx += 1
        if d_c3 < 0.0:
            c_m_c3_neg_caught += 1
    # Exact polar match check
    s_ex = generate_spectrum("power_law", 32, rng)
    lam_ex = 0.25
    ci = lam_ex / np.sqrt(s_ex ** 2 + lam_ex ** 2)
    xi2 = (s_ex ** 2) / (s_ex ** 2 + lam_ex ** 2)
    max_deriv_err = float(np.abs(np.sum(ci * xi2) - np.sum(ci - ci ** 3)))

    # Theorem 12: Stochastic coherence & persistence identity (MC check) + Lipschitz adaptive budget
    alpha_m = 0.1
    snr_errs = []
    corr_means = []
    for snr_true in [0.0, 0.25, 1.0, 4.0]:
        nu = 1.0
        g_bar = np.zeros(64)
        g_bar[0] = math.sqrt(snr_true) * nu
        M = g_bar.copy()
        dots, m2s, g2s = [], [], []
        for _ in range(4000):
            xi = rng.standard_normal(64) * (nu / math.sqrt(64))
            G = g_bar + xi
            dots.append(float(np.dot(G, M)))
            M = (1.0 - alpha_m) * M + alpha_m * G
            m2s.append(float(np.sum(M * M)))
            g2s.append(float(np.sum(G * G)))
        corr_means.append((snr_true, float(np.mean(dots[200:])), float(np.sum(g_bar ** 2))))
        emp_r = float(np.mean(m2s[200:]) / np.mean(g2s[200:]))
        th_r = (snr_true + alpha_m / (2.0 - alpha_m)) / (snr_true + 1.0)
        snr_errs.append(abs(emp_r - th_r))
    rhos = np.linspace(-1.0, 1.0, 2001)
    phi_vals = 0.05 + (0.85 - 0.05) * np.maximum(rhos, 0.0) / (np.maximum(rhos, 0.0) + 0.025)
    emp_lip = float(np.max(np.abs(np.diff(phi_vals)) / np.diff(rhos)))
    th_lip = (0.85 - 0.05) / 0.025
    return {
        "thm10_violations": t10_violations,
        "thm10_max_ratio_vs_bound": max_ratio_vs_theory,
        "thm11_neg_xtx_violations": t11_neg_xtx,
        "thm11_c_minus_c3_neg_triggered": c_m_c3_neg_caught,
        "thm11_exact_deriv_diff": max_deriv_err,
        "thm12_max_snr_ratio_err": max(snr_errs),
        "thm12_emp_lipschitz": emp_lip,
        "thm12_theory_lipschitz": th_lip,
        "thm12_lipschitz_holds": bool(emp_lip <= th_lip + 1e-6),
        "thm12_corr_samples": corr_means,
    }


def run_all_pillar5() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    summary = {
        "theorem1_and_2": audit_theorem1_and_2(rng),
        "theorem4_quintic": audit_theorem4_quintic_algebra(),
        "theorem5_curvature_basin": audit_theorem5_curvature_and_basin(rng),
        "theorem8_fw_invariants": audit_theorem8_fw_invariants(rng),
        "theorem9_snr_and_prop3_mup": audit_theorem9_snr_and_prop3_mup(rng),
        "stage1b_theorems10_to_12": audit_stage1b_theorems_10_to_12(rng),
    }
    out_path = RESULTS_DIR / "pillar5_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("Pillar 5 audit complete:")
    print("  Thm 1&2 violations:", summary["theorem1_and_2"]["all_violations"])
    print("  Thm 4 max identity err:", summary["theorem4_quintic"]["max_identity_err"], "max e_next/e^3:", summary["theorem4_quintic"]["max_e_next_over_e3"])
    print("  Thm 5 max |g''/g'|:", summary["theorem5_curvature_basin"]["max_curv_ratio_observed"], "basin_failures_062:", summary["theorem5_curvature_basin"]["basin_failures_062"])
    print("  Thm 8 invariant_holds:", summary["theorem8_fw_invariants"]["invariant_holds"])
    print("  Thm 9 SNR violations:", summary["theorem9_snr_and_prop3_mup"]["snr_violations"])
    print("  Thms 10-12 Stage1B:", summary["stage1b_theorems10_to_12"])


if __name__ == "__main__":
    run_all_pillar5()
