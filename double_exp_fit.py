#!/usr/bin/env python3
"""
double_exp_fit.py - Pure-NumPy bounded Levenberg-Marquardt fitter for the
double-exponential feeding-response model:

    z(t) = A * (1 - exp(-s / tr)) * exp(-s / td),   s = max(0, t - t0)

Exploits linearity in A (variable projection) for fast, reliable initialization
and refines all 4 parameters [A, t0, tr, td] with bounded damped Gauss-Newton.
Requires only numpy (works identically with or without scipy, including on Pi).
"""
import numpy as np


def trapezoid(y, x):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def double_exp(t: np.ndarray, A: float, t0: float, tr: float, td: float) -> np.ndarray:
    s = np.clip(t - t0, 0.0, None)
    return A * (1.0 - np.exp(-s / tr)) * np.exp(-s / td)


def _basis(t: np.ndarray, t0: float, tr: float, td: float) -> np.ndarray:
    s = np.clip(t - t0, 0.0, None)
    return (1.0 - np.exp(-s / tr)) * np.exp(-s / td)


def _analytic_A(g: np.ndarray, z: np.ndarray, a_lo: float, a_hi: float) -> float:
    gg = float(np.dot(g, g))
    if gg <= 1e-12:
        return a_lo
    return float(np.clip(np.dot(g, z) / gg, a_lo, a_hi))


def _jacobian(t: np.ndarray, p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    f0 = double_exp(t, *p)
    J = np.empty((len(t), 4), dtype=float)
    eps_rel = 1e-4
    for j in range(4):
        step = max(1e-4, eps_rel * max(1.0, abs(p[j])))
        if p[j] + step <= hi[j]:
            pp = p.copy(); pp[j] += step
            J[:, j] = (double_exp(t, *pp) - f0) / step
        else:
            pm = p.copy(); pm[j] = max(lo[j], p[j] - step)
            J[:, j] = (f0 - double_exp(t, *pm)) / max(1e-9, p[j] - pm[j])
    return J


def _coarse_init(t: np.ndarray, z: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Fast vectorized grid search over (t0, tr, td) with exact optimal A."""
    t0_grid = np.linspace(max(lo[1], -2.0), min(hi[1], 30.0), 14)
    tr_grid = np.array([1.0, 2.5, 5.0, 10.0, 20.0, 40.0])
    td_grid = np.array([5.0, 12.0, 25.0, 50.0, 100.0, 200.0])
    tr_grid = tr_grid[(tr_grid >= lo[2]) & (tr_grid <= hi[2])]
    td_grid = td_grid[(td_grid >= lo[3]) & (td_grid <= hi[3])]

    best_sse = np.inf
    best_p = np.array([max(float(np.max(z)), 1.0), 2.0, 5.0, 25.0], dtype=float)
    zz = float(np.dot(z, z))
    for t0 in t0_grid:
        s = np.clip(t - t0, 0.0, None)
        e_r = 1.0 - np.exp(-s[:, None] / tr_grid[None, :])   # (N, R)
        e_d = np.exp(-s[:, None] / td_grid[None, :])         # (N, D)
        for ri, tr in enumerate(tr_grid):
            G = e_r[:, ri:ri + 1] * e_d                      # (N, D)
            gg = np.sum(G * G, axis=0)
            gz = z @ G
            A = np.where(gg > 1e-12, np.clip(gz / np.maximum(gg, 1e-12), lo[0], hi[0]), lo[0])
            sse = zz - 2.0 * A * gz + (A * A) * gg
            di = int(np.argmin(sse))
            if sse[di] < best_sse:
                best_sse = float(sse[di])
                best_p = np.array([float(A[di]), float(t0), float(tr), float(td_grid[di])], dtype=float)
    return best_p


def fit_curve(t: np.ndarray, z: np.ndarray, p0=None, bounds=None, max_iter: int = 80, fast_init: bool = False):
    """
    Bounded Levenberg-Marquardt fit returning (p, pcov).
    Matches scipy.optimize.curve_fit's interface and covariance estimate:
        pcov = s^2 * pinv(J^T J)
    """
    t = np.asarray(t, dtype=float)
    z = np.asarray(z, dtype=float)
    if bounds is None:
        lo = np.array([0.0, -5.0, 0.5, 1.0], dtype=float)
        hi = np.array([200.0, 60.0, 60.0, 400.0], dtype=float)
    else:
        lo = np.asarray(bounds[0], dtype=float)
        hi = np.asarray(bounds[1], dtype=float)

    if fast_init and p0 is not None:
        p = np.clip(np.asarray(p0, dtype=float), lo, hi)
    else:
        p = _coarse_init(t, z, lo, hi)
        if p0 is not None:
            p_cand = np.clip(np.asarray(p0, dtype=float), lo, hi)
            r0 = z - double_exp(t, *p_cand)
            r1 = z - double_exp(t, *p)
            if float(np.dot(r0, r0)) < float(np.dot(r1, r1)):
                p = p_cand

    r = z - double_exp(t, *p)
    sse = float(np.dot(r, r))
    lam = 1e-2

    for _ in range(max_iter):
        J = _jacobian(t, p, lo, hi)
        JTJ = J.T @ J
        g = J.T @ r
        diag = np.maximum(np.diag(JTJ), 1e-6)
        accepted = False
        for _ in range(10):
            H = JTJ + lam * np.diag(diag)
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            p_new = np.clip(p + step, lo, hi)
            if np.linalg.norm(p_new - p) < 1e-7 * (1.0 + np.linalg.norm(p)):
                accepted = True
                p = p_new
                r = z - double_exp(t, *p)
                sse = float(np.dot(r, r))
                lam = 0.0
                break
            r_new = z - double_exp(t, *p_new)
            sse_new = float(np.dot(r_new, r_new))
            if sse_new < sse:
                rel_imp = (sse - sse_new) / max(sse, 1e-12)
                p, r, sse = p_new, r_new, sse_new
                lam = max(1e-7, lam * 0.3)
                accepted = True
                if rel_imp < 1e-9:
                    lam = 0.0
                break
            lam = min(1e8, lam * 4.0)
        if not accepted or lam == 0.0:
            break

    # Asymptotic Wald covariance assuming i.i.d. residuals (intentionally naive for AR(1) comparison)
    dof = max(1, len(t) - 4)
    s2 = sse / dof
    J = _jacobian(t, p, lo, hi)
    try:
        pcov = s2 * np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        pcov = np.full((4, 4), np.nan)
    return p, pcov
