"""Forecast evaluation: error metrics, Diebold-Mariano, forecast encompassing.

All tests use Newey-West (HAC) standard errors, since monthly forecast errors
are serially correlated.
"""

from __future__ import annotations

import math

import numpy as np


def _nw_var(u: np.ndarray, lags: int) -> float:
    """Newey-West long-run variance of a mean-zero series."""
    u = u - u.mean()
    n = len(u)
    v = u @ u / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (u[k:] @ u[:-k]) / n
    return v


def _lags(n: int) -> int:
    return max(1, int(math.floor(4 * (n / 100) ** (2 / 9))))


def _p_two_sided(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2))


def metrics(pred: np.ndarray, actual: np.ndarray) -> dict:
    e = pred - actual
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(np.mean(e)),
        "hit_10bp": float(np.mean(np.abs(e) <= 0.10)),
    }


def diebold_mariano(e_a: np.ndarray, e_b: np.ndarray, loss: str = "abs") -> dict:
    """H0: equal accuracy. Positive stat means A is worse than B."""
    la, lb = (np.abs(e_a), np.abs(e_b)) if loss == "abs" else (e_a**2, e_b**2)
    d = la - lb
    n = len(d)
    t = d.mean() / math.sqrt(_nw_var(d, _lags(n)) / n)
    return {"stat": float(t), "p": float(_p_two_sided(t))}


def encompassing(actual: np.ndarray, base: np.ndarray, other: np.ndarray) -> dict:
    """Fair-Shiller style test: actual - base = a + lam (other - base) + u.

    lam = 0 means `other` adds nothing to `base`; lam = 1 means `base` adds
    nothing to `other`. Returns lam, its HAC t-stat for lam = 0, and the p-value.
    """
    y = actual - base
    x = other - base
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    n = len(y)
    L = _lags(n)
    # HAC sandwich
    Xu = X * u[:, None]
    S = Xu.T @ Xu / n
    for k in range(1, L + 1):
        w = 1 - k / (L + 1)
        G = Xu[k:].T @ Xu[:-k] / n
        S += w * (G + G.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    t = beta[1] / math.sqrt(V[1, 1])
    return {"lambda": float(beta[1]), "se": float(math.sqrt(V[1, 1])), "t": float(t), "p": float(_p_two_sided(t))}


def conformal_interval(residuals: np.ndarray, level: float = 0.8) -> float:
    """Half-width from past absolute out-of-sample errors (split conformal)."""
    r = np.sort(np.abs(residuals))
    n = len(r)
    k = min(n - 1, int(math.ceil((n + 1) * level)) - 1)
    return float(r[k])


def interval_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float = 0.2) -> float:
    """Gneiting-Raftery interval score: width plus 2/alpha times any miss. Lower is better."""
    return float(np.mean((hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi)))


def rolling_conformal(errors: np.ndarray, window: int = 60, min_obs: int = 24, level: float = 0.8) -> np.ndarray:
    """Half-width for each period from the previous `window` errors only (NaN until min_obs)."""
    out = np.full(len(errors), np.nan)
    for i in range(min_obs, len(errors)):
        out[i] = conformal_interval(errors[max(0, i - window) : i], level)
    return out
