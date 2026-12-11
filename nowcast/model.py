"""Bottom-up nowcast: one model per IPCA group, aggregated with known weights.

Backtest is a strict expanding window. To nowcast month m the models are fit
only on months whose IPCA was published before cutoff(m), i.e. up to m-1.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import GROUP_KEYS, Panel, features, shift

# Bump whenever features or the estimator change; recorded in the live log.
MODEL_VERSION = "1.1"  # 1.1: ANP pump prices in transport and housing
MIN_TRAIN = 36  # months of history before the first scored nowcast
warnings.filterwarnings("ignore", category=UserWarning)


# Feature blocks, for the ablation in the report. None = everything.
BLOCKS = {
    "history": ["ipca_lag", "ipca_lag12"] + [f"m{k:02d}" for k in range(1, 13)],
    "ipca15": ["ipca15", "ipca15_lag", "head15"],
    "ipcm": ["ipcm", "ipcm_lag"],
    "markets": ["fx", "brent", "flag", "flag_lag"],
    "pump": "pump_",  # prefix: ANP pump prices, only in transport and housing
}


def _cols(x: dict, use) -> list:
    keep = []
    for b in use:
        spec = BLOCKS[b]
        keep += [k for k in x if k.startswith(spec)] if isinstance(spec, str) else spec
    return keep


def _design(p: Panel, g: str, months, use=None) -> tuple[list, np.ndarray, np.ndarray]:
    keep, X, y = [], [], []
    for m in months:
        x = features(p, g, m)
        if x is None:
            continue
        keep.append(m)
        X.append([x[c] for c in _cols(x, use)] if use else list(x.values()))
        y.append(p.ipca[g].get(m, np.nan))
    return keep, np.nan_to_num(np.array(X, float)), np.array(y, float)


def _models():
    return {"ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))}


def nowcast_group(p: Panel, g: str, target, history, use=None) -> dict | None:
    """Fit on `history` months, predict `target`. Returns per-model forecasts."""
    train_m, X, y = _design(p, g, history, use)
    ok = ~np.isnan(y)
    if ok.sum() < MIN_TRAIN:
        return None
    tm, Xt, _ = _design(p, g, [target], use)
    if not tm:
        return None
    out = {}
    for name, mdl in _models().items():
        mdl.fit(X[ok], y[ok])
        out[name] = float(mdl.predict(Xt)[0])
    return out


def nowcast(p: Panel, target, use=None) -> dict | None:
    """Headline and group nowcasts for `target` using data up to target-1."""
    history = [m for m in p.months if m < target]
    groups = {}
    for g in GROUP_KEYS:
        r = nowcast_group(p, g, target, history, use)
        if r is None:
            return None
        groups[g] = r
    w = {g: p.weight[g][target] for g in GROUP_KEYS}
    head = {k: sum(w[g] * groups[g][k] for g in GROUP_KEYS) / sum(w.values()) for k in ("ridge",)}
    return {"headline": head, "groups": groups, "weights": w}


def backtest(p: Panel, start=(2016, 1), use=None) -> list[dict]:
    rows = []
    for m in p.months:
        if m < start:
            continue
        r = nowcast(p, m, use)
        if r is None:
            continue
        rows.append(
            {
                "month": m,
                "actual": p.ipca["headline"][m],
                "focus": p.focus["all"].get(m),
                "focus_top5": p.focus["top5"].get(m),
                "ipca15": p.ipca15["headline"].get(m),
                **{f"model_{k}": v for k, v in r["headline"].items()},
                "groups": {
                    g: {"actual": p.ipca[g][m], "pred": r["groups"][g]["ridge"], "w": r["weights"][g]}
                    for g in GROUP_KEYS
                },
            }
        )
    return rows


def next_month(p: Panel):
    return shift(p.months[-1], 1)
