"""Run the backtest and the live nowcast; write site/data.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import evaluate as ev
from . import live as live_log
from .dataset import GROUP_KEYS, RELEASES, build, cutoff, label, shift
from .model import MODEL_VERSION, backtest, nowcast
from .sources import GROUP_LABELS

OUT = Path(__file__).resolve().parent.parent / "site" / "data.json"
START = (2016, 1)
# Experiments that did not beat the model they were tried on (v1.0: ridge per
# group without pump prices, MAE 0.124). Measured once on Jan 2016 to Oct 2026.
TRIED = [
    {"idea": "Gradient boosting per group instead of ridge", "mae": "0.189",
     "verdict": "Worse. About 100 training months is too few for trees."},
    {"idea": "Item-level IPCA-15 (gasoline, fuels, airfare, bus, electricity, LPG, food items, health plans) as extra features in each group", "mae": "0.130",
     "verdict": "Transport improves, the rest overfits. No net gain."},
    {"idea": "Structural bottom-up: one model per volatile item plus the group remainder, recombined with IBGE item weights", "mae": "0.127",
     "verdict": "RMSE 0.165 vs 0.171, MAE slightly worse. Not worth the complexity."},
    {"idea": "Start from Focus and predict its error with public data (ridge, Huber)", "mae": "0.082",
     "verdict": "Focus alone: 0.081. The consensus already absorbs this information."},
]
ABLATION = [
    ("History only", ["history"]),
    ("+ IPCA-15", ["history", "ipca15"]),
    ("+ IPC-M", ["history", "ipca15", "ipcm"]),
    ("+ FX, Brent, tariff flags", ["history", "ipca15", "ipcm", "markets"]),
    ("+ ANP pump prices", None),
]


BLEND_MIN = 24  # months of track record before the blend weight is estimated


def blend(model, focus, actual):
    """Focus + w * (model - Focus), w fit by least squares on past months only, clipped to [0, 1].

    Returns the blended forecasts and the weights; also the weight for the next
    month, estimated on everything (the last element of the weights array).
    """
    out, ws = [], []
    for i in range(len(focus) + 1):
        if i < BLEND_MIN:
            w = 0.0
        else:
            d, y = model[:i] - focus[:i], actual[:i] - focus[:i]
            w = float(np.clip(d @ y / (d @ d), 0, 1))
        ws.append(w)
        if i < len(focus):
            out.append(focus[i] + w * (model[i] - focus[i]))
    return np.array(out), np.array(ws)


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def run() -> dict:
    p = build()
    rows = backtest(p, START)
    a = np.array([r["actual"] for r in rows])
    fc = {
        "Model": np.array([r["model_ridge"] for r in rows]),
        "Focus (median)": np.array([r["focus"] for r in rows]),
        "Focus Top 5": np.array([r["focus_top5"] for r in rows]),
        "IPCA-15 as-is": np.array([r["ipca15"] for r in rows]),
    }
    fc["Focus + model blend"] = blend(fc["Model"], fc["Focus (median)"], a)[0]
    table = [{"name": k, **{m: r4(v) for m, v in ev.metrics(f, a).items()}} for k, f in fc.items()]

    e_model, e_focus = fc["Model"] - a, fc["Focus (median)"] - a
    tests = {
        "dm_model_vs_focus": ev.diebold_mariano(e_model, e_focus),
        "dm_blend_vs_focus": ev.diebold_mariano(fc["Focus + model blend"][BLEND_MIN:] - a[BLEND_MIN:], e_focus[BLEND_MIN:], "sq"),
        "blend_weight": float(blend(fc["Model"], fc["Focus (median)"], a)[1][-1]),
        "dm_top5_vs_focus": ev.diebold_mariano(fc["Focus Top 5"] - a, e_focus),
        "enc_model_into_focus": ev.encompassing(a, fc["Focus (median)"], fc["Model"]),
        "enc_focus_into_model": ev.encompassing(a, fc["Model"], fc["Focus (median)"]),
        "model_wins": float(np.mean(np.abs(e_model) < np.abs(e_focus))),
    }

    # Uncertainty: does the 80% band cover the outcome 80% of the time?
    z80 = 1.2816
    hw_model = ev.rolling_conformal(e_model)
    hw_focus = ev.rolling_conformal(e_focus)
    sd = np.array([p.focus_sd["all"].get(r["month"], np.nan) for r in rows])
    # Spread-scaled conformal: calibrate the multiplier on past |error| / spread.
    k_spread = ev.rolling_conformal(e_focus / np.where(np.isnan(sd), np.nan, sd))
    ok = ~np.isnan(hw_model) & ~np.isnan(sd) & ~np.isnan(k_spread)
    bands = []
    for name, lo, hi in (
        ("Model, conformal", fc["Model"] - hw_model, fc["Model"] + hw_model),
        ("Focus, conformal", fc["Focus (median)"] - hw_focus, fc["Focus (median)"] + hw_focus),
        ("Focus, ±1.28 × forecaster spread", fc["Focus (median)"] - z80 * sd, fc["Focus (median)"] + z80 * sd),
        ("Focus, spread × calibrated k", fc["Focus (median)"] - k_spread * sd, fc["Focus (median)"] + k_spread * sd),
    ):
        lo, hi, y = lo[ok], hi[ok], a[ok]
        bands.append(
            {
                "name": name,
                "coverage": r4(np.mean((y >= lo) & (y <= hi))),
                "width": r4(np.mean(hi - lo)),
                "score": r4(ev.interval_score(lo, hi, y)),
            }
        )
    disagreement = {
        "corr_spread_abs_error": r4(np.corrcoef(sd[ok], np.abs(e_focus[ok]))[0, 1]),
        "n": int(ok.sum()),
        "from": label(rows[int(np.argmax(ok))]["month"]),
    }

    # Where the error comes from: weighted group contribution to headline MAE.
    groups = []
    for g in GROUP_KEYS:
        ce = np.array([r["groups"][g]["w"] * (r["groups"][g]["pred"] - r["groups"][g]["actual"]) / 100 for r in rows])
        groups.append(
            {
                "key": g,
                "label": GROUP_LABELS[g],
                "weight": r4(rows[-1]["groups"][g]["w"]),
                "contrib_mae": r4(np.mean(np.abs(ce))),
            }
        )

    ablation = []
    for name, use in ABLATION:
        br = rows if use is None else backtest(p, START, use)
        ablation.append({"name": name, "mae": r4(np.mean(np.abs(np.array([r["model_ridge"] for r in br]) - a)))})

    # Live nowcast for the first month without a published IPCA.
    target = shift(p.months[-1], 1)
    live = nowcast(p, target)
    half = ev.conformal_interval(e_model[-60:], 0.8)
    fl = p.focus_latest["all"].get(target)
    nxt = None
    if live:
        nxt = {
            "month": label(target),
            "cutoff": cutoff(target).isoformat(),
            "model": r4(live["headline"]["ridge"]),
            "band80": [r4(live["headline"]["ridge"] - half), r4(live["headline"]["ridge"] + half)],
            "focus": r4(p.focus["all"].get(target)),
            "focus_latest": {"date": fl[0].isoformat(), "median": r4(fl[1])} if fl else None,
            "focus_top5": r4(p.focus["top5"].get(target)),
            "blend": r4(p.focus["all"][target] + tests["blend_weight"] * (live["headline"]["ridge"] - p.focus["all"][target]))
            if p.focus["all"].get(target) is not None
            else None,
            "release": RELEASES[target].isoformat() if target in RELEASES else None,
            "ipca15": r4(p.ipca15["headline"].get(target)),
            "ipcm": r4(p.ipcm.get(target)),
            "groups": [
                {
                    "key": g,
                    "label": GROUP_LABELS[g],
                    "weight": r4(live["weights"][g]),
                    "pred": r4(live["groups"][g]["ridge"]),
                    "ipca15": r4(p.ipca15[g].get(target)),
                    "contrib": r4(live["weights"][g] * live["groups"][g]["ridge"] / 100),
                }
                for g in GROUP_KEYS
            ],
        }

    history = [
        {
            "month": label(r["month"]),
            "actual": r4(r["actual"]),
            "model": r4(r["model_ridge"]),
            "focus": r4(r["focus"]),
            "top5": r4(r["focus_top5"]),
            "ipca15": r4(r["ipca15"]),
            "blend": r4(fc["Focus + model blend"][i]),
        }
        for i, r in enumerate(rows)
    ]

    log = live_log.update(nxt, {label(m): p.ipca["headline"][m] for m in p.months}, MODEL_VERSION)

    data = {
        "model_version": MODEL_VERSION,
        "live_log": log,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "last_ipca": label(p.months[-1]),
        "window": [label(rows[0]["month"]), label(rows[-1]["month"])],
        "n": len(rows),
        "table": table,
        "tests": {k: ({kk: r4(vv) for kk, vv in v.items()} if isinstance(v, dict) else r4(v)) for k, v in tests.items()},
        "groups": groups,
        "ablation": ablation,
        "bands": bands,
        "tried": TRIED,
        "disagreement": disagreement,
        "next": nxt,
        "history": history,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data


if __name__ == "__main__":
    d = run()
    for t in d["table"]:
        print(f"  {t['name']:<16} MAE {t['mae']:.3f}  RMSE {t['rmse']:.3f}  bias {t['bias']:+.3f}  within 10bp {t['hit_10bp']:.0%}")
    print("  tests", json.dumps(d["tests"]))
    print("  bands", d["bands"], d["disagreement"])
    print("  ablation", [(x["name"], x["mae"]) for x in d["ablation"]])
    print("  next", {k: v for k, v in (d["next"] or {}).items() if k != "groups"})
