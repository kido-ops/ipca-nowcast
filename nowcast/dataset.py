"""Build the monthly panel, respecting what was public on each nowcast date.

Timing (the whole point of the project):

    month m  ──────────────────────────────┐
    IPCA-15(m) published ~ day 22-27 of m  │  covers ~16th of m-1 to 15th of m
    tariff flag for m+1 announced end of m │
    cutoff(m) = 5th of m+1  ───────────────┘  <- nowcast and Focus are both taken here
    IPCA(m) published ~ day 6-12 of m+1

Every feature for month m is something that was published before cutoff(m), and
the Focus benchmark is the median on the last survey date on or before it.
IPCA weights for m are derived from m-1's weights and changes, as IBGE does, so
they too are known in advance.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from .sources import GROUPS, load

GROUP_KEYS = [g for g in GROUPS.values() if g != "headline"]
CUTOFF_DAY = 5
# Months where IBGE swapped the basket (new POF). The new weights are announced
# weeks ahead, so the published weight is what a forecaster would have used.
BASKET_CHANGES = {(2020, 1)}


def ym(s: str) -> tuple[int, int]:
    """'202611' or '2026-11' or '11/2026' -> (2026, 11)."""
    s = s.strip()
    if "/" in s:
        mm, yy = s.split("/")
        return int(yy), int(mm)
    s = s.replace("-", "")
    return int(s[:4]), int(s[4:6])


def shift(m: tuple[int, int], k: int) -> tuple[int, int]:
    n = m[0] * 12 + (m[1] - 1) + k
    return n // 12, n % 12 + 1


def _releases() -> dict:
    try:
        return {ym(m): date.fromisoformat(d) for m, d in load("calendar.json")}
    except FileNotFoundError:
        return {}


RELEASES = _releases()  # IPCA release date by reference month, 2017 onward


def cutoff(m: tuple[int, int]) -> date:
    """Day 5 of m+1, or the day before IBGE's release if that comes first (Oct 2018)."""
    y, mo = shift(m, 1)
    day5 = date(y, mo, CUTOFF_DAY)
    rel = RELEASES.get(m)
    return min(day5, rel - timedelta(days=1)) if rel else day5


def label(m: tuple[int, int]) -> str:
    return f"{m[0]}-{m[1]:02d}"


@dataclass
class Panel:
    months: list[tuple[int, int]]
    ipca: dict  # group -> {month: % change}
    weight: dict  # group -> {month: weight, sums to 100 over groups}
    ipca15: dict
    focus: dict  # 'all' | 'top5' -> {month: median at cutoff}
    focus_sd: dict  # 'all' | 'top5' -> {month: std across forecasters at cutoff}
    focus_latest: dict  # 'all' | 'top5' -> {month: (survey date, median)} latest available
    fx: dict  # month -> mean USD/BRL
    brent_brl: dict  # month -> mean Brent in BRL
    flag: dict  # month -> extra R$/MWh
    ipcm: dict = field(default_factory=dict)  # month -> IPC-M % change
    pump: dict = field(default_factory=dict)  # product -> {month: % change in ANP pump price}
    daily_fx: list = field(default_factory=list)


def _sidra(name: str):
    change, weight = defaultdict(dict), defaultdict(dict)
    for r in load(name):
        m = ym(r["month"])
        (change if r["kind"] == "change" else weight)[r["group"]][m] = r["value"]
    return change, weight


def _monthly_mean(rows, date_fmt: str) -> dict:
    acc = defaultdict(list)
    for d, v in rows:
        if date_fmt == "dmy":
            dd, mm, yy = d.split("/")
            key, day = (int(yy), int(mm)), date(int(yy), int(mm), int(dd))
        else:
            yy, mm, dd = d.split("-")
            key, day = (int(yy), int(mm)), date(int(yy), int(mm), int(dd))
        acc[key].append((day, v))
    return acc


def _focus(rows) -> tuple[dict, dict, dict]:
    """Median (and cross-forecaster std) for month m on the last survey <= cutoff(m)."""
    by_ref = defaultdict(list)
    for d, ref, med, *rest in rows:
        by_ref[ym(ref)].append((date.fromisoformat(d), med, rest[0] if rest else None))
    at_cutoff, sd, latest = {}, {}, {}
    for m, obs in by_ref.items():
        obs.sort()
        c = cutoff(m)
        prior = [o for o in obs if o[0] <= c]
        if prior:
            at_cutoff[m] = prior[-1][1]
            if prior[-1][2] is not None:
                sd[m] = prior[-1][2]
        latest[m] = obs[-1][:2]
    return at_cutoff, sd, latest


ANP_LAG_DAYS = 6  # a week's survey is assumed public 6 days after it ends
PUMP_FEATURES = {"transport": ["gasoline", "ethanol", "diesel"], "housing": ["lpg"]}


def _pump(rows) -> dict:
    """Monthly % change in average pump price, using only weeks public by cutoff(m).

    IPCA compares a month's average price with the previous month's, so the
    feature does the same with ANP weeks (assigned to the month they end in).
    """
    weeks = defaultdict(list)
    for _start, end, product, price in rows:
        weeks[product].append((date.fromisoformat(end), price))
    out = defaultdict(dict)
    for product, obs in weeks.items():
        by_month = defaultdict(list)
        for end, price in obs:
            by_month[(end.year, end.month)].append((end, price))
        for m in by_month:
            prev = by_month.get(shift(m, -1))
            if not prev:
                continue
            seen = [v for e, v in by_month[m] if (e - date.min).days + ANP_LAG_DAYS <= (cutoff(m) - date.min).days]
            if seen:
                out[product][m] = 100 * np.log(np.mean(seen) / np.mean([v for _, v in prev]))
    return out


def build() -> Panel:
    ipca, w_sidra = _sidra("ipca.json")
    ipca15, _ = _sidra("ipca15.json")

    # Weights for m, derived from m-1 (known before m's release). Checked against
    # IBGE's published weights in tests.
    weight = defaultdict(dict)
    months = sorted(ipca["headline"])
    for g in GROUP_KEYS:
        for m in months:
            prev = shift(m, -1)
            if m in BASKET_CHANGES and m in w_sidra[g]:
                weight[g][m] = w_sidra[g][m]
            elif prev in w_sidra[g] and prev in ipca[g]:
                weight[g][m] = w_sidra[g][prev] * (1 + ipca[g][prev] / 100) / (1 + ipca["headline"][prev] / 100)
            elif m in w_sidra[g]:
                weight[g][m] = w_sidra[g][m]
    # Extend one month ahead (the month being nowcast has no IPCA yet).
    nxt = shift(months[-1], 1)
    for g in GROUP_KEYS:
        last = months[-1]
        weight[g][nxt] = w_sidra[g][last] * (1 + ipca[g][last] / 100) / (1 + ipca["headline"][last] / 100)

    focus, focus_sd, focus_latest = {}, {}, {}
    f = load("focus.json")
    for key in ("all", "top5"):
        focus[key], focus_sd[key], focus_latest[key] = _focus(f[key])

    fx_days = _monthly_mean(load("usdbrl.json"), "dmy")
    fx = {m: float(np.mean([v for _, v in obs])) for m, obs in fx_days.items()}
    brent_days = _monthly_mean(load("brent.json"), "ymd")
    brent = {m: float(np.mean([v for _, v in obs])) for m, obs in brent_days.items()}
    brent_brl = {m: brent[m] * fx[m] for m in brent if m in fx}

    flag = defaultdict(float)  # months before 2015 had no flags: 0 is the truth
    for mon, _name, value in load("tariff_flags.json"):
        flag[ym(mon)] = value

    ipcm = {}
    for d, v in load("ipcm.json"):
        _, mm, yy = d.split("/")
        ipcm[(int(yy), int(mm))] = v

    return Panel(
        pump=_pump(load("anp_weekly.json")),
        ipcm=ipcm,
        months=months,
        ipca=ipca,
        weight=weight,
        ipca15=ipca15,
        focus=focus,
        focus_sd=focus_sd,
        focus_latest=focus_latest,
        fx=fx,
        brent_brl=brent_brl,
        flag=flag,
    )


def _logchg(series: dict, m, k: int = 1) -> float:
    a, b = series.get(m), series.get(shift(m, -k))
    if a is None or b is None:
        return np.nan
    return 100 * np.log(a / b)


def features(p: Panel, g: str, m: tuple[int, int]) -> dict | None:
    """Features for group g in month m, all public by cutoff(m). None if missing."""
    p15 = p.ipca15[g].get(m)
    lag = p.ipca[g].get(shift(m, -1))
    if p15 is None or lag is None:
        return None
    x = {
        "ipca15": p15,
        "ipca15_lag": p.ipca15[g].get(shift(m, -1), np.nan),
        "ipca_lag": lag,
        "ipcm": p.ipcm.get(m, np.nan),
        "ipcm_lag": p.ipcm.get(shift(m, -1), np.nan),
        "head15": p.ipca15["headline"].get(m, np.nan),
        "ipca_lag12": p.ipca[g].get(shift(m, -12), np.nan),
        "fx": _logchg(p.fx, m),
        "brent": _logchg(p.brent_brl, m),
        "flag": p.flag[m] - p.flag[shift(m, -1)],
        "flag_lag": p.flag[shift(m, -1)] - p.flag[shift(m, -2)],
    }
    for product in PUMP_FEATURES.get(g, []):
        x[f"pump_{product}"] = p.pump[product].get(m, np.nan)
    for k in range(1, 13):
        x[f"m{k:02d}"] = 1.0 if m[1] == k else 0.0
    return x
