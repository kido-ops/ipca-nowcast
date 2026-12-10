from collections import defaultdict
from datetime import date

import numpy as np
import pytest

from nowcast import evaluate as ev
from nowcast.dataset import GROUP_KEYS, build, cutoff, features, shift, ym
from nowcast.sources import load


@pytest.fixture(scope="module")
def panel():
    return build()


def test_month_helpers():
    assert ym("202611") == ym("2026-11") == ym("11/2026") == (2026, 11)
    assert shift((2026, 12), 1) == (2027, 1)
    assert shift((2026, 1), -1) == (2025, 12)
    assert cutoff((2026, 12)) == date(2027, 1, 5)


def test_derived_weights_match_ibge(panel):
    pub = defaultdict(dict)
    for r in load("ipca.json"):
        if r["kind"] == "weight":
            pub[r["group"]][ym(r["month"])] = r["value"]
    errs = [abs(panel.weight[g][m] - pub[g][m]) for g in GROUP_KEYS for m in panel.months if m in pub[g]]
    # IBGE rounds monthly changes to 2 decimals, so derived weights drift slightly.
    assert max(errs) < 0.05


def test_groups_add_up_to_headline(panel):
    for m in panel.months[1:]:
        recon = sum(panel.weight[g][m] * panel.ipca[g][m] for g in GROUP_KEYS) / 100
        assert abs(recon - panel.ipca["headline"][m]) < 0.02


def test_features_do_not_see_the_target(panel):
    """Changing month m's IPCA must not change any feature for month m."""
    m = panel.months[-12]
    before = features(panel, "food", m)
    saved = panel.ipca["food"][m]
    panel.ipca["food"][m] = 99.0
    try:
        assert features(panel, "food", m) == before
    finally:
        panel.ipca["food"][m] = saved


def test_focus_benchmark_is_taken_before_cutoff():
    f = load("focus.json")["all"]
    by = defaultdict(list)
    for d, ref, med in f:
        by[ym(ref)].append((date.fromisoformat(d), med))
    p = build()
    for m in p.months[-24:]:
        prior = sorted(o for o in by[m] if o[0] <= cutoff(m))
        assert p.focus["all"][m] == prior[-1][1]


def test_diebold_mariano_detects_a_better_forecast():
    rng = np.random.default_rng(0)
    e_good = rng.normal(0, 0.05, 200)
    e_bad = rng.normal(0, 0.15, 200)
    assert ev.diebold_mariano(e_bad, e_good)["p"] < 0.01


def test_encompassing_recovers_lambda():
    rng = np.random.default_rng(1)
    truth = rng.normal(0.4, 0.3, 400)
    base = truth + rng.normal(0, 0.1, 400)
    useless = rng.normal(0.4, 0.3, 400)
    assert abs(ev.encompassing(truth, base, useless)["lambda"]) < 0.1
    assert ev.encompassing(truth, useless, base)["lambda"] > 0.8


def test_conformal_interval_quantile():
    r = np.arange(1, 101) / 100
    assert ev.conformal_interval(r, 0.8) == pytest.approx(0.81)
