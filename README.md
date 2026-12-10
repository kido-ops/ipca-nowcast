# IPCA Nowcast

[![update](https://github.com/kido-ops/ipca-nowcast/actions/workflows/update.yml/badge.svg)](https://github.com/kido-ops/ipca-nowcast/actions/workflows/update.yml)

**Live scoreboard: https://ipca-nowcast.vercel.app**

Can a model built only on public, keyless data nowcast Brazil's monthly
inflation (IPCA) better than the ~100 bank economists in the Banco Central's
Focus survey?

**No.** Over 130 out-of-sample months (Jan 2016 to Oct 2026), with both
forecasts frozen on the same date:

| Forecast | MAE (p.p.) | RMSE | Within 0.10 p.p. |
|---|---|---|---|
| Model (public data) | 0.124 | 0.171 | 55% |
| **Focus median** | **0.081** | **0.105** | 69% |
| Focus Top 5 | 0.081 | 0.104 | 72% |
| IPCA-15 as-is | 0.155 | 0.219 | 53% |

- **Diebold-Mariano** rejects equal accuracy (p < 0.001).
- **Forecast encompassing:** regressing the Focus error on (model − Focus)
  gives λ = 0.09 (p = 0.30). The model adds nothing the consensus didn't
  already know.
- **Information ladder:** seasonality and lagged inflation alone give MAE 0.27.
  Adding the IPCA-15 halves it to 0.13. FGV's IPC-M, FX, Brent and tariff flags
  bring it to 0.124.
- **Blind spot:** transport (fuel) is the largest source of error. The biggest
  misses line up with Petrobras repricings and the 2022 fuel-tax cut.

The numbers above are from the last local run. The site shows the current
ones, rebuilt daily by GitHub Actions.

## Timing: why the comparison is fair

```
day ~25 of m     IPCA-15(m) published
day ~29 of m     IGP-M / IPC-M(m) published
day 5 of m+1     CUTOFF: model nowcast and Focus median both frozen
day ~10 of m+1   IBGE publishes IPCA(m)  ->  score
```

Every feature for month m was public before the cutoff. The Focus benchmark is
the median from the last survey on or before it. IPCA weights for m are rolled
forward from m−1, as IBGE does. `tests/` checks this: corrupting month m's IPCA
must not change any feature for m.

## Model

One ridge regression per IPCA group (9 groups), refit monthly on an expanding
window. The headline is the weighted sum of the group nowcasts. The 80% band is
split-conformal over the last 60 out-of-sample errors. A gradient-boosted
variant was tried and dropped: with ~100 training months it was worse
(MAE 0.19).

## Data (all keyless)

| Source | What |
|---|---|
| IBGE SIDRA (tables 1419, 7060, 1705, 7062) | IPCA and IPCA-15 by group, weights |
| BCB Olinda | Focus survey: daily monthly-IPCA medians, full panel and Top 5 |
| BCB SGS (1, 7453) | USD/BRL, FGV IPC-M |
| FRED (DCOILBRENTEU) | Brent |
| ANEEL open data | Electricity tariff flags |

ANP's weekly pump-price files refuse automated downloads, so fuel only enters
through Brent in reais. That is the main thing the model can't see.

## Run it

```bash
uv sync
uv run python -c "from nowcast import sources; sources.fetch_all()"
uv run pytest -q
uv run python -m nowcast.report     # writes site/data.json
python3 -m http.server -d site 8000
```

## Layout

```
nowcast/sources.py   fetchers (raw JSON cached in data/raw/, not committed)
nowcast/dataset.py   panel, timing rules, features
nowcast/model.py     per-group ridge, expanding-window backtest
nowcast/evaluate.py  metrics, Diebold-Mariano, encompassing, conformal band
nowcast/report.py    writes site/data.json
site/                static page (Observable Plot), deployed on Vercel
```

MIT licensed. Not investment advice.
