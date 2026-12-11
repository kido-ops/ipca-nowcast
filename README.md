# IPCA Nowcast

[![update](https://github.com/kido-ops/ipca-nowcast/actions/workflows/update.yml/badge.svg)](https://github.com/kido-ops/ipca-nowcast/actions/workflows/update.yml)

**Live scoreboard: https://ipca-nowcast.vercel.app**

Can a model built only on public, keyless data nowcast Brazil's monthly
inflation (IPCA) better than the ~100 bank economists in the Banco Central's
Focus survey?

**Not on its own.** Over 130 out-of-sample months (Jan 2016 to Oct 2026), with
all forecasts frozen on the same date:

| Forecast | MAE (p.p.) | RMSE | Within 0.10 p.p. |
|---|---|---|---|
| Model (public data, v1.1) | 0.119 | 0.160 | 55% |
| **Focus median** | **0.081** | **0.105** | 69% |
| Focus Top 5 | 0.081 | 0.104 | 72% |
| Focus + model blend | 0.081 | 0.105 | 69% |
| IPCA-15 as-is | 0.155 | 0.219 | 53% |

- **Diebold-Mariano** rejects equal accuracy for model vs Focus (p = 0.002).
- **Forecast encompassing:** regressing the Focus error on (model − Focus)
  gives λ = 0.11 (p = 0.18). The model adds little the consensus didn't know.
- **Blend:** Focus + w·(model − Focus), with w fit on past months only (now
  about 0.11), edges Focus (MAE 0.0798 vs 0.0800 after its 24-month burn-in),
  not significantly (DM p = 0.65). This matches the literature: combinations
  are the realistic win.
- **Information ladder:** seasonality and lagged inflation alone give MAE 0.27.
  Adding the IPCA-15 halves it to 0.13. IPC-M, FX, Brent and tariff flags bring
  it to 0.124, and ANP pump prices to 0.119.
- **Fuel:** transport is still the largest source of error, but ANP's weekly
  pump survey cut its share of headline MAE from 0.084 to 0.069 p.p.
- **Uncertainty:** rolling conformal 80% bands are honest (82–86% coverage).
  The Focus forecaster spread correlates 0.38 with the size of the consensus
  miss, but read naively as a normal band it covers only 73%.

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
window. Transport and housing also see ANP pump-price changes. The headline is
the weighted sum of the group nowcasts. The 80% band is
split-conformal over the last 60 out-of-sample errors. A gradient-boosted
variant was tried and dropped: with ~100 training months it was worse
(MAE 0.19).

## Data (all keyless)

| Source | What |
|---|---|
| IBGE SIDRA (tables 1419, 7060, 1705, 7062) | IPCA and IPCA-15 by group, weights |
| BCB Olinda | Focus survey: daily monthly-IPCA medians, full panel and Top 5 |
| BCB SGS (1, 7453) | USD/BRL, FGV IPC-M |
| ANP weekly survey (semanal-brasil-desde-2013.xlsx) | Pump prices: gasoline, ethanol, diesel, LPG |
| IBGE calendar API (product 9256) | IPCA release dates, 2017 onward |
| FRED (DCOILBRENTEU) | Brent |
| ANEEL open data | Electricity tariff flags |

Each ANP week is used only 6 days after it ends. The cutoff moves to the day
before IBGE's release when that comes first (it did once, in Oct 2018). Tests
check both rules.

## Live record

`site/live_log.json` is append-only. Once a month's cutoff has passed, and
before IBGE publishes, the model nowcast, the Focus median and the blend are
frozen there with the model version; later runs only fill in the actual. The
first entry is Nov 2026 (model v1.0).

## What didn't help

Gradient boosting (MAE 0.189), item-level IPCA-15 features (0.130), a
structural item-by-item bottom-up model (0.127), and predicting the Focus error
directly (0.082 vs 0.081). Details are on the site.

## Further reading

- Garcia, Medeiros & Vasconcelos (2017), *Real-time inflation forecasting with
  high-dimensional models: the case of Brazil*, IJF.
  [preprint](https://www.econ.puc-rio.br/mgarcia/170424realtimeinflationforecasting.pdf)
- Boaretto & Medeiros (2023), *Forecasting inflation using disaggregates and
  machine learning*. [arXiv](https://arxiv.org/abs/2308.11173)
- Carlos & Marçal (2016), *Forecasting Brazilian inflation by its aggregate and
  disaggregated data*, Applied Economics.
- Banco Central, [Monetary Policy Report, Dec 2025](https://www.bcb.gov.br/content/ri/relatorioinflacao/202512/rpm202512b6p.pdf), ML box.
- Gaglianone (2017), [BCB WP 464](https://www.bcb.gov.br/pec/wps/ingl/wps464.pdf); [BCB WP 436](https://www.bcb.gov.br/pec/wps/ingl/wps436.pdf) on combining Focus forecasters.

Related tools: [python-bcb](https://github.com/wilsonfreitas/python-bcb),
[rbcb](https://github.com/wilsonfreitas/rbcb),
[sidrar](https://github.com/rpradosiqueira/sidrar).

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
nowcast/sources.py   fetchers (raw JSON in data/raw/; only the ANP cache is committed)
nowcast/dataset.py   panel, timing rules, features
nowcast/model.py     per-group ridge, expanding-window backtest
nowcast/evaluate.py  metrics, Diebold-Mariano, encompassing, conformal band
nowcast/report.py    writes site/data.json (incl. blend, bands, ablation)
nowcast/live.py      append-only live forecast log
site/                static page (Observable Plot), deployed on Vercel
```

MIT licensed. Not investment advice.
