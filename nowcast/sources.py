"""Fetch the public data the nowcast uses. Every source is keyless.

Raw responses are cached under data/raw/ as plain JSON so a run is reproducible
offline and the repository records exactly what the model saw.
"""

from __future__ import annotations

import csv
import io
import json
import time
from datetime import date
from pathlib import Path
from urllib.parse import quote

import requests

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
UA = {"User-Agent": "ipca-nowcast (open-source research project)"}
SAFE = "',$"

# IPCA groups, SIDRA classification 315. 7169 is the headline.
GROUPS = {
    "7169": "headline",
    "7170": "food",
    "7445": "housing",
    "7486": "household",
    "7558": "apparel",
    "7625": "transport",
    "7660": "health",
    "7712": "personal",
    "7766": "education",
    "7786": "communication",
}
GROUP_LABELS = {
    "headline": "Headline",
    "food": "Food & beverages",
    "housing": "Housing",
    "household": "Household articles",
    "apparel": "Apparel",
    "transport": "Transport",
    "health": "Health & personal care",
    "personal": "Personal expenses",
    "education": "Education",
    "communication": "Communication",
}

# (table, variable) pairs. IBGE split both series in 2020.
IPCA_TABLES = [("1419", "63", "66"), ("7060", "63", "66")]  # var. mensal, peso mensal
IPCA15_TABLES = [("1705", "355", "357"), ("7062", "355", "357")]


def _get(url: str, params: dict | None = None, tries: int = 4, headers: dict | None = None) -> requests.Response:
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA if headers is None else headers, timeout=90)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def _save(name: str, payload) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / name).write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def load(name: str):
    return json.loads((RAW / name).read_text())


def fetch_sidra(tables: list[tuple[str, str, str]], name: str) -> None:
    """Monthly change and weight for the headline and the 9 groups."""
    rows = []
    cats = ",".join(GROUPS)
    for table, var_change, var_weight in tables:
        for var in (var_change, var_weight):
            url = f"https://apisidra.ibge.gov.br/values/t/{table}/n1/all/v/{var}/p/all/c315/{cats}"
            data = _get(url).json()[1:]
            kind = "change" if var == var_change else "weight"
            for r in data:
                if r["V"] in ("...", "-", "X", ""):
                    continue
                rows.append(
                    {"month": r["D3C"], "group": GROUPS[r["D4C"]], "kind": kind, "value": float(r["V"])}
                )
    _save(name, rows)


def fetch_focus() -> None:
    """Daily Focus survey: median monthly IPCA forecast by reference month.

    Both the full panel (baseCalculo 0: all respondents' latest forecast) and the
    Top 5 (the five institutions with the best track record) are kept.
    """
    base = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
    out = {}
    for key, entity, extra in (
        ("all", "ExpectativaMercadoMensais", " and baseCalculo eq 0"),
        ("top5", "ExpectativasMercadoTop5Mensais", " and tipoCalculo eq 'C'"),
    ):
        rows, skip, page = [], 0, 20000
        while True:
            params = {
                "$filter": f"Indicador eq 'IPCA'{extra}",
                "$select": "Data,DataReferencia,Mediana,DesvioPadrao",
                "$orderby": "Data",
                "$top": page,
                "$skip": skip,
                "$format": "json",
            }
            # Olinda rejects '+' for spaces, so encode them as %20.
            query = "&".join(f"{k}={quote(str(v), safe=SAFE)}" for k, v in params.items())
            chunk = _get(f"{base}{entity}?{query}").json()["value"]
            rows += [[r["Data"], r["DataReferencia"], r["Mediana"], r["DesvioPadrao"]] for r in chunk]
            if len(chunk) < page:
                break
            skip += page
        out[key] = rows
    _save("focus.json", out)


def fetch_sgs(code: int, name: str, start: str = "01/01/2011") -> None:
    """A Banco Central time series (SGS), e.g. 1 = USD/BRL daily."""
    rows = []
    y0 = int(start[-4:])
    # SGS limits daily series to 10-year windows per request.
    for y in range(y0, date.today().year + 1, 9):
        params = {"formato": "json", "dataInicial": f"01/01/{y}", "dataFinal": f"31/12/{min(y + 8, date.today().year)}"}
        rows += _get(f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados", params).json()
    _save(name, [[r["data"], float(r["valor"])] for r in rows if r["valor"] not in ("", None)])


def fetch_brent() -> None:
    # FRED stalls on custom User-Agent strings; send the library default.
    r = _get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "DCOILBRENTEU"}, headers={})
    rows = []
    for rec in csv.DictReader(io.StringIO(r.text)):
        v = rec.get("DCOILBRENTEU") or rec.get("value")
        d = rec.get("observation_date") or rec.get("DATE")
        if v and v != ".":
            rows.append([d, float(v)])
    _save("brent.json", rows)


ANP_WEEKLY = (
    "https://www.gov.br/anp/pt-br/assuntos/precos-e-defesa-da-concorrencia/precos/"
    "precos-revenda-e-de-distribuicao-combustiveis/shlp/semanal/semanal-brasil-desde-2013.xlsx"
)
ANP_PRODUCTS = {"GASOLINA COMUM": "gasoline", "ETANOL HIDRATADO": "ethanol", "OLEO DIESEL": "diesel", "GLP": "lpg"}


def fetch_anp() -> None:
    """ANP weekly national average pump prices since 2013 (plain GET of a public file)."""
    import openpyxl  # only needed here

    content = _get(ANP_WEEKLY).content
    ws = openpyxl.load_workbook(io.BytesIO(content), read_only=True).worksheets[0]
    rows = []
    for r in ws.iter_rows(min_row=19, values_only=True):
        product = ANP_PRODUCTS.get(r[2] or "")
        if product and isinstance(r[5], (int, float)):
            rows.append([r[0].date().isoformat(), r[1].date().isoformat(), product, float(r[5])])
    _save("anp_weekly.json", rows)


def fetch_calendar() -> None:
    """IBGE release dates for IPCA (product 9256), Jan 2017 onward, incl. upcoming ones."""
    items = _get("https://servicodados.ibge.gov.br/api/v3/calendario/9256", {"qtd": 500}).json()["items"]
    rows = []
    for it in items:
        if it["ano_referencia_inicio"] and it["mes_referencia_inicio"]:
            d, t = it["data_divulgacao"].split()
            dd, mm, yy = d.split("/")
            rows.append([f"{it['ano_referencia_inicio']}-{it['mes_referencia_inicio']:02d}", f"{yy}-{mm}-{dd}"])
    _save("calendar.json", sorted(rows))


def fetch_tariff_flags() -> None:
    """ANEEL tariff flag per month (extra R$/MWh on every power bill)."""
    url = (
        "https://dadosabertos.aneel.gov.br/dataset/7f43a020-6dc5-44b8-80b4-d97eaa94436c/resource/"
        "0591b8f6-fe54-437b-b72b-1aa2efd46e42/download/bandeira-tarifaria-acionamento.csv"
    )
    text = _get(url).content.decode("utf-8", errors="replace")
    rows = []
    for rec in csv.DictReader(io.StringIO(text), delimiter=";"):
        value = rec["VlrAdicionalBandeira"].replace(".", "").replace(",", ".") or "0"
        rows.append([rec["DatCompetencia"][:7], rec["NomBandeiraAcionada"], float(value)])
    _save("tariff_flags.json", rows)


def fetch_all() -> None:
    steps = [
        ("IPCA by group (IBGE)", lambda: fetch_sidra(IPCA_TABLES, "ipca.json")),
        ("IPCA-15 by group (IBGE)", lambda: fetch_sidra(IPCA15_TABLES, "ipca15.json")),
        ("Focus survey (BCB)", fetch_focus),
        ("USD/BRL (BCB)", lambda: fetch_sgs(1, "usdbrl.json")),
        # IPC-M: FGV's consumer index inside the IGP-M, 21st of m-1 to 20th of m,
        # released in the last days of m, i.e. before the IPCA.
        ("IPC-M (FGV via BCB)", lambda: fetch_sgs(7453, "ipcm.json")),
        ("Brent (FRED)", fetch_brent),
        ("Pump prices (ANP)", fetch_anp),
        ("Release calendar (IBGE)", fetch_calendar),
        ("Tariff flags (ANEEL)", fetch_tariff_flags),
    ]
    for label, fn in steps:
        t0 = time.time()
        try:
            fn()
            print(f"  {label:<26} {time.time() - t0:5.1f}s")
        except requests.RequestException as e:
            # Keep the cached copy; the run uses the last good snapshot.
            print(f"  {label:<26} FAILED ({type(e).__name__}); using cached data")
