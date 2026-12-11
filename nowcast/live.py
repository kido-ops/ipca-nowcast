"""Append-only log of real-time forecasts.

The backtest is a simulation: it is honest about timing, but the code that
produced it was written after the fact. The live log is the real test. Once a
month's cutoff has passed, and before IBGE publishes that month's IPCA, the
model's nowcast and the Focus median are written to site/live_log.json and
never edited again. When the IPCA comes out only `actual` is filled in. Git
history is the audit trail.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "site" / "live_log.json"
FROZEN = ("month", "frozen_at", "cutoff", "model_version", "model", "band80", "focus", "focus_top5", "blend")


def load() -> list[dict]:
    return json.loads(LOG.read_text()) if LOG.exists() else []


def update(nxt: dict | None, actuals: dict[str, float], model_version: str, today: date | None = None) -> list[dict]:
    """Freeze `nxt` if its cutoff has passed; fill in published actuals."""
    today = today or date.today()
    log = load()
    months = {e["month"] for e in log}
    if (
        nxt
        and nxt["month"] not in months
        and nxt["month"] not in actuals
        and today >= date.fromisoformat(nxt["cutoff"])
        and nxt["focus"] is not None
    ):
        log.append(
            {
                "month": nxt["month"],
                "frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                "cutoff": nxt["cutoff"],
                "model_version": model_version,
                "model": nxt["model"],
                "band80": nxt["band80"],
                "focus": nxt["focus"],
                "focus_top5": nxt["focus_top5"],
                "blend": nxt.get("blend"),
                "actual": None,
            }
        )
    for e in log:
        if e["actual"] is None and e["month"] in actuals:
            e["actual"] = actuals[e["month"]]
    log.sort(key=lambda e: e["month"])
    LOG.write_text(json.dumps(log, indent=1))
    return log
