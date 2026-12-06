"""One call that runs the full pipeline for a company: metrics -> score -> alerts -> AI signals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ai_engine import link_signals
from metrics import compute_metrics
from scoring import alerts, score_company

SCREEN_COLS = ["dscr", "interest_coverage", "debt_to_ebitda", "cash_ratio", "quick_ratio", "ocf_ratio",
               "defensive_interval_days", "altman_z", "altman_z_em", "ohlson_prob", "beneish_m", "sloan_ratio",
               "cf_accrual_ratio", "montier_c", "cfo_to_pat", "cfo_to_ebitda", "wc_days", "ccc",
               "runway_months", "roce", "roic", "piotroski_f"]


def run(d: pd.DataFrame, principal_basis: str = "gross") -> dict:
    m = compute_metrics(d, principal_basis)
    sc = score_company(m, d)
    al = alerts(m, d, sc["table"])
    sig = link_signals(m, d)
    return {"d": d, "m": m, "score": sc, "alerts": al, "signals": sig}


def screen_row(symbol: str, name: str, industry: str, res: dict) -> dict:
    m, sc = res["m"], res["score"]
    y = sc["latest"]
    row = {"symbol": symbol, "name": name, "industry": industry, "fy": y,
           "score": sc["score"], "decision": sc["band"][0],
           "high_alerts": sum(a["severity"] == "HIGH" for a in res["alerts"]),
           "risk_signals": sum(s["kind"] == "risk" for s in res["signals"]),
           "revenue_cr": res["d"].at[y, "revenue"] / 1e7}
    prev = sc["table"]["score"].iloc[-2] if len(sc["table"]) > 1 else np.nan
    row["score_change"] = sc["score"] - prev
    for c in SCREEN_COLS:
        row[c] = m.at[y, c]
    for p, v in sc["pillars"].items():
        row["P: " + p] = v
    return row
