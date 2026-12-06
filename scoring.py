"""
Credit Early-Warning Score (CEWS) - the project's own metric.

0-100, higher = safer borrower. Six pillars weighted to reflect what a lender relies on most:
repayment capacity first, then liquidity and distress, then earnings quality (are the numbers
real?), working-capital trend and returns.

Each metric is mapped to 0-100 with a linear scale between a "bad" and a "good" anchor
(anchors come from common covenant levels and the published cut-offs of each model).
Hard "knock-out" rules then cap the score when a single red flag should override averages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PILLARS = {
    "Debt service capacity": 0.25,
    "Liquidity": 0.20,
    "Distress risk": 0.20,
    "Earnings quality": 0.15,
    "Working capital & cash": 0.10,
    "Returns & strength": 0.10,
}

# metric -> (pillar, bad anchor, good anchor)
SCALES = {
    "dscr": ("Debt service capacity", 0.8, 2.5),
    "interest_coverage": ("Debt service capacity", 1.0, 6.0),
    "debt_to_ebitda": ("Debt service capacity", 5.0, 1.0),
    "cash_ratio": ("Liquidity", 0.05, 0.6),
    "quick_ratio": ("Liquidity", 0.5, 1.2),
    "ocf_ratio": ("Liquidity", 0.0, 0.6),
    "defensive_interval_days": ("Liquidity", 20, 120),
    "altman_z_em": ("Distress risk", 3.5, 6.5),
    "ohlson_prob": ("Distress risk", 0.5, 0.05),
    "beneish_m": ("Earnings quality", -1.5, -2.6),
    "sloan_pos": ("Earnings quality", 0.15, 0.0),
    "cfo_to_pat": ("Earnings quality", 0.4, 1.1),
    "montier_c": ("Earnings quality", 5, 1),
    "cfo_to_ebitda": ("Working capital & cash", 0.3, 0.85),
    "wc_days_change": ("Working capital & cash", 30, 0),
    "runway_score_input": ("Working capital & cash", 6, 24),
    "roce": ("Returns & strength", 0.05, 0.20),
    "piotroski_f": ("Returns & strength", 2, 8),
}

BANDS = [
    (70, "LEND", "Lend on standard terms", "#1a7f37"),
    (55, "LEND+COVENANTS", "Lend with tighter covenants / security", "#9a6700"),
    (40, "WATCH", "Watch-list – enhanced due diligence", "#bc4c00"),
    (-1, "DECLINE", "Decline or escalate to credit committee", "#cf222e"),
]


def _scale(v, bad, good):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if np.isinf(v):
        return 100.0 if (good > bad) == (v > 0) else 0.0
    t = (v - bad) / (good - bad)
    return float(np.clip(t, 0, 1) * 100)


def _inputs(m: pd.DataFrame) -> pd.DataFrame:
    x = m.copy()
    x["sloan_pos"] = x["sloan_ratio"].clip(lower=0)
    x["wc_days_change"] = (x["wc_days"] - x["wc_days"].shift(1)).clip(lower=0)
    x.loc[x["data_warning"] != "", "wc_days_change"] = np.nan
    x["runway_score_input"] = x["runway_months"]
    # negative EBITDA makes Debt/EBITDA meaningless -> worst score
    x.loc[x["debt_to_ebitda"] < 0, "debt_to_ebitda"] = 99
    return x


def score_company(m: pd.DataFrame, d: pd.DataFrame) -> dict:
    """Return per-year score table, pillar scores, decision and knock-outs for the latest year."""
    x = _inputs(m)
    rows = []
    for yr in x.index:
        r = {"year": yr}
        pill = {p: [] for p in PILLARS}
        for k, (p, bad, good) in SCALES.items():
            s = _scale(x.at[yr, k], bad, good)
            r[f"s_{k}"] = s
            if not np.isnan(s):
                pill[p].append(s)
        avail = {p: np.mean(v) for p, v in pill.items() if v}
        for p in PILLARS:
            r[p] = avail.get(p, np.nan)
        wsum = sum(PILLARS[p] for p in avail)
        raw = sum(PILLARS[p] * avail[p] for p in avail) / wsum if wsum else np.nan
        r["raw_score"] = raw
        r["coverage"] = wsum
        rows.append(r)
    tbl = pd.DataFrame(rows).set_index("year")

    # knock-outs (applied each year)
    caps, notes = [], []
    for yr in tbl.index:
        cap, why = 100, []
        dscr = m.at[yr, "dscr"]
        if pd.notna(dscr) and not np.isinf(dscr) and dscr < 1.0:
            cap = min(cap, 54); why.append("DSCR below 1.0x – cash does not cover debt service")
        if (pd.notna(m.at[yr, "altman_z_em"]) and m.at[yr, "altman_z_em"] < 4.15
                and pd.notna(m.at[yr, "ohlson_prob"]) and m.at[yr, "ohlson_prob"] > 0.5):
            cap = min(cap, 39); why.append("Both Altman Z'' and Ohlson in distress zone")
        bm, sl, cp = m.at[yr, "beneish_m"], m.at[yr, "sloan_ratio"], m.at[yr, "cfo_to_pat"]
        if pd.notna(bm) and bm > -1.78 and ((pd.notna(sl) and sl > 0.10) or (pd.notna(cp) and cp < 0.5)):
            cap = min(cap, 54); why.append("Beneish M-score above -1.78 backed by high accruals – forensic review")
        rw = m.at[yr, "runway_months"]
        if pd.notna(rw) and not np.isinf(rw) and rw < 12:
            cap = min(cap, 54); why.append(f"Cash runway only {rw:.0f} months")
        if m.at[yr, "data_warning"]:
            cap = min(cap, 69); why.append("Reported figures distorted by held-for-sale assets – manual review before standard terms")
        if d.at[yr, "equity"] < 0:
            cap = min(cap, 39); why.append("Negative net worth")
        caps.append(cap); notes.append(why)
    tbl["cap"] = caps
    tbl["knockouts"] = notes
    tbl["score"] = np.minimum(tbl["raw_score"], tbl["cap"])

    latest = tbl.index.max()
    sc = tbl.at[latest, "score"]
    band = band_for(sc)
    return {"table": tbl, "latest": latest, "score": sc, "band": band,
            "pillars": {p: tbl.at[latest, p] for p in PILLARS},
            "knockouts": tbl.at[latest, "knockouts"]}


def band_for(sc):
    if sc is None or np.isnan(sc):
        return ("N/A", "Insufficient data", "#6e7781")
    for lo, code, text, col in BANDS:
        if sc >= lo:
            return (code, text, col)


# --------------------------------------------------------------------------- alerts
def alerts(m: pd.DataFrame, d: pd.DataFrame, tbl: pd.DataFrame) -> list[dict]:
    """Rule-based early-warning alerts on the latest year (with YoY trend checks)."""
    out = []
    yrs = list(m.index)
    y = yrs[-1]
    py = yrs[-2] if len(yrs) > 1 else None
    g = lambda k, yr=y: m.at[yr, k] if yr is not None else np.nan

    def add(sev, area, msg):
        out.append({"severity": sev, "area": area, "message": msg})

    dscr = g("dscr")
    if pd.notna(dscr) and not np.isinf(dscr):
        if dscr < 1.0:
            add("HIGH", "Debt service", f"DSCR {dscr:.2f}x is below 1.0x: operating cash does not cover interest + principal.")
        elif dscr < 1.25:
            add("MEDIUM", "Debt service", f"DSCR {dscr:.2f}x is below a typical 1.25x covenant floor.")
        if py and pd.notna(g("dscr", py)) and not np.isinf(g("dscr", py)) and dscr < 0.75 * g("dscr", py):
            add("MEDIUM", "Debt service", f"DSCR fell from {g('dscr', py):.2f}x to {dscr:.2f}x in one year.")
    if pd.notna(g("quick_ratio")) and g("quick_ratio") < 0.7:
        add("MEDIUM", "Liquidity", f"Quick ratio {g('quick_ratio'):.2f}x – limited liquid cover for current liabilities.")
    if pd.notna(g("ocf_ratio")) and g("ocf_ratio") < 0:
        add("HIGH", "Liquidity", "Operating cash flow is negative.")
    if pd.notna(g("defensive_interval_days")) and g("defensive_interval_days") < 30:
        add("MEDIUM", "Liquidity", f"Defensive interval only {g('defensive_interval_days'):.0f} days.")
    z = g("altman_z_em")
    if pd.notna(z):
        if z < 4.15:
            add("HIGH", "Distress", f"Altman Z'' {z:.2f} is in the distress zone (<4.15).")
        elif z < 5.85:
            add("LOW", "Distress", f"Altman Z'' {z:.2f} is in the grey zone (4.15–5.85).")
    if pd.notna(g("ohlson_prob")) and g("ohlson_prob") > 0.3:
        add("HIGH" if g("ohlson_prob") > 0.5 else "MEDIUM", "Distress",
            f"Ohlson default probability {g('ohlson_prob')*100:.0f}%.")
    bm = g("beneish_m")
    if pd.notna(bm) and bm > -1.78:
        add("HIGH", "Earnings quality", f"Beneish M-score {bm:.2f} above -1.78 threshold – possible earnings manipulation.")
    elif pd.notna(bm) and bm > -2.22:
        add("LOW", "Earnings quality", f"Beneish M-score {bm:.2f} in grey zone (-2.22 to -1.78).")
    if pd.notna(g("sloan_ratio")) and g("sloan_ratio") > 0.10:
        add("MEDIUM", "Earnings quality", f"Sloan ratio {g('sloan_ratio')*100:.1f}% – profits running ahead of cash.")
    if pd.notna(g("montier_c")) and g("montier_c") >= 4:
        add("MEDIUM", "Earnings quality", f"Montier C-score {g('montier_c'):.0f}/6 – several creative-accounting flags.")
    if pd.notna(g("cfo_to_pat")) and d.at[y, "net_income"] > 0 and g("cfo_to_pat") < 0.6:
        add("MEDIUM", "Earnings quality", f"Only {g('cfo_to_pat')*100:.0f}% of reported profit converted to operating cash.")
    if m.at[y, "data_warning"]:
        add("LOW", "Data quality", m.at[y, "data_warning"] + ". Working-capital trend alerts suppressed.")
    elif py:
        ch = g("wc_days") - g("wc_days", py)
        if pd.notna(ch) and ch > 15:
            add("MEDIUM", "Working capital", f"Working-capital days up {ch:.0f} days YoY – cash getting locked in operations.")
        ch = g("dso") - g("dso", py)
        if pd.notna(ch) and ch > 10:
            add("LOW", "Working capital", f"Debtor days up {ch:.0f} days YoY – slower collections.")
    rw = g("runway_months")
    if pd.notna(rw) and not np.isinf(rw):
        add("HIGH" if rw < 12 else "MEDIUM", "Cash burn", f"Free cash flow negative; runway ≈ {rw:.0f} months at current burn.")
    if pd.notna(g("piotroski_f")) and g("piotroski_f") <= 3:
        add("MEDIUM", "Strength", f"Piotroski F-score {g('piotroski_f'):.0f}/9 – weak and deteriorating fundamentals.")
    if py and pd.notna(tbl.at[y, "score"]) and pd.notna(tbl.at[py, "score"]) and tbl.at[y, "score"] < tbl.at[py, "score"] - 10:
        add("HIGH", "Trend", f"Credit score fell {tbl.at[py, 'score'] - tbl.at[y, 'score']:.0f} points YoY.")
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    return sorted(out, key=lambda a: order[a["severity"]])
