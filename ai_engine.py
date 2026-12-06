"""
AI layer - three components that go beyond describing ratios:

1. Signal linker   : connects several metrics into known credit-risk patterns
                     (e.g. profit up + CFO down + debtor days up = possible revenue-recognition
                     aggressiveness). Deterministic, explainable, testable.
2. Peer anomaly    : machine-learning outlier detection (Isolation Forest) across the screened
                     universe + robust sector z-scores, to show where a borrower is unusual vs peers.
3. LLM credit memo : a large language model (Claude via Anthropic API) writes a credit-analyst memo
                     using ONLY the computed fact sheet. A grounding check then verifies that every
                     number in the memo exists in the fact sheet (reliability control required by
                     the project brief). Falls back to a template memo if no API key is set.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from metrics import METRIC_INFO, fmt


# --------------------------------------------------------------------------- 1. signal linker
def link_signals(m: pd.DataFrame, d: pd.DataFrame) -> list[dict]:
    yrs = list(m.index)
    if len(yrs) < 2:
        return []
    y, p = yrs[-1], yrs[-2]
    g = lambda k, yr=y: m.at[yr, k]
    dv = lambda k, yr=y: d.at[yr, k]
    gr = lambda k: (dv(k) / dv(k, p) - 1) if dv(k, p) not in (0, np.nan) and pd.notna(dv(k, p)) and dv(k, p) != 0 else np.nan
    out = []

    def add(kind, title, evidence, meaning, investigate):
        out.append(dict(kind=kind, title=title, evidence=evidence, meaning=meaning, investigate=investigate))

    ni_g, cfo_g, rev_g, debt_g = gr("net_income"), gr("cfo"), gr("revenue"), gr("total_debt")
    dso_ch = g("dso") - g("dso", p)
    dio_ch = g("dio") - g("dio", p)
    dpo_ch = g("dpo") - g("dpo", p)
    wc_ch = g("wc_days") - g("wc_days", p)

    if pd.notna(ni_g) and pd.notna(cfo_g) and ni_g > 0 and cfo_g < 0 and dso_ch > 5:
        add("risk", "Paper profits – revenue may be booked before cash is collected",
            [f"Net profit {ni_g*100:+.0f}% YoY", f"Operating cash flow {cfo_g*100:+.0f}% YoY", f"Debtor days {dso_ch:+.0f}"],
            "Rising profit with falling cash and slower collections is the classic pattern behind aggressive revenue recognition or channel stuffing.",
            "Ageing of receivables, top-10 customer concentration, related-party sales, credit notes after year-end.")
    if pd.notna(dio_ch) and dio_ch > 15 and pd.notna(rev_g) and rev_g < 0.05:
        add("risk", "Inventory piling up while sales stall",
            [f"Inventory days {dio_ch:+.0f}", f"Revenue growth {rev_g*100:+.1f}%"],
            "Stock is building faster than demand – risk of write-downs and cash being trapped in inventory.",
            "Inventory ageing, finished-goods vs raw-material mix, provisioning policy, drawing-power statements.")
    if pd.notna(wc_ch) and wc_ch > 10 and pd.notna(debt_g) and debt_g > 0.15 and pd.notna(g("cfo_to_pat")) and g("cfo_to_pat") < 1:
        add("risk", "Borrowing to fund working capital",
            [f"Working-capital days {wc_ch:+.0f}", f"Total debt {debt_g*100:+.0f}%", f"CFO/PAT {g('cfo_to_pat'):.2f}x"],
            "Debt is rising to finance cash stuck in receivables/inventory rather than productive assets – a common precursor to liquidity stress.",
            "Utilisation of working-capital limits, stock & debtor statements, end-use of recent borrowings.")
    if pd.notna(dpo_ch) and dpo_ch > 20 and pd.notna(g("quick_ratio")) and g("quick_ratio") < g("quick_ratio", p):
        add("risk", "Stretching suppliers to hold liquidity together",
            [f"Creditor days {dpo_ch:+.0f}", f"Quick ratio {g('quick_ratio', p):.2f}x → {g('quick_ratio'):.2f}x"],
            "Paying suppliers later while liquid cover falls often signals hidden cash stress; supplier credit can be withdrawn suddenly.",
            "Supplier ageing, MSME dues disclosures, any supplier-finance / reverse-factoring arrangements.")
    if (pd.notna(g("bm_aqi")) and g("bm_aqi") > 1.2) or (pd.notna(g("bm_depi")) and g("bm_depi") > 1.2):
        add("risk", "Possible capitalisation of expenses or slower depreciation",
            [f"Asset-quality index {fmt(g('bm_aqi'), 'n')}", f"Depreciation index {fmt(g('bm_depi'), 'n')}"],
            "More costs are sitting on the balance sheet as 'other' assets or being depreciated more slowly, which flatters profit.",
            "Capital work-in-progress, capitalised R&D/borrowing costs, changes in useful-life estimates.")
    if pd.notna(g("bm_sgi")) and g("bm_sgi") > 1.25 and pd.notna(g("beneish_m")) and g("beneish_m") > -2.22:
        add("risk", "High growth under earnings pressure",
            [f"Sales growth index {g('bm_sgi'):.2f}", f"Beneish M {g('beneish_m'):.2f}"],
            "Fast-growing firms face pressure to sustain growth; combined with an elevated M-score this warrants a forensic look.",
            "Quarterly revenue phasing, Q4 spikes, auditor remarks (CARO / emphasis of matter).")
    cod = dv("interest") / dv("total_debt") if dv("total_debt") > 0 else np.nan
    if pd.notna(cod) and pd.notna(g("roce")) and g("roce") < cod and dv("total_debt") > 0:
        add("risk", "Returns below cost of debt",
            [f"ROCE {g('roce')*100:.1f}%", f"Implied cost of debt {cod*100:.1f}%"],
            "Every rupee borrowed earns less than it costs – leverage is destroying value and repayment depends on refinancing.",
            "Project-wise returns, refinancing schedule, asset monetisation plans.")
    if (pd.notna(debt_g) and debt_g < -0.05 and pd.notna(g("dscr")) and pd.notna(g("dscr", p))
            and g("dscr") > g("dscr", p) and pd.notna(g("cfo_to_pat")) and g("cfo_to_pat") >= 1):
        add("positive", "Self-funded deleveraging",
            [f"Total debt {debt_g*100:+.0f}%", f"DSCR {fmt(g('dscr', p), 'x')} → {fmt(g('dscr'), 'x')}", f"CFO/PAT {g('cfo_to_pat'):.2f}x"],
            "Debt is being repaid from genuine operating cash – credit profile improving.",
            "Confirm no off-balance-sheet debt or guarantees replaced on-book borrowing.")
    if pd.notna(g("cash_ratio")) and g("cash_ratio") > 1 and dv("total_debt") < 0.25 * max(dv("ebitda"), 1):
        add("positive", "Cash-rich, lightly leveraged balance sheet",
            [f"Cash ratio {g('cash_ratio'):.2f}x", f"Debt/EBITDA {fmt(g('debt_to_ebitda'), 'x')}"],
            "Strong buffers; credit risk mainly from business, not balance sheet.",
            "Whether cash is freely available (not pledged / in subsidiaries abroad).")
    return out


# --------------------------------------------------------------------------- 2. peer anomaly
ANOMALY_FEATURES = ["dscr_c", "quick_ratio", "ocf_ratio", "altman_z_em", "ohlson_prob", "beneish_m",
                    "sloan_ratio", "cfo_to_pat_c", "wc_days", "roce", "debt_to_ebitda_c"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["dscr_c"] = x["dscr"].replace(np.inf, 10).clip(-5, 10)
    x["cfo_to_pat_c"] = x["cfo_to_pat"].clip(-3, 5)
    x["debt_to_ebitda_c"] = x["debt_to_ebitda"].clip(-5, 15)
    return x


def isolation_forest(screen: pd.DataFrame) -> pd.Series:
    """Anomaly score per company (higher = more unusual) using sklearn IsolationForest."""
    from sklearn.ensemble import IsolationForest
    x = _prep(screen)[ANOMALY_FEATURES]
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.fillna(x.median())
    x = (x - x.median()) / (x.quantile(0.75) - x.quantile(0.25)).replace(0, 1)
    if len(x) < 10:
        return pd.Series(np.nan, index=screen.index)
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=42).fit(x.clip(-10, 10))
    return pd.Series(-iso.score_samples(x.clip(-10, 10)), index=screen.index)


def peer_position(row: pd.Series, peers: pd.DataFrame) -> pd.DataFrame:
    """Robust z-score (median/MAD) of the company vs its sector peers for key metrics."""
    keys = ["dscr", "quick_ratio", "ocf_ratio", "altman_z_em", "beneish_m", "sloan_ratio",
            "cfo_to_pat", "wc_days", "roce", "debt_to_ebitda"]
    rows = []
    for k in keys:
        s = peers[k].replace([np.inf, -np.inf], np.nan).dropna()
        v = row.get(k, np.nan)
        if len(s) < 3 or pd.isna(v) or np.isinf(v):
            continue
        med = s.median()
        mad = (s - med).abs().median() * 1.4826 or s.std() or 1
        z = (v - med) / mad
        hib = METRIC_INFO[k][4]
        good = (z > 0) if hib else (z < 0) if hib is False else None
        rows.append({"metric": METRIC_INFO[k][0], "company": v, "sector_median": med, "robust_z": z,
                     "kind": METRIC_INFO[k][5], "unusual": abs(z) > 2,
                     "direction": "better" if good else "worse"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. LLM memo
def fact_sheet(name, symbol, industry, d, m, sc, alerts_, signals, peer_df=None) -> dict:
    y = sc["latest"]
    years = list(m.index)[-4:]
    keys = ["dscr", "interest_coverage", "debt_to_ebitda", "cash_ratio", "quick_ratio", "ocf_ratio",
            "defensive_interval_days", "altman_z_em", "ohlson_prob", "beneish_m", "sloan_ratio",
            "cf_accrual_ratio", "montier_c", "cfo_to_pat", "cfo_to_ebitda", "wc_days", "ccc", "dso",
            "dio", "dpo", "roce", "roic", "piotroski_f", "runway_months"]
    hist = {}
    for k in keys:
        hist[METRIC_INFO.get(k, (k,))[0]] = {str(yr): fmt(m.at[yr, k], METRIC_INFO[k][5]) if k in METRIC_INFO else
                                             round(float(m.at[yr, k]), 2) for yr in years}
    fin = {}
    for k, lab in [("revenue", "Revenue"), ("ebitda", "EBITDA"), ("net_income", "Net profit"),
                   ("cfo", "Operating cash flow"), ("total_debt", "Total debt"), ("cash_sti", "Cash + ST investments")]:
        fin[lab + " (INR cr)"] = {str(yr): round(float(d.at[yr, k]) / 1e7, 0) for yr in years}
    fs = {
        "borrower": f"{name} (NSE: {symbol})", "sector": industry, "latest_fiscal_year": str(y),
        "credit_early_warning_score": round(float(sc["score"]), 0),
        "recommendation": sc["band"][1],
        "pillar_scores": {k: (round(float(v), 0) if pd.notna(v) else None) for k, v in sc["pillars"].items()},
        "knockout_rules_triggered": sc["knockouts"],
        "financials": fin, "metrics": hist,
        "alerts": [f"[{a['severity']}] {a['message']}" for a in alerts_],
        "linked_signals": [{"pattern": s["title"], "evidence": s["evidence"]} for s in signals],
    }
    if peer_df is not None and len(peer_df):
        fs["peer_outliers"] = [f"{r.metric}: company {fmt(r.company, r.kind)} vs sector median "
                               f"{fmt(r.sector_median, r.kind)} ({r.direction})"
                               for r in peer_df[peer_df.unusual].itertuples()]
    return fs


SYSTEM_PROMPT = """You are a senior credit analyst at an Indian bank writing an internal credit memo.
Rules:
- Use ONLY the numbers in the FACT SHEET. Never introduce figures, news, ratings or facts that are not in it.
- Quote numbers exactly as written in the fact sheet.
- Connect signals: explain which metrics reinforce or contradict each other, not just what each ratio means.
- Be decisive and practical. Write for a loan officer who has 60 seconds.
Output markdown with exactly these sections:
### Verdict
(one sentence: recommendation + the single biggest reason)
### Repayment capacity
### Liquidity & distress
### Earnings quality (are the profits real?)
### Key risks connected
(2-4 bullets, each linking at least two metrics)
### Suggested covenants / conditions
(3-5 bullets, with numeric triggers drawn from the fact sheet levels)
### Investigate before sanction
(3-5 bullets)"""


def llm_memo(facts: dict, api_key: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Returns (memo_markdown, engine_used)."""
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return template_memo(facts), "Rule-based template (no API key set)"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        msg = client.messages.create(
            model=model, max_tokens=1500, system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "FACT SHEET (JSON):\n" + json.dumps(facts, indent=1, default=str)}])
        return msg.content[0].text, f"LLM: {model}"
    except Exception as e:
        return template_memo(facts) + f"\n\n_LLM call failed ({e}); template memo shown._", "Rule-based template (LLM error)"


def template_memo(f: dict) -> str:
    al = f["alerts"] or ["No rule-based alerts triggered."]
    sig = f["linked_signals"]
    lines = [f"### Verdict", f"**{f['recommendation']}** – Credit Early-Warning Score {f['credit_early_warning_score']:.0f}/100 "
             f"for FY{f['latest_fiscal_year']}.", ""]
    weakest = sorted([(v, k) for k, v in f["pillar_scores"].items() if v is not None])[:2]
    strongest = sorted([(v, k) for k, v in f["pillar_scores"].items() if v is not None])[-2:]
    lines += ["### Score drivers",
              "Weakest pillars: " + ", ".join(f"{k} ({v:.0f})" for v, k in weakest) + ".",
              "Strongest pillars: " + ", ".join(f"{k} ({v:.0f})" for v, k in strongest) + ".", ""]
    if f["knockout_rules_triggered"]:
        lines += ["### Knock-out rules", *[f"- {k}" for k in f["knockout_rules_triggered"]], ""]
    lines += ["### Alerts", *[f"- {a}" for a in al[:8]], ""]
    if sig:
        lines += ["### Connected signals", *[f"- **{s['pattern']}** – " + "; ".join(s["evidence"]) for s in sig], ""]
    return "\n".join(lines)


_num = re.compile(r"-?\d[\d,]*\.?\d*")


def grounding_check(memo: str, facts: dict) -> dict:
    """Every number in the memo should appear in the fact sheet (years and small counts ignored)."""
    fact_text = json.dumps(facts, default=str)
    fact_nums = set()
    for n in _num.findall(fact_text):
        try:
            fact_nums.add(round(float(n.replace(",", "")), 2))
        except ValueError:
            pass
    found, unsupported = [], []
    for n in _num.findall(memo):
        try:
            v = float(n.replace(",", ""))
        except ValueError:
            continue
        if abs(v) <= 10 and float(v).is_integer():   # list numbering, counts, section numbers
            continue
        if 1990 <= v <= 2100 and float(v).is_integer():  # years
            continue
        ok = any(abs(v - fnum) <= max(0.011, abs(fnum) * 0.005) for fnum in fact_nums)
        (found if ok else unsupported).append(n)
    total = len(found) + len(unsupported)
    return {"checked": total, "grounded": len(found), "unsupported": unsupported,
            "pct": 100.0 if total == 0 else 100 * len(found) / total}
