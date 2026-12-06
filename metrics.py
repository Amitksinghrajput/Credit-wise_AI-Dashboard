"""
Metrics engine for a credit analyst.

Every metric is computed per fiscal year from the standardised statement table produced by
data_layer.py. Formulas are written out in METRIC_INFO so the dashboard and the Excel export
can show exactly how each number was built.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INDIA_TAX = 0.2517            # default effective tax rate if not derivable
USD_INR = 84.0                # for Ohlson size term (TA in USD mn)
GNP_PRICE_INDEX = 540.0       # US GNP deflator, 1968 = 100 (approx. current level) - Ohlson size adj.


def _div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((b == 0) | np.isnan(b), np.nan, a / b)
    return r


PRINCIPAL_BASES = {
    "gross": "Gross long-term debt repaid (conservative – includes prepayments/refinancing)",
    "net": "Net long-term debt reduction (repayments not refinanced by new borrowing)",
    "current_maturity": "Prior-year current debt (scheduled maturities proxy)",
}


def compute_metrics(d: pd.DataFrame, principal_basis: str = "gross") -> pd.DataFrame:
    d = d.sort_index()
    p = d.shift(1)  # prior year
    m = pd.DataFrame(index=d.index)

    # ---------------- Tier 1: liquidity
    m["cash_ratio"] = _div(d["cash_sti"], d["current_liabilities"])
    m["quick_ratio"] = _div(d["cash_sti"] + d["receivables"], d["current_liabilities"])
    m["current_ratio"] = _div(d["current_assets"], d["current_liabilities"])
    m["ocf_ratio"] = _div(d["cfo"], d["current_liabilities"])
    daily_cash_opex = (d["revenue"] - d["ebitda"]) / 365.0
    m["defensive_interval_days"] = _div(d["cash_sti"] + d["receivables"], daily_cash_opex)

    # ---------------- Tier 1: debt repayment capacity
    # Indian bank convention: (PAT + Depreciation + Interest) / (Interest + Principal repayment)
    if principal_basis == "net":
        principal = (d["lt_debt_payments"] - d["lt_debt_issuance"]).clip(lower=0)
    elif principal_basis == "current_maturity":
        principal = p["current_debt"].fillna(0)
    else:
        principal = d["lt_debt_payments"].where(d["lt_debt_payments"] > 0, d["debt_repayment"]).fillna(0)
    m["principal_due"] = principal
    m["dscr"] = _div(d["net_income"] + d["dep"] + d["interest"], d["interest"] + principal)
    m.loc[(d["interest"] + principal) == 0, "dscr"] = np.inf  # debt-free / nothing to service
    m["interest_coverage"] = _div(d["ebit"], d["interest"])
    m["debt_to_ebitda"] = _div(d["total_debt"], d["ebitda"])
    m["net_debt_to_ebitda"] = _div(d["total_debt"] - d["cash_sti"], d["ebitda"])

    # ---------------- Tier 1: distress - Altman
    ta, tl = d["total_assets"], d["total_liabilities"]
    wc = d["current_assets"] - d["current_liabilities"]
    x1, x2, x3 = _div(wc, ta), _div(d["retained_earnings"], ta), _div(d["ebit"], ta)
    mcap = d["price"] * d["shares"]
    m["market_cap"] = mcap
    m["altman_z"] = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * _div(mcap, tl) + 1.0 * _div(d["revenue"], ta)
    m["altman_z_em"] = 3.25 + 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * _div(d["equity"], tl)

    # ---------------- Tier 1: distress - Ohlson O-score
    size = np.log(np.clip(ta / USD_INR / 1e6, 1e-6, None) / (GNP_PRICE_INDEX / 100.0))
    ni, ni_p = d["net_income"], p["net_income"]
    ffo = d["net_income"] + d["dep"]
    o = (-1.32 - 0.407 * size + 6.03 * _div(tl, ta) - 1.43 * _div(wc, ta)
         + 0.0757 * _div(d["current_liabilities"], d["current_assets"])
         - 1.72 * (tl > ta).astype(float) - 2.37 * _div(ni, ta) - 1.83 * _div(ffo, tl)
         + 0.285 * ((ni < 0) & (ni_p < 0)).astype(float)
         - 0.521 * _div(ni - ni_p, ni.abs() + ni_p.abs()))
    m["ohlson_o"] = o
    m["ohlson_prob"] = 1 / (1 + np.exp(-o))

    # ---------------- Tier 2: cash burn / runway
    burn = (-d["fcf"]).clip(lower=0)
    m["monthly_burn"] = burn / 12
    m["runway_months"] = np.where(burn > 0, _div(d["cash_sti"], burn / 12), np.inf)
    m["cash_burn_ratio"] = _div(burn, d["cash_sti"])

    # ---------------- Tier 2: working capital efficiency
    m["dso"] = _div(d["receivables"], d["revenue"]) * 365
    m["dio"] = _div(d["inventory"], d["cogs"]) * 365
    m["dpo"] = _div(d["payables"], d["cogs"]) * 365
    m["ccc"] = m["dso"].fillna(0) + m["dio"].fillna(0) - m["dpo"].fillna(0)
    op_wc = (d["current_assets"] - d["cash_sti"] - d["assets_hfs"]) - (d["current_liabilities"] - d["current_debt"])
    m["wc_days"] = _div(op_wc, d["revenue"]) * 365
    m["cfo_to_revenue"] = _div(d["cfo"], d["revenue"])
    m["cfo_to_ebitda"] = _div(d["cfo"], d["ebitda"])
    m["cfo_to_pat"] = _div(d["cfo"], d["net_income"])

    # ---------------- Tier 2: earnings quality
    noa = (ta - d["cash_sti"]) - (tl - d["total_debt"])
    noa_p = noa.shift(1)
    avg_noa = (noa + noa_p) / 2
    m["noa"] = noa
    m["noa_to_lag_assets"] = _div(noa, p["total_assets"])
    m["sloan_ratio"] = _div(d["net_income"] - d["cfo"] - d["cfi"], ta)
    m["bs_accrual_ratio"] = _div(noa - noa_p, avg_noa)
    m["cf_accrual_ratio"] = _div(d["net_income"] - (d["cfo"] + d["cfi"]), avg_noa)

    # Beneish M-score (8 variables)
    dsri = _div(_div(d["receivables"], d["revenue"]), _div(p["receivables"], p["revenue"]))
    gmi = _div(_div(p["gross_profit"], p["revenue"]), _div(d["gross_profit"], d["revenue"]))
    aq = lambda x: 1 - _div(x["current_assets"] + x["net_ppe"] + x["lt_investments"], x["total_assets"])
    aqi = _div(aq(d), aq(p))
    sgi = _div(d["revenue"], p["revenue"])
    deprate = lambda x: _div(x["dep"], x["dep"] + x["net_ppe"])
    depi = _div(deprate(p), deprate(d))
    sgai = _div(_div(d["sga"], d["revenue"]), _div(p["sga"], p["revenue"]))
    sgai = np.where(np.isnan(sgai), 1.0, sgai)  # neutral if SG&A not reported
    lev = lambda x: _div(x["current_liabilities"] + x["long_term_debt"], x["total_assets"])
    lvgi = _div(lev(d), lev(p))
    tata = _div(d["net_income_cont"] - d["cfo"], ta)
    for k, v in dict(dsri=dsri, gmi=gmi, aqi=aqi, sgi=sgi, depi=depi, sgai=sgai, lvgi=lvgi, tata=tata).items():
        m[f"bm_{k}"] = v
    m["beneish_m"] = (-4.84 + 0.92 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi + 0.115 * depi
                      - 0.172 * sgai + 4.679 * tata - 0.327 * lvgi)

    # Montier C-score (0-6)
    oca = d["current_assets"] - d["cash_sti"] - d["receivables"] - d["inventory"] - d["assets_hfs"]
    oca_rev = _div(oca, d["revenue"])
    dep_ppe = _div(d["dep"], d["gross_ppe"].fillna(d["net_ppe"] + d["dep"]))
    c = pd.DataFrame(index=d.index)
    c["c1_ni_cfo_gap_widening"] = (d["net_income"] - d["cfo"]) > (p["net_income"] - p["cfo"])
    c["c2_dso_rising"] = m["dso"] > m["dso"].shift(1)
    c["c3_dio_rising"] = m["dio"] > m["dio"].shift(1)
    c["c4_other_ca_to_rev_rising"] = pd.Series(oca_rev, index=d.index) > pd.Series(oca_rev, index=d.index).shift(1)
    c["c5_dep_to_ppe_falling"] = pd.Series(dep_ppe, index=d.index) < pd.Series(dep_ppe, index=d.index).shift(1)
    c["c6_asset_growth_gt_10pct"] = _div(ta, p["total_assets"]) > 1.10
    has_prior = p["total_assets"].notna()
    for col in c:
        m[col] = c[col].where(has_prior)
    m["montier_c"] = c.sum(axis=1).where(has_prior)

    # ---------------- Tier 2: profitability & returns
    taxrate = pd.Series(_div(d["tax"], d["pretax"]), index=d.index).clip(0, 0.4).fillna(INDIA_TAX)
    m["roce"] = _div(d["ebit"], ta - d["current_liabilities"])
    invested = d["total_debt"] + d["equity"] - d["cash_sti"]
    m["roic"] = _div(d["ebit"] * (1 - taxrate), invested)
    m["ebitda_margin"] = _div(d["ebitda"], d["revenue"])
    m["revenue_growth"] = sgi - 1

    # Piotroski F-score (9)
    roa = _div(d["net_income"], p["total_assets"])
    roa_p = pd.Series(roa, index=d.index).shift(1)
    lev_lt = _div(d["long_term_debt"], (ta + p["total_assets"]) / 2)
    cr = m["current_ratio"]
    gm = _div(d["gross_profit"], d["revenue"])
    at = _div(d["revenue"], p["total_assets"])
    f = pd.DataFrame(index=d.index)
    f["f1_roa_pos"] = roa > 0
    f["f2_cfo_pos"] = d["cfo"] > 0
    f["f3_roa_up"] = pd.Series(roa, index=d.index) > roa_p
    f["f4_cfo_gt_ni"] = d["cfo"] > d["net_income"]
    f["f5_leverage_down"] = pd.Series(lev_lt, index=d.index) <= pd.Series(lev_lt, index=d.index).shift(1)
    f["f6_current_ratio_up"] = cr > cr.shift(1)
    f["f7_no_dilution"] = ~(d["shares"] > p["shares"] * 1.005)
    f["f8_gross_margin_up"] = pd.Series(gm, index=d.index) > pd.Series(gm, index=d.index).shift(1)
    f["f9_asset_turnover_up"] = pd.Series(at, index=d.index) > pd.Series(at, index=d.index).shift(1)
    full = roa_p.notna()
    for col in f:
        m[col] = f[col].where(full)
    m["piotroski_f"] = f.sum(axis=1).where(full)

    m["data_warning"] = np.where(d["assets_hfs"] > 0.1 * d["current_assets"],
                                 "Large assets held for sale (demerger/divestment) – YoY comparisons distorted", "")
    return m


# --------------------------------------------------------------------------- documentation
METRIC_INFO = {
    # key: (label, group, formula, how to read, higher_is_better, format)
    "cash_ratio": ("Cash ratio", "Liquidity", "(Cash + short-term investments) / Current liabilities",
                   ">0.5 comfortable; <0.2 thin", True, "x"),
    "quick_ratio": ("Quick ratio", "Liquidity", "(Cash + STI + Receivables) / Current liabilities",
                    ">1.0 comfortable; <0.7 weak", True, "x"),
    "ocf_ratio": ("Operating cash flow ratio", "Liquidity", "Cash flow from operations / Current liabilities",
                  ">0.4 healthy; <0.2 weak", True, "x"),
    "defensive_interval_days": ("Defensive interval (days)", "Liquidity",
                                "(Cash + STI + Receivables) / ((Revenue - EBITDA) / 365)",
                                ">90 days strong; <30 days stressed", True, "d"),
    "dscr": ("DSCR", "Debt service", "(PAT + Depreciation + Interest) / (Interest + Principal repaid)",
             "Covenant floor usually 1.20-1.25x", True, "x"),
    "interest_coverage": ("Interest coverage", "Debt service", "EBIT / Interest expense", ">3x comfortable", True, "x"),
    "debt_to_ebitda": ("Debt / EBITDA", "Debt service", "Total debt / EBITDA", "<2.5x comfortable; >4x stretched", False, "x"),
    "altman_z": ("Altman Z (original)", "Distress",
                 "1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 MCap/TL + 1.0 Sales/TA",
                 ">2.99 safe; 1.81-2.99 grey; <1.81 distress", True, "n"),
    "altman_z_em": ("Altman Z'' (emerging mkts)", "Distress",
                    "3.25 + 6.56 WC/TA + 3.26 RE/TA + 6.72 EBIT/TA + 1.05 BookEq/TL",
                    ">5.85 safe; 4.15-5.85 grey; <4.15 distress", True, "n"),
    "ohlson_prob": ("Ohlson default probability", "Distress",
                    "Logit of Ohlson (1980) O-score; P = 1/(1+e^-O)", "<10% low; >50% high", False, "%"),
    "runway_months": ("Cash runway (months)", "Cash burn",
                      "(Cash + STI) / (Negative free cash flow / 12)", "Only relevant if FCF < 0; <12 months is critical",
                      True, "m"),
    "wc_days": ("Working capital days", "Working capital",
                "(Operating current assets - Operating current liabilities) / Revenue x 365",
                "Rising trend = early warning", False, "d"),
    "ccc": ("Cash conversion cycle", "Working capital", "DSO + DIO - DPO", "Rising trend = early warning", False, "d"),
    "dso": ("Debtor days (DSO)", "Working capital", "Receivables / Revenue x 365", "Rising = slower collections", False, "d"),
    "dio": ("Inventory days (DIO)", "Working capital", "Inventory / COGS x 365", "Rising = stock build-up", False, "d"),
    "dpo": ("Creditor days (DPO)", "Working capital", "Payables / COGS x 365", "Sharp rise may mean stretched suppliers", None, "d"),
    "cfo_to_ebitda": ("Cash conversion (CFO/EBITDA)", "Working capital", "CFO / EBITDA", ">70% good; <50% weak", True, "%"),
    "cfo_to_pat": ("CFO / PAT", "Earnings quality", "CFO / Net income", ">1.0 good; <0.8 profits not backed by cash", True, "x"),
    "beneish_m": ("Beneish M-score", "Earnings quality",
                  "-4.84 + .92DSRI + .528GMI + .404AQI + .892SGI + .115DEPI - .172SGAI + 4.679TATA - .327LVGI",
                  ">-1.78 likely manipulator; -2.22 to -1.78 grey", False, "n"),
    "sloan_ratio": ("Sloan ratio", "Earnings quality", "(Net income - CFO - CFI) / Total assets",
                    "-10% to +10% safe; >10% high accruals", False, "%"),
    "bs_accrual_ratio": ("Balance-sheet accrual ratio", "Earnings quality", "(NOA_t - NOA_t-1) / Average NOA",
                         "High positive = profits outrunning cash", False, "%"),
    "cf_accrual_ratio": ("Cash-flow accrual ratio", "Earnings quality", "(Net income - (CFO + CFI)) / Average NOA",
                         "High positive = profits outrunning cash", False, "%"),
    "montier_c": ("Montier C-score", "Earnings quality", "Count of 6 creative-accounting flags",
                  "0-1 clean; 4-6 high risk", False, "n"),
    "noa_to_lag_assets": ("NOA / lagged total assets", "Earnings quality",
                          "((TA - Cash) - (TL - Debt)) / TA_t-1", ">0.8 'bloated' balance sheet", False, "x"),
    "roce": ("ROCE", "Returns", "EBIT / (Total assets - Current liabilities)", ">15% strong; < cost of debt weak", True, "%"),
    "roic": ("ROIC", "Returns", "EBIT x (1 - tax rate) / (Debt + Equity - Cash)", ">12% strong", True, "%"),
    "piotroski_f": ("Piotroski F-score", "Returns", "Sum of 9 binary strength tests", "7-9 strong; 0-3 weak", True, "n"),
}


def fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if np.isinf(v):
        return "No debt" if kind == "x" else "Not burning" if kind == "m" else "∞"
    if kind == "%":
        return f"{v*100:.1f}%"
    if kind == "x":
        return f"{v:.2f}x"
    if kind in ("d", "m"):
        return f"{v:.0f}"
    return f"{v:.2f}"
