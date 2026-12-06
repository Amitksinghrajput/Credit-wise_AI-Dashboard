"""
Data layer: links the dashboard to every NSE-listed company.

Sources
- Company universe : NSE equity master list (EQUITY_L.csv, ~2,600 companies), live from
                     archives.nseindia.com with a bundled copy as fallback.
- Sector map       : NSE Nifty 500 constituents file (Industry column).
- Statements/prices: Yahoo Finance via yfinance (ticker = SYMBOL + ".NS"), annual data.
- Manual override  : user can upload a CSV in the standard template (for gaps in Yahoo data,
                     e.g. using figures from the annual report or Screener.in).

All amounts are kept in INR as reported by Yahoo (absolute rupees).
"""
from __future__ import annotations

import io
import os
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
NSE_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}

EQUITY_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
NIFTY500_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"

# Standard field -> list of candidate Yahoo row names (first one found wins)
FIELD_MAP = {
    # income statement
    "revenue": ["Total Revenue", "Operating Revenue"],
    "cogs": ["Cost Of Revenue", "Reconciled Cost Of Revenue"],
    "gross_profit": ["Gross Profit"],
    "sga": ["Selling General And Administration", "Selling And Marketing Expense"],
    "ebitda": ["EBITDA", "Normalized EBITDA"],
    "ebit": ["EBIT", "Operating Income"],
    "interest": ["Interest Expense", "Interest Expense Non Operating"],
    "pretax": ["Pretax Income"],
    "tax": ["Tax Provision"],
    "net_income": ["Net Income", "Net Income Common Stockholders"],
    "net_income_cont": ["Net Income Continuous Operations", "Net Income From Continuing Operation Net Minority Interest"],
    "dep_is": ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement"],
    # balance sheet
    "total_assets": ["Total Assets"],
    "current_assets": ["Current Assets"],
    "current_liabilities": ["Current Liabilities"],
    "cash": ["Cash And Cash Equivalents", "Cash Financial"],
    "cash_sti": ["Cash Cash Equivalents And Short Term Investments"],
    "sti": ["Other Short Term Investments"],
    "receivables": ["Accounts Receivable", "Receivables"],
    "inventory": ["Inventory"],
    "payables": ["Accounts Payable", "Payables"],
    "total_debt": ["Total Debt"],
    "long_term_debt": ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
    "current_debt": ["Current Debt", "Current Debt And Capital Lease Obligation"],
    "total_liabilities": ["Total Liabilities Net Minority Interest"],
    "equity": ["Stockholders Equity", "Common Stock Equity"],
    "retained_earnings": ["Retained Earnings"],
    "net_ppe": ["Net PPE"],
    "gross_ppe": ["Gross PPE"],
    "lt_investments": ["Investmentin Financial Assets", "Long Term Equity Investment"],
    "shares": ["Ordinary Shares Number", "Share Issued"],
    # cash flow
    "cfo": ["Operating Cash Flow"],
    "cfi": ["Investing Cash Flow"],
    "capex": ["Capital Expenditure", "Purchase Of PPE"],
    "fcf": ["Free Cash Flow"],
    "debt_repayment": ["Repayment Of Debt", "Long Term Debt Payments"],
    "lt_debt_payments": ["Long Term Debt Payments", "Repayment Of Debt"],
    "lt_debt_issuance": ["Long Term Debt Issuance", "Issuance Of Debt"],
    "assets_hfs": ["Assets Held For Sale Current"],
    "dep_cf": ["Depreciation And Amortization", "Depreciation"],
    "share_issuance": ["Issuance Of Capital Stock", "Common Stock Issuance"],
}
TEMPLATE_FIELDS = list(FIELD_MAP.keys()) + ["price"]


# --------------------------------------------------------------------------- universe
def _read_csv_url(url: str) -> pd.DataFrame:
    r = requests.get(url, headers=NSE_HEADERS, timeout=20)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def load_universe() -> pd.DataFrame:
    """All NSE-listed equities with sector (where available from Nifty 500)."""
    try:
        eq = _read_csv_url(EQUITY_URL)
        source = "live NSE"
    except Exception:
        eq = pd.read_csv(os.path.join(DATA_DIR, "EQUITY_L.csv"))
        source = "bundled copy"
    eq.columns = [c.strip() for c in eq.columns]
    eq = eq.rename(columns={"SYMBOL": "symbol", "NAME OF COMPANY": "name", "SERIES": "series"})
    eq = eq[["symbol", "name", "series"]]
    try:
        n5 = _read_csv_url(NIFTY500_URL)
    except Exception:
        n5 = pd.read_csv(os.path.join(DATA_DIR, "ind_nifty500list.csv"))
    n5 = n5.rename(columns={"Symbol": "symbol", "Industry": "industry"})[["symbol", "industry"]]
    u = eq.merge(n5, on="symbol", how="left")
    u["industry"] = u["industry"].fillna("Not in Nifty 500")
    u["in_nifty500"] = u["industry"] != "Not in Nifty 500"
    u.attrs["source"] = source
    return u.sort_values("symbol").reset_index(drop=True)


def nifty500() -> pd.DataFrame:
    try:
        n5 = _read_csv_url(NIFTY500_URL)
    except Exception:
        n5 = pd.read_csv(os.path.join(DATA_DIR, "ind_nifty500list.csv"))
    return n5.rename(columns={"Symbol": "symbol", "Industry": "industry", "Company Name": "name"})


# --------------------------------------------------------------------------- statements
def _pick(df: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for n in names:
        if df is not None and n in df.index:
            s = df.loc[n]
            if s.notna().any():
                return s
    return None


def fetch_financials(symbol: str, retries: int = 3) -> dict:
    """Return {'data': DataFrame(index=fiscal year, cols=standard fields), 'info': {...}, 'missing': [...]}."""
    import yfinance as yf

    last_err = None
    for attempt in range(retries):
        try:
            t = yf.Ticker(f"{symbol}.NS")
            is_, bs, cf = t.income_stmt, t.balance_sheet, t.cashflow
            if bs is None or bs.empty:
                raise ValueError("No balance-sheet data returned by Yahoo Finance")
            break
        except Exception as e:  # rate limits are common: back off and retry
            last_err = e
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"Could not fetch {symbol}: {last_err}")

    cols = sorted(set(bs.columns) | set(is_.columns) | set(cf.columns))
    out = pd.DataFrame(index=pd.DatetimeIndex(cols))
    missing = []
    for field, names in FIELD_MAP.items():
        s = None
        for df in (is_, bs, cf):
            s = _pick(df, names)
            if s is not None:
                break
        if s is None:
            missing.append(field)
            out[field] = np.nan
        else:
            out[field] = s.reindex(out.index).astype(float)

    # year-end share price (for market-cap based Altman Z)
    try:
        hist = t.history(period="7y", interval="1mo", auto_adjust=False)["Close"]
        hist.index = hist.index.tz_localize(None)
        out["price"] = [hist[hist.index <= d].iloc[-1] if (hist.index <= d).any() else np.nan for d in out.index]
    except Exception:
        out["price"] = np.nan

    # keep years that actually have a balance sheet & income statement
    out = out[out["total_assets"].notna() & out["revenue"].notna()]
    out.index = [d.year for d in out.index]  # fiscal year label (FY ending March -> that year)
    out = out.sort_index()
    out = clean(out)

    info = {}
    try:
        fi = t.fast_info
        info = {"last_price": float(fi["last_price"]), "market_cap": float(fi["market_cap"])}
    except Exception:
        pass
    return {"data": out, "info": info, "missing": missing, "source": "Yahoo Finance (yfinance)"}


def clean(d: pd.DataFrame) -> pd.DataFrame:
    """Fill derivable gaps with conservative, documented assumptions."""
    d = d.copy()
    if "cash_sti" in d:
        d["cash_sti"] = d["cash_sti"].fillna(d["cash"].fillna(0) + d["sti"].fillna(0))
    d["cash"] = d["cash"].fillna(d["cash_sti"])
    d["sti"] = d["sti"].fillna((d["cash_sti"] - d["cash"]).clip(lower=0))
    for f in ["receivables", "inventory", "payables", "current_debt", "long_term_debt", "total_debt",
              "interest", "sti", "share_issuance", "debt_repayment", "lt_investments",
              "lt_debt_payments", "lt_debt_issuance", "assets_hfs"]:
        d[f] = d[f].fillna(0)
    d["total_debt"] = np.where(d["total_debt"] == 0, d["current_debt"] + d["long_term_debt"], d["total_debt"])
    d["dep"] = d["dep_cf"].fillna(d["dep_is"])
    d["ebitda"] = d["ebitda"].fillna(d["ebit"] + d["dep"])
    d["ebit"] = d["ebit"].fillna(d["ebitda"] - d["dep"])
    d["cogs"] = d["cogs"].fillna(d["revenue"] - d["gross_profit"])
    d["gross_profit"] = d["gross_profit"].fillna(d["revenue"] - d["cogs"])
    d["net_income_cont"] = d["net_income_cont"].fillna(d["net_income"])
    d["total_liabilities"] = d["total_liabilities"].fillna(d["total_assets"] - d["equity"])
    d["capex"] = -d["capex"].abs()  # store capex as negative cash flow
    d["fcf"] = d["fcf"].fillna(d["cfo"] + d["capex"])
    d["debt_repayment"] = d["debt_repayment"].abs()
    d["lt_debt_payments"] = d["lt_debt_payments"].abs()
    d["lt_debt_issuance"] = d["lt_debt_issuance"].abs()
    d["interest"] = d["interest"].abs()
    return d


# --------------------------------------------------------------------------- manual upload
def template_csv(years=(2022, 2023, 2024, 2025, 2026)) -> str:
    df = pd.DataFrame(index=TEMPLATE_FIELDS, columns=list(years))
    df.index.name = "field"
    return df.to_csv()


def parse_upload(file) -> dict:
    df = pd.read_csv(file, index_col=0)
    df.columns = [int(float(c)) for c in df.columns]
    d = df.T.astype(float)
    for f in TEMPLATE_FIELDS:
        if f not in d:
            d[f] = np.nan
    d = clean(d.sort_index())
    return {"data": d, "info": {}, "missing": [], "source": "User-uploaded CSV"}
