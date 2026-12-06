"""
Batch screener: scores a universe of NSE companies and saves data/screen_cache.csv,
which powers the Screener, Peer and Anomaly views of the dashboard.

Usage
    python batch_screen.py                 # full Nifty 500 (takes ~20-40 min; Yahoo rate limits)
    python batch_screen.py --limit 100     # first 100 Nifty 500 names
    python batch_screen.py --sector "Capital Goods" --sector "Chemicals"
    python batch_screen.py --symbols TATASTEEL JSWSTEEL SAIL

Banks / NBFCs / insurers (Financial Services) are skipped by default - liquidity, DSCR,
Altman and working-capital metrics are not meaningful for lenders' own balance sheets.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import pandas as pd

from ai_engine import isolation_forest
from analysis import run, screen_row
from data_layer import DATA_DIR, fetch_financials, nifty500

warnings.filterwarnings("ignore")
CACHE = os.path.join(DATA_DIR, "screen_cache.csv")


def screen(symbols: list[tuple[str, str, str]], principal_basis="gross", pause=0.6, progress=None) -> pd.DataFrame:
    rows, failed = [], []
    for i, (sym, name, ind) in enumerate(symbols):
        try:
            res = run(fetch_financials(sym)["data"], principal_basis)
            rows.append(screen_row(sym, name, ind, res))
        except Exception as e:
            failed.append((sym, str(e)[:80]))
        if progress:
            progress(i + 1, len(symbols), sym)
        time.sleep(pause)
    df = pd.DataFrame(rows)
    if len(df) >= 10:
        df["anomaly_score"] = isolation_forest(df.set_index("symbol")).values
    df.attrs["failed"] = failed
    return df


def save(df: pd.DataFrame):
    old = pd.read_csv(CACHE) if os.path.exists(CACHE) else pd.DataFrame()
    if len(old):
        old = old[~old["symbol"].isin(df["symbol"])]
        df = pd.concat([old, df], ignore_index=True)
    if len(df) >= 10:  # refit anomaly model on the whole cached universe
        df["anomaly_score"] = isolation_forest(df.set_index("symbol")).values
    df["screened_on"] = df.get("screened_on", pd.Series(dtype=str)).fillna(pd.Timestamp.today().strftime("%Y-%m-%d"))
    df.to_csv(CACHE, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sector", action="append")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--include-financials", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-screen companies already in the cache")
    a = ap.parse_args()
    n5 = nifty500()
    if not a.include_financials:
        n5 = n5[n5["industry"] != "Financial Services"]
    if a.sector:
        n5 = n5[n5["industry"].isin(a.sector)]
    if a.symbols:
        n5 = n5[n5["symbol"].isin(a.symbols)]
    if a.limit:
        n5 = n5.head(a.limit)
    if not a.refresh and os.path.exists(CACHE):
        n5 = n5[~n5["symbol"].isin(pd.read_csv(CACHE)["symbol"])]
    todo = list(n5[["symbol", "name", "industry"]].itertuples(index=False, name=None))
    print(f"Screening {len(todo)} companies (saving every 25)...")
    failed = []
    for start in range(0, len(todo), 25):
        chunk = todo[start:start + 25]
        df = screen(chunk, progress=lambda i, n, s: print(f"  [{start + i}/{len(todo)}] {s}", flush=True))
        failed += df.attrs.get("failed", [])
        if len(df):
            total = save(df)
            print(f"  saved – cache now {len(total)} companies", flush=True)
    print(f"Done. Failed: {failed}")
