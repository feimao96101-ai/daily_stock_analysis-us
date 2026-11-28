"""Fetch daily OHLCV for the DSA universe (S&P 500 constituents) via yfinance.

Cached parquet per symbol under backtest_lab/data/.  Run once; incremental.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
from pathlib import Path

import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
UNIVERSE_FILE = HERE.parent / "data" / "sp500-tickers-2026-11-26.txt"

START = "2016-01-01"
END = "2026-11-26"  # exclusive-ish


def load_universe() -> list[str]:
    raw = UNIVERSE_FILE.read_text().strip()
    parts = [t.strip().upper() for t in raw.replace(",", "\n").split("\n") if t.strip()]
    seen: list[str] = []
    for t in parts:
        if t not in seen:
            seen.append(t)
    return seen


def fetch_one(symbol: str) -> tuple[str, int, str]:
    out = DATA_DIR / f"{symbol}.csv"
    if out.exists():
        return symbol, 0, "cached"
    try:
        df = yf.download(symbol, start=START, end=END, auto_adjust=True,
                         progress=False, threads=1)
        if df is None or len(df) < 200:
            return symbol, 0, "insufficient"
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df = df.rename(columns={c: str(c).lower() for c in df.columns})
        for col in ("open", "high", "low", "close", "volume"):
            if col not in df.columns:
                return symbol, 0, f"missing {col}"
        df = df[["open", "high", "low", "close", "volume"]].dropna()
        df.index = pd.to_datetime(df.index)
        df.to_csv(out)
        return symbol, len(df), "ok"
    except Exception as exc:  # noqa: BLE001 - report, do not crash the batch
        return symbol, 0, f"error: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="limit number of symbols")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    universe = load_universe()
    if args.limit:
        universe = universe[:args.limit]

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(fetch_one, universe):
            results.append(res)

    ok = [r for r in results if r[2] == "ok"]
    cached = [r for r in results if r[2] == "cached"]
    bad = [r for r in results if r[2] not in ("ok", "cached")]
    print(f"universe={len(universe)} ok={len(ok)} cached={len(cached)} bad={len(bad)}")
    total_rows = sum(r[1] for r in ok) + sum(r[1] for r in cached)
    print(f"total rows fetched: {total_rows}")
    if bad:
        print("failures (first 20):")
        for s, _, reason in bad[:20]:
            print(f"  {s}: {reason}")


if __name__ == "__main__":
    main()
