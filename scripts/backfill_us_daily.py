"""[美股定制] 标普 500 日线 3 年回补（yfinance 批量）。

口径：只按拆股调整（split-adjusted only）。
  - yfinance auto_adjust=False 的 Open/High/Low/Close/Volume 已按拆股调整，不含分红；
    与 Massive adjusted=true、Alpaca adjustment=split 一致（2026-11-28 实测 NVDA 2024-06-07 三者均为 120.89）。
  - 另存 adj_close（yfinance 的 Adj Close，含分红调整），仅供需要总收益口径时使用。
输出：data/us_daily/batches/batch_XX.parquet，合并后 data/us_daily/sp500_daily_3y.parquet
用法：python scripts/backfill_us_daily.py batch <i>   |   python scripts/backfill_us_daily.py merge
只读行情，不涉及任何下单接口。
"""
import json, sys, time
from pathlib import Path
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "us_daily"
BATCH_DIR = OUT / "batches"
START, END = "2023-11-27", "2026-11-28"   # END 不含当天
BATCH = 100


def universe():
    m = json.loads((ROOT / "data/screening/sp500_sectors.json").read_text())["mapping"]
    return sorted(m.keys()), m


def to_yahoo(t):  # BRK.B -> BRK-B
    return t.replace(".", "-")


def fetch(tickers, retries=3):
    for k in range(retries):
        try:
            df = yf.download([to_yahoo(t) for t in tickers], start=START, end=END, auto_adjust=False,
                             group_by="ticker", progress=False, threads=True)
            rows = []
            for t in tickers:
                y = to_yahoo(t)
                if y not in df.columns.get_level_values(0):
                    continue
                d = df[y].dropna(subset=["Close"]).copy()
                if d.empty:
                    continue
                d = d.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                                      "Adj Close": "adj_close", "Volume": "volume"})
                d["code"] = t
                d.index.name = "date"
                rows.append(d.reset_index()[["code", "date", "open", "high", "low", "close", "adj_close", "volume"]])
            return pd.concat(rows) if rows else pd.DataFrame()
        except Exception as e:
            print("retry", k, type(e).__name__, str(e)[:120]); time.sleep(5 * (k + 1))
    return pd.DataFrame()


def run_batch(i):
    tickers, _ = universe()
    part = tickers[i * BATCH:(i + 1) * BATCH]
    if not part:
        print("empty batch"); return
    df = fetch(part)
    got = set(df["code"]) if not df.empty else set()
    missing = [t for t in part if t not in got]
    for t in missing:  # 单只重试
        d = fetch([t]); time.sleep(1)
        if not d.empty:
            df = pd.concat([df, d])
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(BATCH_DIR / f"batch_{i:02d}.parquet", index=False)
    print(f"batch {i}: {len(part)} tickers, {df['code'].nunique() if not df.empty else 0} ok, {len(df)} rows,"
          f" still missing: {[t for t in part if df.empty or t not in set(df['code'])]}")


def merge():
    _, sectors = universe()
    df = pd.concat(pd.read_parquet(p) for p in sorted(BATCH_DIR.glob("batch_*.parquet")))
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
    df["sector"] = df["code"].map(sectors)
    df.to_parquet(OUT / "sp500_daily_3y.parquet", index=False)
    print("merged rows", len(df), "tickers", df["code"].nunique())


if __name__ == "__main__":
    if sys.argv[1] == "batch":
        run_batch(int(sys.argv[2]))
    else:
        merge()
