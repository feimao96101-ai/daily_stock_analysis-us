"""[美股定制] 刷新 data/us_daily/fundamentals.json（总股本 / 市盈率 / 市净率 / 公司名）。

美股选股快照从这里读基本面，选股时不再逐只联网（原 _enrich_info_fields 逐只调 yfinance .info，49 只就要几分钟）。
数据源：yfinance（美股源）。只读行情，不涉及任何交易接口。
用法：
  .venv/bin/python scripts/refresh_us_fundamentals.py              # 刷新超过 7 天的条目（断点续跑）
  .venv/bin/python scripts/refresh_us_fundamentals.py --max-age-days 0   # 全部重刷
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "us_daily" / "fundamentals.json"
SECTORS = ROOT / "data" / "screening" / "sp500_sectors.json"


def fetch_one(code: str) -> dict:
    import yfinance as yf

    t = yf.Ticker(code)  # dataset uses BRK-B, which is also Yahoo's form
    shares = None
    try:
        shares = getattr(t.fast_info, "shares", None)
    except Exception:
        pass
    info = {}
    try:
        info = t.info or {}
    except Exception:
        pass
    shares = shares or info.get("sharesOutstanding")
    return {
        "shares": float(shares) if shares else None,
        "pe": info.get("trailingPE"),
        "pb": info.get("priceToBook"),
        "name": info.get("shortName") or info.get("longName"),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save(payload: dict) -> None:
    payload["as_of"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=0), encoding="utf-8")
    os.replace(tmp, OUT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-age-days", type=float, default=7.0)
    ap.add_argument("--time-budget", type=float, default=0, help="秒；>0 时到时间就保存退出（下次续跑）")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    universe = sorted(json.loads(SECTORS.read_text(encoding="utf-8"))["mapping"].keys())
    payload = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"tickers": {}}
    tickers = payload.setdefault("tickers", {})
    now = datetime.now(timezone.utc)

    def stale(code: str) -> bool:
        rec = tickers.get(code)
        if not rec or not rec.get("shares"):
            return True
        age = (now - datetime.fromisoformat(rec["updated_at"])).total_seconds() / 86400
        return age >= args.max_age_days

    todo = [c for c in universe if stale(c)]
    start, done = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, c): c for c in todo}
        for fut in as_completed(futures):
            code = futures[fut]
            try:
                tickers[code] = fut.result()
            except Exception as exc:
                print(f"{code}: {type(exc).__name__}: {exc}")
            done += 1
            if done % 50 == 0:
                save(payload)
            if args.time_budget and time.monotonic() - start > args.time_budget:
                for f in futures:
                    f.cancel()
                break
    save(payload)
    have = sum(1 for c in universe if (tickers.get(c) or {}).get("shares"))
    print(json.dumps({"refreshed": done, "todo": len(todo), "with_shares": have, "universe": len(universe)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
