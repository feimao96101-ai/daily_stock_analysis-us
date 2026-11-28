"""[美股定制] 每日增量更新 data/us_daily/sp500_daily_3y.parquet（Massive grouped daily）。

做什么：
  1. 从文件最后日期的下一天起，逐个交易日拉 Massive 全市场日线（只保留标普 500 成分股）。
     免费 Stocks Basic：前一交易日要到美东午夜之后才能取，当天请求返回 403 → 本次到此为止。
     休市日返回 200 + 空结果 → 跳过。每分钟限 5 次 → 每次请求间隔 13 秒。
  2. 查同一区间的拆股（/v3/reference/splits），对拆股股票的**历史行**按比例调整价格与成交量，
     保持"只按拆股调整"口径与回补段一致（Massive adjusted=true 本身就是拆股调整口径）。
  3. 新行与前一日收盘比，单日涨跌超过 40% 且无拆股记录的，写进日志提醒人工复核（不阻断）。
  4. 先写临时文件再原子替换，保留上一版为 .prev；加锁防止并发。
  5. 基本面缓存 fundamentals.json 超过 7 天则顺带刷新（选股快照用，失败不影响行情更新）。

说明：
  - 新追加行的 adj_close 为空（Massive 不提供分红调整价）；adj_close 只在 yfinance 回补段有效。
  - 代码映射：Massive 用 BRK.B / BF.B，本数据集用 BRK-B / BF-B。
  - key 从 .env 的 MASSIVE_API_KEY 读取，不打印。只读行情，不涉及任何交易接口。

用法：
  .venv/bin/python scripts/update_us_daily.py            # 正常增量更新
  .venv/bin/python scripts/update_us_daily.py --dry-run  # 只拉取和检查，不写文件
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "us_daily" / "sp500_daily_3y.parquet"
SECTORS = ROOT / "data" / "screening" / "sp500_sectors.json"
LOG = ROOT / "data" / "us_daily" / "update.log"
LOCK = ROOT / "data" / "us_daily" / ".update.lock"
BASE = "https://api.massive.com"
RATE_SLEEP = 13.0          # 5 requests / minute on the free plan
JUMP_ALERT = 0.40          # 40% single-day move without a recorded split
MAX_GAP_DAYS = 700         # Basic plan keeps ~2 years; refuse absurd gaps
ET = ZoneInfo("America/New_York")


def log(event: str, **fields) -> None:
    rec = {"at": datetime.now(ET).isoformat(timespec="seconds"), "event": event, **fields}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(rec, ensure_ascii=False, default=str))


def read_key() -> str:
    key = os.environ.get("MASSIVE_API_KEY", "").strip()
    if not key:
        for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("MASSIVE_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("MASSIVE_API_KEY 未配置（.env）")
    return key


def to_local_code(massive_ticker: str) -> str:
    return massive_ticker.strip().upper().replace(".", "-")


class Massive:
    def __init__(self, key: str):
        self.key = key
        self._last = 0.0

    def get(self, path: str, **params) -> requests.Response:
        wait = RATE_SLEEP - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            resp = requests.get(f"{BASE}{path}", params={"apiKey": self.key, **params}, timeout=60)
            self._last = time.monotonic()
            if resp.status_code != 429:
                return resp
            time.sleep(RATE_SLEEP * (attempt + 2))
        return resp


def fetch_day(api: Massive, day: date, universe: set[str]) -> pd.DataFrame | None:
    """Return the universe rows for one day; empty frame for a holiday; None if not available yet."""
    resp = api.get(f"/v2/aggs/grouped/locale/us/market/stocks/{day.isoformat()}", adjusted="true")
    if resp.status_code == 403:
        return None
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("adjusted") is not True:
        raise RuntimeError(f"{day}: response is not split-adjusted")
    results = payload.get("results") or []
    if payload.get("resultsCount") not in (None, len(results)):
        raise RuntimeError(f"{day}: resultsCount {payload.get('resultsCount')} != len(results) {len(results)}")
    rows = []
    for r in results:
        code = to_local_code(r.get("T", ""))
        if code in universe and r.get("c") is not None:
            rows.append({"code": code, "date": pd.Timestamp(day), "open": r.get("o"), "high": r.get("h"),
                         "low": r.get("l"), "close": r.get("c"), "adj_close": float("nan"),
                         "volume": r.get("v")})
    return pd.DataFrame(rows)


def fetch_splits(api: Massive, start: date, end: date, universe: set[str]) -> list[dict]:
    out, params = [], {"execution_date.gte": start.isoformat(), "execution_date.lte": end.isoformat(), "limit": 1000}
    path = "/v3/reference/splits"
    while True:
        resp = api.get(path, **params)
        resp.raise_for_status()
        payload = resp.json()
        for s in payload.get("results") or []:
            code = to_local_code(s.get("ticker", ""))
            if code in universe and s.get("split_from") and s.get("split_to"):
                out.append({"code": code, "execution_date": pd.Timestamp(s["execution_date"]),
                            "split_from": float(s["split_from"]), "split_to": float(s["split_to"])})
        nxt = payload.get("next_url")
        if not nxt:
            return out
        path, params = nxt.replace(BASE, ""), {}


def apply_splits(df: pd.DataFrame, splits: list[dict]) -> pd.DataFrame:
    """Adjust rows dated before each split's execution date (price / ratio, volume * ratio)."""
    df = df.copy()
    for s in splits:
        ratio = s["split_to"] / s["split_from"]          # 1->10 split: ratio 10
        mask = (df["code"] == s["code"]) & (df["date"] < s["execution_date"])
        for col in ("open", "high", "low", "close", "adj_close"):
            df.loc[mask, col] = df.loc[mask, col] / ratio
        df.loc[mask, "volume"] = df.loc[mask, "volume"] * ratio
    return df


def jump_alerts(df: pd.DataFrame, new_days: list[pd.Timestamp], splits: list[dict]) -> list[str]:
    split_keys = {(s["code"], s["execution_date"]) for s in splits}
    d = df.sort_values(["code", "date"]).copy()
    d["ret"] = d.groupby("code")["close"].pct_change()
    hit = d[d["date"].isin(new_days) & (d["ret"].abs() > JUMP_ALERT)]
    return [f"{r.code} {r.date.date()} {r.ret:+.1%}" for r in hit.itertuples() if (r.code, r.date) not in split_keys]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data", default=str(DATA), help="parquet 路径（测试用）")
    args = ap.parse_args()
    data_path = Path(args.data)

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if time.time() - LOCK.stat().st_mtime < 3 * 3600:
            log("skip_locked")
            return 0
        LOCK.unlink()  # stale lock from a crashed run
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        code = run(data_path, args.dry_run)
    except Exception as exc:  # keep the existing file untouched on any failure
        log("error", error=f"{type(exc).__name__}: {exc}")
        code = 1
    finally:
        LOCK.unlink(missing_ok=True)
    if not args.dry_run and data_path == DATA:
        refresh_fundamentals_if_stale()
    return code


FUNDAMENTALS = ROOT / "data" / "us_daily" / "fundamentals.json"


def refresh_fundamentals_if_stale(max_age_days: float = 7.0) -> None:
    """Weekly: shares/PE/PB used by the screening snapshot (non-fatal)."""
    import subprocess

    try:
        age_days = (time.time() - FUNDAMENTALS.stat().st_mtime) / 86400 if FUNDAMENTALS.exists() else 1e9
        if age_days < max_age_days:
            return
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "refresh_us_fundamentals.py"), "--time-budget", "900"],
            capture_output=True, text=True, timeout=1200,
        )
        log("fundamentals_refresh", returncode=result.returncode, tail=(result.stdout or result.stderr)[-300:])
    except Exception as exc:
        log("fundamentals_refresh_error", error=f"{type(exc).__name__}: {exc}")


def run(data_path: Path, dry_run: bool) -> int:
    universe = set(json.loads(SECTORS.read_text(encoding="utf-8"))["mapping"].keys())
    sectors = json.loads(SECTORS.read_text(encoding="utf-8"))["mapping"]
    df = pd.read_parquet(data_path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    last = df["date"].max().date()
    today_et = datetime.now(ET).date()
    if (today_et - last).days > MAX_GAP_DAYS:
        raise RuntimeError(f"gap too large: last={last}, today={today_et}")

    api = Massive(read_key())
    new_frames, new_days, holidays = [], [], []
    day = last + timedelta(days=1)
    while day < today_et:                     # the current ET day is never available on Basic
        if day.weekday() < 5:
            frame = fetch_day(api, day, universe)
            if frame is None:
                break                         # 403: not published yet
            if frame.empty:
                holidays.append(day.isoformat())
            else:
                new_frames.append(frame)
                new_days.append(pd.Timestamp(day))
        day += timedelta(days=1)

    if not new_frames:
        log("up_to_date", last=str(last), holidays=holidays)
        return 0

    new = pd.concat(new_frames, ignore_index=True)
    new["sector"] = new["code"].map(sectors)
    splits = fetch_splits(api, last + timedelta(days=1), new_days[-1].date(), universe)
    merged = pd.concat([apply_splits(df, splits), new], ignore_index=True)
    merged = merged.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    missing = {d.date().isoformat(): sorted(universe - set(new.loc[new["date"] == d, "code"])) for d in new_days}
    alerts = jump_alerts(merged, new_days, splits)

    summary = dict(added_days=[d.date().isoformat() for d in new_days], added_rows=len(new),
                   holidays=holidays, splits=[f"{s['code']} {s['execution_date'].date()} {s['split_from']:g}->{s['split_to']:g}" for s in splits],
                   missing_per_day={k: v[:20] for k, v in missing.items() if v}, jump_alerts=alerts,
                   total_rows=len(merged), dry_run=dry_run)
    if dry_run:
        log("dry_run", **summary)
        return 0

    tmp = data_path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False)
    if data_path.exists():
        os.replace(data_path, data_path.with_suffix(".parquet.prev"))
    os.replace(tmp, data_path)
    log("updated", **summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
