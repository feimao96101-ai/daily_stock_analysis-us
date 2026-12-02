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
FRESHNESS = ROOT / "data" / "us_daily" / "freshness.json"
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


def summarize_price_freshness(df: pd.DataFrame) -> dict:
    """分别统计普通收盘价（close）与复权收盘价（adj_close）的有效日期及待回补字段。"""
    if df.empty:
        return {
            "close_date_start": None,
            "close_date_end": None,
            "adj_close_date_start": None,
            "adj_close_date_end": None,
            "pending_adj_close_dates": [],
            "pending_backfill_fields": [],
            "all_nan_dirty_dates": [],
            "total_rows": 0,
            "ticker_count": 0,
        }
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    has_adj = "adj_close" in d.columns

    close_valid = d[d["close"].notna()]
    adj_valid = d[d["adj_close"].notna()] if has_adj else d.iloc[0:0]

    close_start = close_valid["date"].min().strftime("%Y-%m-%d") if not close_valid.empty else None
    close_end = close_valid["date"].max().strftime("%Y-%m-%d") if not close_valid.empty else None
    adj_start = adj_valid["date"].min().strftime("%Y-%m-%d") if not adj_valid.empty else None
    adj_end = adj_valid["date"].max().strftime("%Y-%m-%d") if not adj_valid.empty else None

    if has_adj:
        pending_mask = d["close"].notna() & d["adj_close"].isna()
        pending_dates = sorted(pd.Timestamp(x).strftime("%Y-%m-%d") for x in d.loc[pending_mask, "date"].unique())
        both_nan_by_date = d.groupby("date").apply(
            lambda g: bool(g["close"].isna().all() and g["adj_close"].isna().all()),
            include_groups=False,
        )
    else:
        pending_dates = sorted(pd.Timestamp(x).strftime("%Y-%m-%d") for x in close_valid["date"].unique())
        both_nan_by_date = d.groupby("date")["close"].apply(lambda s: bool(s.isna().all()))

    dirty_dates = sorted(pd.Timestamp(dt).strftime("%Y-%m-%d") for dt, is_nan in both_nan_by_date.items() if is_nan)
    return {
        "close_date_start": close_start,
        "close_date_end": close_end,
        "adj_close_date_start": adj_start,
        "adj_close_date_end": adj_end,
        "pending_adj_close_dates": pending_dates,
        "pending_backfill_fields": ["adj_close"] if pending_dates else [],
        "all_nan_dirty_dates": dirty_dates,
        "total_rows": int(len(d)),
        "ticker_count": int(d["code"].nunique()) if "code" in d.columns else 0,
    }


def write_freshness_state(df: pd.DataFrame, target_path: Path | None = None) -> dict:
    """将双口径有效日期与待回补状态原子写入 freshness.json。"""
    state = summarize_price_freshness(df)
    state["updated_at"] = datetime.now(ET).isoformat(timespec="seconds")
    out = target_path or FRESHNESS
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    return state


def backfill_adj_close(df: pd.DataFrame, adj_updates: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """幂等回补缺失的 adj_close：同一股票、同一日期只更新一条，不增删行、不改普通 OHLCV。"""
    base = df.copy()
    base["code"] = base["code"].astype(str).str.strip().str.upper()
    base["date"] = pd.to_datetime(base["date"]).dt.normalize()
    if "adj_close" not in base.columns:
        base["adj_close"] = float("nan")

    # 保证同一 (code, date) 在基表中唯一
    base = base.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)

    if adj_updates is None or adj_updates.empty:
        freshness = summarize_price_freshness(base)
        return base, {"matched_rows": 0, "updated_rows": 0, "freshness": freshness}

    upd = adj_updates[["code", "date", "adj_close"]].copy()
    upd["code"] = upd["code"].astype(str).str.strip().str.upper()
    upd["date"] = pd.to_datetime(upd["date"]).dt.normalize()
    upd["adj_close"] = pd.to_numeric(upd["adj_close"], errors="coerce")
    upd = upd.dropna(subset=["adj_close"]).drop_duplicates(["code", "date"], keep="last")

    lookup = upd.set_index(["code", "date"])["adj_close"]
    keys = pd.MultiIndex.from_arrays([base["code"], base["date"]])
    incoming = lookup.reindex(keys).to_numpy()
    matched_mask = pd.notna(incoming)

    old_vals = pd.to_numeric(base["adj_close"], errors="coerce").to_numpy()
    changed_mask = matched_mask & (pd.isna(old_vals) | (old_vals != incoming))
    if changed_mask.any():
        base.loc[changed_mask, "adj_close"] = incoming[changed_mask]

    freshness = summarize_price_freshness(base)
    return base, {
        "matched_rows": int(matched_mask.sum()),
        "updated_rows": int(changed_mask.sum()),
        "freshness": freshness,
    }


def fetch_adj_close_yfinance(
    tickers: list[str],
    start_date: date,
    end_date: date,
    *,
    batch_size: int = 100,
    retries: int = 2,
) -> pd.DataFrame:
    """从 yfinance（auto_adjust=False）分批拉取待补区间的 Adj Close；上游不可用时返回空表。"""
    if not tickers:
        return pd.DataFrame(columns=["code", "date", "adj_close"])
    try:
        import yfinance as yf
    except Exception as exc:
        log("adj_close_backfill_unavailable", reason=f"yfinance import failed: {exc}")
        return pd.DataFrame(columns=["code", "date", "adj_close"])

    end_exclusive = (end_date + timedelta(days=1)).isoformat()
    start_str = start_date.isoformat()
    all_rows: list[pd.DataFrame] = []
    sorted_tickers = sorted({str(t).strip().upper().replace(".", "-") for t in tickers if str(t).strip()})

    for i in range(0, len(sorted_tickers), batch_size):
        batch = sorted_tickers[i : i + batch_size]
        batch_df = pd.DataFrame()
        for attempt in range(retries):
            try:
                raw = yf.download(
                    batch,
                    start=start_str,
                    end=end_exclusive,
                    auto_adjust=False,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                )
                if raw is None or raw.empty:
                    break
                parts: list[pd.DataFrame] = []
                if isinstance(raw.columns, pd.MultiIndex):
                    lvl0 = set(raw.columns.get_level_values(0))
                    for tk in batch:
                        if tk not in lvl0:
                            continue
                        sub = raw[tk]
                        if "Adj Close" not in sub.columns:
                            continue
                        s = sub["Adj Close"].dropna()
                        if s.empty:
                            continue
                        part = s.rename("adj_close").reset_index()
                        date_col = part.columns[0]
                        part = part.rename(columns={date_col: "date"})
                        part["code"] = tk
                        parts.append(part[["code", "date", "adj_close"]])
                elif "Adj Close" in raw.columns and len(batch) == 1:
                    s = raw["Adj Close"].dropna()
                    if not s.empty:
                        part = s.rename("adj_close").reset_index()
                        date_col = part.columns[0]
                        part = part.rename(columns={date_col: "date"})
                        part["code"] = batch[0]
                        parts.append(part[["code", "date", "adj_close"]])
                if parts:
                    batch_df = pd.concat(parts, ignore_index=True)
                break
            except Exception as exc:
                if attempt + 1 >= retries:
                    log("adj_close_backfill_batch_error", batch_index=i // batch_size, error=f"{type(exc).__name__}: {exc}")
                else:
                    time.sleep(2 * (attempt + 1))
        if not batch_df.empty:
            all_rows.append(batch_df)

    if not all_rows:
        return pd.DataFrame(columns=["code", "date", "adj_close"])
    out = pd.concat(all_rows, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out["adj_close"] = pd.to_numeric(out["adj_close"], errors="coerce")
    return out.dropna(subset=["adj_close"]).drop_duplicates(["code", "date"], keep="last")


def maybe_backfill_pending_adj_close(
    df: pd.DataFrame,
    *,
    fetcher=None,
) -> tuple[pd.DataFrame, dict]:
    """检查待回补的 adj_close 缺口并尝试幂等回补；若上游暂无数据则保留待补状态供后续重试。"""
    before = summarize_price_freshness(df)
    pending_dates = before["pending_adj_close_dates"]
    if not pending_dates:
        return df, {
            "attempted": False,
            "fetched_rows": 0,
            "matched_rows": 0,
            "updated_rows": 0,
            "remaining_pending_dates": [],
            "freshness": before,
        }

    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    if "adj_close" in d.columns:
        pending_rows = d[d["close"].notna() & d["adj_close"].isna()]
    else:
        pending_rows = d[d["close"].notna()]
    pending_tickers = sorted(pending_rows["code"].astype(str).str.strip().str.upper().unique().tolist())
    start_d = date.fromisoformat(pending_dates[0])
    end_d = date.fromisoformat(pending_dates[-1])

    fetch_fn = fetcher or fetch_adj_close_yfinance
    try:
        updates = fetch_fn(pending_tickers, start_d, end_d)
    except Exception as exc:
        log("adj_close_backfill_error", error=f"{type(exc).__name__}: {exc}")
        return df, {
            "attempted": True,
            "fetched_rows": 0,
            "matched_rows": 0,
            "updated_rows": 0,
            "remaining_pending_dates": pending_dates,
            "freshness": before,
            "error": f"{type(exc).__name__}: {exc}",
        }

    if updates is None or updates.empty:
        return df, {
            "attempted": True,
            "fetched_rows": 0,
            "matched_rows": 0,
            "updated_rows": 0,
            "remaining_pending_dates": pending_dates,
            "freshness": before,
        }

    # 仅回补待补日期范围内的行，避免覆盖已验证的历史回补段
    upd = updates.copy()
    upd["date"] = pd.to_datetime(upd["date"]).dt.normalize()
    pending_ts = {pd.Timestamp(x) for x in pending_dates}
    upd = upd[upd["date"].isin(pending_ts)]

    filled_df, stats = backfill_adj_close(df, upd)
    after = stats["freshness"]
    return filled_df, {
        "attempted": True,
        "fetched_rows": int(len(upd)),
        "matched_rows": stats["matched_rows"],
        "updated_rows": stats["updated_rows"],
        "remaining_pending_dates": after["pending_adj_close_dates"],
        "freshness": after,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data", default=str(DATA), help="parquet 路径（测试用）")
    ap.add_argument("--skip-adj-backfill", action="store_true", help="跳过待补 adj_close 自动回补")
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
        code = run(data_path, args.dry_run, skip_adj_backfill=args.skip_adj_backfill)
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


def run(
    data_path: Path,
    dry_run: bool,
    *,
    skip_adj_backfill: bool = False,
    adj_fetcher=None,
) -> int:
    universe = set(json.loads(SECTORS.read_text(encoding="utf-8"))["mapping"].keys())
    sectors = json.loads(SECTORS.read_text(encoding="utf-8"))["mapping"]
    df = pd.read_parquet(data_path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    last = df["date"].max().date()
    today_et = datetime.now(ET).date()
    if (today_et - last).days > MAX_GAP_DAYS:
        raise RuntimeError(f"gap too large: last={last}, today={today_et}")

    new_frames, new_days, holidays = [], [], []
    if last + timedelta(days=1) < today_et:
        api = Massive(read_key())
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

    if new_frames:
        new = pd.concat(new_frames, ignore_index=True)
        new["sector"] = new["code"].map(sectors)
        splits = fetch_splits(api, last + timedelta(days=1), new_days[-1].date(), universe)
        merged = pd.concat([apply_splits(df, splits), new], ignore_index=True)
        merged = merged.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
        missing = {d.date().isoformat(): sorted(universe - set(new.loc[new["date"] == d, "code"])) for d in new_days}
        alerts = jump_alerts(merged, new_days, splits)
    else:
        merged = df
        splits, missing, alerts = [], {}, []

    # 无论当日是否有新收盘日，只要存在待回补的 adj_close 缺口就尝试幂等回补
    backfill_info: dict = {"attempted": False, "updated_rows": 0}
    if not skip_adj_backfill:
        merged, backfill_info = maybe_backfill_pending_adj_close(merged, fetcher=adj_fetcher)

    freshness = summarize_price_freshness(merged)
    changed = bool(new_frames) or int(backfill_info.get("updated_rows", 0)) > 0

    if not changed:
        if not dry_run:
            write_freshness_state(merged, data_path.parent / "freshness.json")
        log(
            "up_to_date",
            last=str(last),
            holidays=holidays,
            adj_close_backfill={k: v for k, v in backfill_info.items() if k != "freshness"},
            freshness=freshness,
        )
        return 0

    summary = dict(
        added_days=[d.date().isoformat() for d in new_days],
        added_rows=sum(len(f) for f in new_frames),
        holidays=holidays,
        splits=[f"{s['code']} {s['execution_date'].date()} {s['split_from']:g}->{s['split_to']:g}" for s in splits],
        missing_per_day={k: v[:20] for k, v in missing.items() if v},
        jump_alerts=alerts,
        adj_close_backfill={k: v for k, v in backfill_info.items() if k != "freshness"},
        total_rows=len(merged),
        freshness=freshness,
        dry_run=dry_run,
    )
    if dry_run:
        log("dry_run", **summary)
        return 0

    tmp = data_path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False)
    if data_path.exists():
        os.replace(data_path, data_path.with_suffix(".parquet.prev"))
    os.replace(tmp, data_path)
    write_freshness_state(merged, data_path.parent / "freshness.json")
    log("updated", **summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
