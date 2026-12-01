# -*- coding: utf-8 -*-
"""[美股定制] US screening reads the local S&P 500 daily cache instead of live fetches.

Data (all local, no network at screening time):
- data/us_daily/sp500_daily_3y.parquet  split-adjusted daily bars (scripts/backfill_us_daily.py,
  refreshed nightly by scripts/update_us_daily.py via launchd)
- data/us_daily/fundamentals.json      shares outstanding / PE / PB / name per ticker
  (scripts/refresh_us_fundamentals.py, weekly)
- data/screening/sp500_sectors.json    ticker -> GICS sector

Tickers use the dataset convention (BRK-B); BRK.B / brk.b are accepted on lookup.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DAILY_FILE = _REPO_ROOT / "data" / "us_daily" / "sp500_daily_3y.parquet"
DEFAULT_FUNDAMENTALS_FILE = _REPO_ROOT / "data" / "us_daily" / "fundamentals.json"
DEFAULT_SECTORS_FILE = _REPO_ROOT / "data" / "screening" / "sp500_sectors.json"
CACHE_SOURCE = "us_daily_cache"

_US_TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
_lock = threading.Lock()
_state: dict[str, Any] = {"key": None, "frame": None, "groups": None}


def is_us_ticker(code: object) -> bool:
    return bool(_US_TICKER_RE.fullmatch(str(code or "").strip().upper()))


def to_cache_code(code: object) -> str:
    return str(code or "").strip().upper().replace(".", "-")


def _load(path: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load once per file version (path + mtime + size); reloads after the nightly update."""
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _lock:
        if _state["key"] == key:
            return _state["frame"], _state["groups"]
        frame = pd.read_parquet(path, columns=["code", "date", "open", "high", "low", "close", "volume"])
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        frame = frame.dropna(subset=["close"]).sort_values(["code", "date"]).reset_index(drop=True)
        groups = {code: grp.reset_index(drop=True) for code, grp in frame.groupby("code", sort=False)}
        _state.update(key=key, frame=frame, groups=groups)
        return frame, groups


def cache_available(path: str | Path | None = None) -> bool:
    return Path(path or DEFAULT_DAILY_FILE).is_file()


def get_history(code: object, *, lookback_days: int = 120, path: str | Path | None = None) -> pd.DataFrame | None:
    """Last `lookback_days` trading bars for one ticker, or None when not cached."""
    file = Path(path or DEFAULT_DAILY_FILE)
    if not file.is_file():
        return None
    _, groups = _load(file)
    grp = groups.get(to_cache_code(code))
    if grp is None or grp.empty:
        return None
    out = grp.tail(max(int(lookback_days or 0), 30)).copy()
    out["date"] = out["date"].dt.date
    out["amount"] = out["close"] * out["volume"]
    out = out[["date", "open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    out.attrs.update(source=CACHE_SOURCE, daily_source=CACHE_SOURCE)
    return out


def cache_staleness(last_day: date, *, now: datetime | None = None) -> tuple[str | None, int | None, date | None]:
    """Compare the cache's last bar with the latest completed NYSE session.

    Returns (message, lag_sessions, expected_day). lag_sessions is None when the
    calendar is unavailable; that is reported too instead of assumed fresh.
    The nightly update runs after US midnight ET, so for a few hours after each
    close a 1-session lag is expected; it is still reported so the page says which
    day the numbers are from.
    """
    from src.core.trading_calendar import get_effective_trading_date, get_trading_dates

    expected = get_effective_trading_date("us", current_time=now)
    if last_day >= expected:
        return None, 0, expected
    sessions = get_trading_dates("us", last_day, expected)
    if sessions is None:
        return (f"美股日线缓存截止 {last_day.isoformat()}，交易日历不可用，无法确认是否过期；"
                f"本次选股按该日数据计算", None, expected)
    lag = max(len(sessions) - 1, 0)  # sessions after last_day up to and including expected
    if lag == 0:
        return None, 0, expected
    return (f"美股日线缓存截止 {last_day.isoformat()}，比最近已收盘交易日 {expected.isoformat()} "
            f"落后 {lag} 个交易日；本次选股用的是旧数据（每晚美东 01:07 自动更新，"
            f"见 data/us_daily/update.log）", lag, expected)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_snapshot(
    *,
    path: str | Path | None = None,
    fundamentals_path: str | Path | None = None,
    sectors_path: str | Path | None = None,
    volume_window: int = 20,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Snapshot rows for every cached ticker on the latest common trading day.

    A cache that lags the latest completed NYSE session is still used (yesterday's
    data beats a half-empty live fetch), but never silently: the lag is reported in
    ``source_errors`` and ``attrs['cache_stale']`` so the page shows it.
    """
    file = Path(path or DEFAULT_DAILY_FILE)
    frame, _ = _load(file)
    dates = sorted(frame["date"].unique())
    if len(dates) < 2:
        raise RuntimeError(f"US daily cache has fewer than 2 trading days: {file}")
    last_day = dates[-1]
    window = dates[-(volume_window + 2):]  # prev window + previous day + last day
    recent = frame[frame["date"].isin(window)]

    last = recent[recent["date"] == last_day].set_index("code")
    prev_close = recent[recent["date"] == dates[-2]].set_index("code")["close"]
    hist_vol = recent[recent["date"] < last_day].groupby("code")["volume"].apply(lambda s: s.tail(volume_window).mean())

    fundamentals = _read_json(Path(fundamentals_path or DEFAULT_FUNDAMENTALS_FILE)).get("tickers", {})
    sectors = _read_json(Path(sectors_path or DEFAULT_SECTORS_FILE)).get("mapping", {})

    rows = []
    for code, bar in last.iterrows():
        info = fundamentals.get(code, {}) or {}
        price, volume = float(bar["close"]), float(bar["volume"] or 0)
        prev = prev_close.get(code)
        shares = info.get("shares")
        avg_vol = hist_vol.get(code)
        market_cap = price * float(shares) if shares else None
        rows.append({
            "code": code,
            "trading_date": pd.Timestamp(last_day).date().isoformat(),
            "name": info.get("name") or code,
            "price": price,
            "change_pct": round((price / float(prev) - 1) * 100, 2) if prev else None,
            "amount": round(price * volume, 0),
            "total_mv": market_cap,
            "circ_mv": market_cap,
            "pe_ratio": info.get("pe"),
            "pb_ratio": info.get("pb"),
            "volume_ratio": round(volume / float(avg_vol), 2) if avg_vol else None,
            "turnover_rate": round(volume / float(shares) * 100, 4) if shares else None,
            "industry": sectors.get(code, ""),
        })

    df = pd.DataFrame(rows)
    for col in ("price", "change_pct", "amount", "total_mv", "circ_mv", "pe_ratio", "pb_ratio",
                "volume_ratio", "turnover_rate"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["price"] > 0].reset_index(drop=True)

    source_errors: list[str] = []
    missing_fund = int(df["total_mv"].isna().sum())
    if missing_fund:
        source_errors.append(f"{missing_fund} symbol(s) without cached shares outstanding (market cap / turnover unavailable)")
    stale_message, lag_sessions, expected_day = cache_staleness(pd.Timestamp(last_day).date(), now=now)
    if stale_message:
        source_errors.insert(0, stale_message)
    df.attrs["cache_stale"] = lag_sessions != 0  # None = calendar unknown, not assumed fresh
    df.attrs["cache_lag_sessions"] = lag_sessions
    df.attrs["cache_expected_trading_date"] = expected_day.isoformat() if expected_day else None
    df.attrs["snapshot_source"] = CACHE_SOURCE
    df.attrs["snapshot_trading_date"] = pd.Timestamp(last_day).date().isoformat()
    df.attrs["source_errors"] = source_errors
    return df
