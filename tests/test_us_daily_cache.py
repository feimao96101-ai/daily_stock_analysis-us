"""[美股定制] US screening reads the local daily cache; US tickers never hit A-share sources."""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd
import pytest

from src.services.screening import us_daily_cache


@pytest.fixture()
def cache_files(tmp_path):
    days = pd.bdate_range("2026-10-01", periods=25)
    rows = []
    for code, base in (("NVDA", 100.0), ("BRK-B", 500.0)):
        for i, day in enumerate(days):
            rows.append({"code": code, "date": day, "open": base + i, "high": base + i + 1,
                         "low": base + i - 1, "close": base + i, "adj_close": base + i,
                         "volume": 1000.0 if i < 24 else 3000.0, "sector": "X"})
    daily = tmp_path / "daily.parquet"
    pd.DataFrame(rows).to_parquet(daily, index=False)
    fundamentals = tmp_path / "fund.json"
    fundamentals.write_text(json.dumps({"tickers": {"NVDA": {"shares": 10.0, "pe": 20.0, "pb": 5.0, "name": "NVIDIA"}}}))
    sectors = tmp_path / "sectors.json"
    sectors.write_text(json.dumps({"mapping": {"NVDA": "Information Technology", "BRK-B": "Financials"}}))
    return daily, fundamentals, sectors


def test_us_ticker_detection():
    assert us_daily_cache.is_us_ticker("NVDA")
    assert us_daily_cache.is_us_ticker("brk.b")
    assert not us_daily_cache.is_us_ticker("600519")
    assert not us_daily_cache.is_us_ticker("00700")


def test_snapshot_from_cache(cache_files):
    daily, fundamentals, sectors = cache_files
    snap = us_daily_cache.build_snapshot(path=daily, fundamentals_path=fundamentals, sectors_path=sectors)
    nvda = snap.set_index("code").loc["NVDA"]
    assert snap.attrs["snapshot_source"] == us_daily_cache.CACHE_SOURCE
    assert nvda["price"] == 124.0
    assert nvda["change_pct"] == round((124 / 123 - 1) * 100, 2)
    assert nvda["volume_ratio"] == 3.0          # 3000 vs prior 20-day mean of 1000
    assert nvda["total_mv"] == 1240.0           # price * cached shares
    assert nvda["industry"] == "Information Technology"
    # BRK-B has no cached shares: market cap stays empty and is reported
    assert pd.isna(snap.set_index("code").loc["BRK-B", "total_mv"])
    assert snap.attrs["source_errors"]


def test_history_accepts_dot_tickers(cache_files):
    daily, _, _ = cache_files
    hist = us_daily_cache.get_history("BRK.B", lookback_days=10, path=daily)
    assert hist is not None and len(hist) == 25  # lookback is floored at 30 bars; only 25 exist
    assert list(hist.columns) == ["date", "open", "high", "low", "close", "volume", "amount"]
    assert us_daily_cache.get_history("ZZZZ", path=daily) is None


def test_dsa_daily_history_does_not_zero_pad_us_tickers():
    from src.services import screening_service

    with patch("src.services.history_loader.load_history_df", return_value=(None, "x")) as loader:
        screening_service.get_dsa_daily_history("NVDA")
        screening_service.get_dsa_daily_history("amd")
        screening_service.get_dsa_daily_history("1")
    codes = [call.args[0] for call in loader.call_args_list]
    assert codes == ["NVDA", "AMD", "000001"]


def test_us_auto_daily_fetch_never_touches_a_share_sources(cache_files):
    from src.services.screening import daily

    path, _, _ = cache_files
    a_share = ["_fetch_daily_akshare", "_fetch_daily_tencent", "_fetch_daily_sina",
               "_fetch_daily_tushare", "_fetch_daily_baostock"]
    guards = {name: patch.object(daily, name, side_effect=AssertionError(f"{name} called")) for name in a_share}
    with patch.object(us_daily_cache, "DEFAULT_DAILY_FILE", path):
        mocks = {name: g.start() for name, g in guards.items()}
        try:
            hist = daily.fetch_daily_history("NVDA", lookback_days=60, source="auto")
        finally:
            for g in guards.values():
                g.stop()
    assert hist.attrs["daily_source_order"] == [us_daily_cache.CACHE_SOURCE]
    assert all(m.call_count == 0 for m in mocks.values())


def test_snapshot_fresh_cache_has_no_stale_warning(cache_files):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    daily, fundamentals, sectors = cache_files  # last bar 2026-11-04 (Wed)
    now = datetime(2026, 11, 4, 17, 0, tzinfo=ZoneInfo("America/New_York"))
    snap = us_daily_cache.build_snapshot(path=daily, fundamentals_path=fundamentals,
                                         sectors_path=sectors, now=now)
    assert snap.attrs["cache_stale"] is False
    assert snap.attrs["cache_lag_sessions"] == 0
    assert not any("缓存截止" in e for e in snap.attrs["source_errors"])


def test_snapshot_stale_cache_is_reported_not_silent(cache_files):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    daily, fundamentals, sectors = cache_files
    # Monday before the close: latest completed session is Fri 2026-11-06 -> 2 sessions behind
    now = datetime(2026, 11, 9, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    snap = us_daily_cache.build_snapshot(path=daily, fundamentals_path=fundamentals,
                                         sectors_path=sectors, now=now)
    assert snap.attrs["cache_stale"] is True
    assert snap.attrs["cache_lag_sessions"] == 2
    assert snap.attrs["cache_expected_trading_date"] == "2026-11-06"
    assert "落后 2 个交易日" in snap.attrs["source_errors"][0]
    assert len(snap) == 2  # still screened on yesterday's cache, not dropped


def test_staleness_reports_when_calendar_unavailable():
    from datetime import date

    with patch("src.core.trading_calendar.get_trading_dates", return_value=None), \
         patch("src.core.trading_calendar.get_effective_trading_date", return_value=date(2026, 11, 6)):
        message, lag, expected = us_daily_cache.cache_staleness(date(2026, 11, 4))
    assert lag is None and expected == date(2026, 11, 6)
    assert "无法确认" in message
