# -*- coding: utf-8 -*-
# Derived from AlphaSift revision 9f522747caafd3c0b1ddb7e14d5cf44c8580b6cf.
# Licensed under Apache-2.0 and modified for daily_stock_analysis.
"""US GICS industry hotspots from the S&P 500 daily cache.

Data source (read-only, no live fetches, no eastmoney):
- data/screening/sp500_sectors.json — ticker -> GICS sector (11 sectors, 503 tickers)
- data/us_daily/sp500_daily_3y.parquet — split-adjusted S&P 500 daily bars
  (scripts/backfill_us_daily.py). [美股定制] 原读 backtest_lab/data/*.csv（研究目录，已移出仓库）。

Heat/coverage/trend reuse the screening chain's _board_heat_score formula and
hotspot.history.jsonl trend mechanism. Refresh always appends a line to the
same history file so trends appear after >=2 refreshes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.services.screening.industry import (
    _board_heat_score,
    _safe_float,
    _safe_text,
    load_board_heat_trends,
)
from src.services.screening.hotspot import (
    HotspotDetail,
    HotspotResults,
    HotspotStock,
    HotspotSummary,
    classify_hotspot_stage,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SECTORS_FILE = _REPO_ROOT / "data" / "screening" / "sp500_sectors.json"
DEFAULT_DAILY_DATA_FILE = _REPO_ROOT / "data" / "us_daily" / "sp500_daily_3y.parquet"


def load_sp500_sector_map(sectors_file: str | Path | None = None) -> dict[str, str]:
    path = Path(sectors_file) if sectors_file else DEFAULT_SECTORS_FILE
    payload = json.loads(path.read_text(encoding="utf-8"))
    mapping = payload.get("mapping") if isinstance(payload, dict) else None
    if not isinstance(mapping, dict):
        return {}
    cleaned: dict[str, str] = {}
    for ticker, sector in mapping.items():
        ticker_text = str(ticker).strip().upper()
        sector_text = str(sector).strip()
        if ticker_text and sector_text:
            cleaned[ticker_text] = sector_text
    return cleaned


def load_latest_changes(data_file: str | Path | None = None) -> tuple[dict[str, float], str | None]:
    """Change% of every ticker on the dataset's latest common trading day.

    All tickers are compared on the same two dates (latest vs previous trading
    day in the file), so stale or lagging symbols cannot mix different days.
    Returns (ticker -> change_pct, as_of ISO date or None).
    """
    path = Path(data_file) if data_file else DEFAULT_DAILY_DATA_FILE
    if not path.is_file():
        return {}, None
    try:
        df = pd.read_parquet(path, columns=["code", "date", "close"])
    except Exception:
        return {}, None
    if df.empty:
        return {}, None
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    dates = sorted(df["date"].unique())
    if len(dates) < 2:
        return {}, None
    prev_day, last_day = dates[-2], dates[-1]
    pivot = (
        df[df["date"].isin([prev_day, last_day])]
        .pivot_table(index="code", columns="date", values="close", aggfunc="last")
    )
    changes: dict[str, float] = {}
    for code, row in pivot.iterrows():
        prev, last = row.get(prev_day), row.get(last_day)
        if pd.notna(prev) and pd.notna(last) and float(prev) != 0:
            changes[str(code).strip().upper()] = (float(last) - float(prev)) / float(prev) * 100.0
    return changes, pd.Timestamp(last_day).date().isoformat()


def _staleness(as_of: str | None) -> tuple[bool, float | None]:
    """Stale when the data ends before the latest completed US trading day."""
    if not as_of:
        return True, None
    as_of_day = pd.Timestamp(as_of).date()
    try:
        from src.core.trading_calendar import get_effective_trading_date

        expected = get_effective_trading_date("us")
    except Exception:
        expected = None
    close_utc = pd.Timestamp(as_of).tz_localize("America/New_York") + pd.Timedelta(hours=16)
    age_hours = round((pd.Timestamp.now(tz="UTC") - close_utc).total_seconds() / 3600.0, 1)
    stale = bool(expected and as_of_day < pd.Timestamp(expected).date())
    return stale, max(age_hours, 0.0)


def _load_sector_members(
    mapping: dict[str, str],
    changes: dict[str, float],
    source_errors: list[str],
) -> dict[str, list[dict[str, Any]]]:
    per_sector: dict[str, list[dict[str, Any]]] = {}
    for ticker, sector in mapping.items():
        change = changes.get(ticker)
        if change is None:
            source_errors.append(f"{ticker}: missing/invalid daily closes")
            continue
        per_sector.setdefault(sector, []).append({"ticker": ticker, "change_pct": change})
    return per_sector


def build_us_industry_hotspots(
    *,
    top: int = 11,
    history_path: str | Path | None = None,
    sectors_file: str | Path | None = None,
    data_file: str | Path | None = None,
) -> HotspotResults:
    """Build the 11 GICS industry hotspot rows from the S&P 500 daily cache."""
    sectors_path = Path(sectors_file) if sectors_file else DEFAULT_SECTORS_FILE
    data_path = Path(data_file) if data_file else DEFAULT_DAILY_DATA_FILE
    mapping = load_sp500_sector_map(sectors_path)
    if not mapping:
        raise ValueError(f"S&P 500 sector map not found or empty: {sectors_path}")

    source_errors: list[str] = []
    changes, as_of = load_latest_changes(data_path)
    per_sector = _load_sector_members(mapping, changes, source_errors)
    if not per_sector:
        raise ValueError(f"no S&P 500 daily closes available in {data_path}")

    sector_rows: list[dict[str, Any]] = []
    for sector, members in per_sector.items():
        mean_change = sum(m["change_pct"] for m in members) / len(members)
        sector_rows.append(
            {
                "sector": sector,
                "members": members,
                "change_pct": mean_change,
                "coverage": len(members),
            }
        )

    # Rank by mean change, descending (best first). Heat uses the shared
    # formula: base 50 + change*2.5 + rank bonus (max 8), clamped to [0, 100].
    sector_rows.sort(key=lambda row: row["change_pct"], reverse=True)
    for rank, row in enumerate(sector_rows, start=1):
        row["rank"] = rank
        row["heat"] = _board_heat_score(change_pct=row["change_pct"], rank=rank)

    trends: dict[str, dict[str, Any]] = {}
    history_file = Path(history_path) if history_path else None
    if history_file and history_file.is_file():
        try:
            trends = load_board_heat_trends(history_file)
        except Exception:
            trends = {}

    summaries: list[HotspotSummary] = []
    for row in sector_rows:
        trend = trends.get(row["sector"]) if trends else None
        latest = _safe_float(trend.get("board_heat_latest_score")) if trend else None
        if latest is None:
            latest = row["heat"]
        obs = int(_safe_float(trend.get("board_heat_observations")) or 0) if trend else 0
        state = _safe_text(trend.get("board_heat_state")) if trend else ""
        trend_score = _safe_float(trend.get("board_heat_trend_score")) if trend else None
        persistence = _safe_float(trend.get("board_heat_persistence_score")) if trend else None
        cooling = _safe_float(trend.get("board_heat_cooling_score")) if trend else None
        stage = classify_hotspot_stage(
            state=state,
            trend_score=trend_score,
            cooling_score=cooling,
            persistence_score=persistence,
            latest_score=latest,
            observations=obs,
        )
        leaders = sorted(row["members"], key=lambda m: m["change_pct"], reverse=True)[:3]
        summaries.append(
            HotspotSummary(
                topic=row["sector"],
                name=row["sector"],
                source="sp500_daily_cache",
                rank=row["rank"],
                change_pct=round(row["change_pct"], 4),
                heat_score=round(latest, 4),
                trend_score=trend_score,
                persistence_score=persistence,
                cooling_score=cooling,
                observations=obs,
                state=state,
                stage=stage,
                sample_stock_count=row["coverage"],
                leaders=[m["ticker"] for m in leaders],
                leader_stocks=[
                    HotspotStock(
                        code=m["ticker"],
                        name=m["ticker"],
                        change_pct=round(m["change_pct"], 4),
                        source="sp500_daily_cache",
                    )
                    for m in leaders
                ],
                quality_status="available",
                canonical_topic=row["sector"],
                aliases=[row["sector"]],
                source_errors=[],
            )
        )

    max_rows = max(1, min(int(top or 11), 50))
    selected = summaries[:max_rows]
    stale, stale_age_hours = _staleness(as_of)
    return HotspotResults(
        selected,
        provider_used=f"us_gics:sp500_daily@{as_of}",
        fallback_used=False,
        source_errors=source_errors,
        stale=stale,
        stale_age_hours=stale_age_hours,
    )


def build_us_industry_hotspot_detail(
    topic: str,
    *,
    top_stocks: int = 10,
    history_path: str | Path | None = None,
    sectors_file: str | Path | None = None,
    data_file: str | Path | None = None,
) -> HotspotDetail:
    """Build one GICS industry detail view (stocks + summary)."""
    topic_text = _safe_text(topic)
    source_errors: list[str] = []
    mapping = load_sp500_sector_map(sectors_file)
    changes, _as_of = load_latest_changes(data_file)
    per_sector = _load_sector_members(mapping, changes, source_errors)

    members = per_sector.get(topic_text) or []
    if not members:
        # Case-insensitive match against sector names
        topic_lower = topic_text.lower()
        for sector, sector_members in per_sector.items():
            if sector.lower() == topic_lower:
                members = sector_members
                topic_text = sector
                break
    if not members:
        raise ValueError(f"S&P 500 GICS sector not found: {topic}")

    mean_change = sum(m["change_pct"] for m in members) / len(members)
    ranked = sorted(per_sector.items(), key=lambda item: sum(m["change_pct"] for m in item[1]) / len(item[1]), reverse=True)
    rank = next((i for i, (sector, _) in enumerate(ranked, start=1) if sector == topic_text), None)
    heat = _board_heat_score(change_pct=mean_change, rank=rank)

    trends: dict[str, dict[str, Any]] = {}
    history_file = Path(history_path) if history_path else None
    if history_file and history_file.is_file():
        try:
            trends = load_board_heat_trends(history_file)
        except Exception:
            trends = {}
    trend = trends.get(topic_text) if trends else None
    obs = int(_safe_float(trend.get("board_heat_observations")) or 0) if trend else 0
    state = _safe_text(trend.get("board_heat_state")) if trend else ""
    trend_score = _safe_float(trend.get("board_heat_trend_score")) if trend else None
    persistence = _safe_float(trend.get("board_heat_persistence_score")) if trend else None
    cooling = _safe_float(trend.get("board_heat_cooling_score")) if trend else None
    latest = _safe_float(trend.get("board_heat_latest_score")) if trend else None
    if latest is None:
        latest = heat
    stage = classify_hotspot_stage(
        state=state,
        trend_score=trend_score,
        cooling_score=cooling,
        persistence_score=persistence,
        latest_score=latest,
        observations=obs,
    )

    member_sorted = sorted(members, key=lambda m: m["change_pct"], reverse=True)
    leaders = member_sorted[: max(1, min(int(top_stocks or 10), 30))]
    stocks = [
        HotspotStock(
            code=m["ticker"],
            name=m["ticker"],
            change_pct=round(m["change_pct"], 4),
            source="sp500_daily_cache",
        )
        for m in leaders
    ]
    summary = HotspotSummary(
        topic=topic_text,
        name=topic_text,
        source="sp500_daily_cache",
        rank=rank,
        change_pct=round(mean_change, 4),
        heat_score=round(latest, 4),
        trend_score=trend_score,
        persistence_score=persistence,
        cooling_score=cooling,
        observations=obs,
        state=state,
        stage=stage,
        sample_stock_count=len(members),
        leaders=[m["ticker"] for m in leaders[:3]],
        leader_stocks=stocks[:3],
        quality_status="available",
        canonical_topic=topic_text,
        aliases=[topic_text],
        source_errors=[],
    )
    return HotspotDetail(
        summary=summary,
        stocks=stocks,
        timeline=[],
        route=[],
    )
