# -*- coding: utf-8 -*-
"""Screening daily features expose the DSA report composite score."""

import numpy as np
import pandas as pd

from src.services.screening.daily import compute_daily_features
from src.services.screening.filter import apply_hard_filters
from src.services.screening.models import HardFilterConfig
from src.stock_analyzer import StockTrendAnalyzer


def _history(n: int) -> pd.DataFrame:
    close = 100 + np.cumsum(np.random.default_rng(7).normal(0.3, 1.0, n))
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n, freq="B"),
        "open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1e6,
    })


def test_composite_score_matches_stock_trend_analyzer():
    hist = _history(120)
    features = compute_daily_features(hist)
    expected = StockTrendAnalyzer().analyze(hist, "X").signal_score
    assert features["composite_score"] == expected


def test_composite_score_is_none_with_insufficient_bars():
    assert compute_daily_features(_history(10))["composite_score"] is None


def test_composite_score_min_filter():
    df = pd.DataFrame([
        {"code": "A", "name": "A", "composite_score": 72},
        {"code": "B", "name": "B", "composite_score": 55},
        {"code": "C", "name": "C", "composite_score": None},
    ])
    kept = apply_hard_filters(df, HardFilterConfig(exclude_st=False, composite_score_min=60))
    assert list(kept["code"]) == ["A"]
