"""Smoke tests for the Alpha158 quant factor API.

The heavy work (LightGBM model + 481-symbol universe snapshot) is mocked here so
the tests stay fast and never need the trained model files on disk.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event
from types import SimpleNamespace
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from src.services.quant_factor_service import Alpha158QuantService


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


SAMPLE_ITEM = {
    "code": "AAPL",
    "available": True,
    "bars": 195,
    "as_of": "2026-11-27",
    "data_source": "YfinanceFetcher",
    "model_score_pct": 0.074,
    "model_percentile": 0.2,
    "composite_z": 0.0604,
    "universe_percentile": 66.5,
    "signal": "profile_mid",
    "category_scores": {
        "trend": {"label": "趋势/动量", "score": 61.0, "mean_z": 0.22},
        "volume": {"label": "量能", "score": 58.5, "mean_z": 0.17},
        "volatility": {"label": "波动率", "score": 72.3, "mean_z": 0.446},
        "kbar": {"label": "K线形态", "score": 60.0, "mean_z": 0.0},
        "price": {"label": "价格", "score": 50.0, "mean_z": 0.0},
    },
    "display_features": [
        {"name": "MACD", "label": "MACD", "category": "trend", "value": 0.0123, "z": 0.55},
    ],
    "top_features": [
        {"name": "VMA5", "label": "VMA5", "category": "volume", "value": 2.5351, "z": 2.535},
    ],
}


class StubService:
    trained = True

    def get_panel(self, codes, days=140):
        return {
            "available": True,
            "model": "LightGBM (Alpha158)",
            "model_trained_at": "2026-11-27T15:37:08",
            "label_convention": "Ref($close,-2)/Ref($close,-1)-1",
            "walk_forward": [
                {"days": 251, "pearson_ic": -0.0113, "spearman_ic": -0.0078, "long_top_quintile_net_pct": -0.278}
            ],
            "avg_pearson_ic": -0.000388,
            "avg_spearman_ic": -0.00316,
            "avg_long_net_pct_per_day": -0.228,
            "alpha_verdict": {
                "level": "no_alpha",
                "note": "OOS IC 接近 0",
                "avg_oos_ic": -0.000388,
                "positive_ic_years": 2,
                "total_years": 5,
                "avg_net_long_pct_per_day": -0.228,
            },
            "composite_ic_by_year": [{"year": 2025, "ic": 0.0182, "gross_spread_pct": 0.149, "net_long_pct": -0.119}],
            "composite_note": "headline 因子分 = 158 个 Alpha158 因子 z-score 的均值在 universe 中的分位",
            "universe_size": 481,
            "snapshot_as_of": "2026-11-25",
            "caveats": ["universe 是当前 S&P500 成分股 -> 幸存者偏差"],
            "items": [dict(SAMPLE_ITEM, code=code) for code in codes],
        }

def test_quant_factors_endpoint(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(Alpha158QuantService, "get_panel", StubService.get_panel)
    response = client.get("/api/v1/quant/factors?codes=AAPL,MSFT")
    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is True
    assert payload["alpha_verdict"]["level"] == "no_alpha"
    assert payload["composite_ic_by_year"][0]["year"] == 2025
    codes = [item["code"] for item in payload["items"]]
    assert codes == ["AAPL", "MSFT"]
    assert payload["items"][0]["universe_percentile"] == 66.5
    assert payload["items"][0]["signal"] == "profile_mid"


def test_quant_factors_deduplicates_and_caps_codes(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(Alpha158QuantService, "get_panel", StubService.get_panel)
    response = client.get("/api/v1/quant/factors?codes=AAPL,AAPL,NVDA")
    assert response.status_code == 200
    assert [item["code"] for item in response.json()["items"]] == ["AAPL", "NVDA"]

    too_many = ",".join(f"S{i}" for i in range(60))
    response = client.get(f"/api/v1/quant/factors?codes={too_many}")
    assert response.status_code == 200
    assert len(response.json()["items"]) == 50


def test_quant_factors_requires_at_least_one_code(client: TestClient) -> None:
    response = client.get("/api/v1/quant/factors")
    assert response.status_code == 400


class StubModelService:
    _meta = {
        "model": "LightGBM (Alpha158)",
        "trained_at": "2026-11-27T15:37:08",
        "universe_size": 481,
        "rows": 1260908,
        "date_range": ["2016-01-04", "2026-11-25"],
        "label": "Ref($close,-2)/Ref($close,-1)-1",
        "cost_model": {"one_way_bps": 15},
        "walk_forward": [{"days": 251, "pearson_ic": -0.0113}],
        "avg_pearson_ic": -0.000388,
        "avg_spearman_ic": -0.00316,
        "avg_long_net_pct_per_day": -0.228,
        "avg_long_short_net_pct_per_day": -0.133,
        "alpha_verdict": {"level": "no_alpha", "avg_oos_ic": -0.000388},
        "top_features": [{"feature": "VMA5", "importance": 1234.5}],
        "caveats": ["universe 是当前 S&P500 成分股 -> 幸存者偏差"],
    }

    def _load_model(self) -> bool:
        return True

    def get_panel(self, codes, days=140):
        return {"available": False, "reason": "model_not_trained", "hint": "训练模型", "items": []}


def test_quant_model_endpoint(client: TestClient, monkeypatch) -> None:
    from api.v1.endpoints import quant as quant_endpoint

    monkeypatch.setattr(quant_endpoint, "get_quant_service", lambda: StubModelService())
    response = client.get("/api/v1/quant/model")
    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is True
    assert payload["universe_size"] == 481
    assert payload["alpha_verdict"]["level"] == "no_alpha"


def test_quant_factors_reports_untrained_model(client: TestClient, monkeypatch) -> None:
    def untrained_panel(self, codes, days=140):
        return {
            "available": False,
            "reason": "model_not_trained",
            "hint": "运行 `python scripts/train_alpha158.py --snapshot` 训练 universe 模型",
            "items": [],
        }

    monkeypatch.setattr(Alpha158QuantService, "get_panel", untrained_panel)
    response = client.get("/api/v1/quant/factors?code=AAPL")
    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is False
    assert "train_alpha158.py" in payload["hint"]

def test_quant_factors_rejects_non_us_codes(client: TestClient) -> None:
    response = client.get("/api/v1/quant/factors?codes=600519")
    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is True
    item = payload["items"][0]
    assert item["available"] is False
    assert item["reason"] == "unsupported_market"
    assert "Alpha158" in (item["hint"] or "")



def test_alpha158_cold_concurrent_requests_wait_for_metadata(tmp_path, monkeypatch) -> None:
    model_started = Event()
    release_model = Event()
    contender_started = Event()

    def load_booster(**kwargs):
        model_started.set()
        assert release_model.wait(timeout=5)
        return object()

    monkeypatch.setitem(sys.modules, "lightgbm", SimpleNamespace(Booster=load_booster))
    (tmp_path / "alpha158_lgbm.txt").touch()
    (tmp_path / "alpha158_model_meta.json").write_text('{"model": "test-model"}', encoding="utf-8")
    service = Alpha158QuantService(str(tmp_path))

    def read_panel():
        contender_started.set()
        return service.get_panel(["600519"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(service._load_model)
        try:
            assert model_started.wait(timeout=5)
            second = pool.submit(read_panel)
            assert contender_started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            release_model.set()
        assert first.result(timeout=5) is True
        assert second.result(timeout=5)["model"] == "test-model"


def test_alpha158_retries_missing_bars_and_caches_by_requested_window(monkeypatch) -> None:
    from src.services import quant_factor_service

    service = Alpha158QuantService()
    monkeypatch.setattr(service, "_load_model", lambda: True)
    service._booster = SimpleNamespace(predict=lambda _features: [0.01])
    features = pd.DataFrame([[0.0] * len(quant_factor_service.FEATURE_NAMES)])
    monkeypatch.setattr(quant_factor_service, "compute_alpha158", lambda _bars: features)
    calls = []

    def fetch_bars(code, days):
        calls.append((code, days))
        if len(calls) == 1:
            raise RuntimeError("temporary data outage")
        dates = pd.date_range("2026-01-01", periods=days)
        return pd.DataFrame({"date": dates}), "fixture"

    monkeypatch.setattr(service, "fetch_bars", fetch_bars)
    assert service.get_panel(["AAPL"], days=61)["items"][0]["reason"] == "insufficient_history"
    assert service.get_panel(["AAPL"], days=61)["items"][0]["bars"] == 61
    assert service.get_panel(["AAPL"], days=90)["items"][0]["bars"] == 90
    assert service.get_panel(["AAPL"], days=61)["items"][0]["bars"] == 61
    assert calls == [("AAPL", 61), ("AAPL", 61), ("AAPL", 90)]
