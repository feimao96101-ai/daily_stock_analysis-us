# -*- coding: utf-8 -*-
"""第 2 期（因子与数据）单元测试。

验证覆盖：
1. data/quant.db 严格包含 6 张必需表，与 data/stock_analysis.db 完全隔离（绝不触碰后者）。
2. factor_registry 硬规则：全量入库，IC 只拦选股；Alpha158 强制 role='profile_only' 且 screening_eligible=False。
3. 1 分钟 Parquet 适配器（MinuteParquetAdapter）：谓词下推按 ticker 读取、自动去重、多周期重采样与 manifest 摘要。
4. 287 个 Vibe-Trading 美股可用因子发现数量严格为 287（academic 12 + alpha101 101 + fundamental 20 + qlib158 154）。
5. /api/v1/quant/registry/* 与 /api/v1/quant/data/* 路由端到端验证。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pandas as pd
import pytest

from api.v1.endpoints.quant import router as quant_router
from src.quant.factor_registry_pipeline import (
    DEFAULT_VIBE_ALPHAS_DIR,
    discover_vibe_trading_factors,
    load_sp500_daily_panel,
)
from src.quant.minute_adapter import DEFAULT_MINUTE_PARQUET_DIR, MinuteParquetAdapter
from src.quant.quant_db import DEFAULT_QUANT_DB_PATH, REQUIRED_TABLES, QuantDatabase


class TestQuantDatabaseSchemaAndPolicy:
    def test_creates_six_tables_isolated_from_stock_analysis_db(self, tmp_path: Path):
        db_file = tmp_path / "quant.db"
        stock_db = tmp_path / "stock_analysis.db"
        assert not stock_db.exists()

        db = QuantDatabase(db_file)
        tables = set(db.list_tables())
        assert set(REQUIRED_TABLES).issubset(tables)
        assert len(REQUIRED_TABLES) == 6
        assert not stock_db.exists()

    def test_alpha158_forced_profile_only_and_ic_only_gates_screening(self, tmp_path: Path):
        db = QuantDatabase(tmp_path / "quant.db")

        # 即使试图给 Alpha158 传 screening_eligible=True，数据库层也强制拦截为 False
        db.upsert_factor(
            {
                "factor_id": "dsa_alpha158_kmid",
                "name": "DSA Alpha158 KMID",
                "source": "dsa_alpha158",
                "family": "alpha158",
                "role": "profile_only",
                "ic_status": "passed",
                "screening_eligible": True,  # 必须被强制压成 False
                "rank_ic_mean": 0.03,
            }
        )
        # 普通候选因子：通过 IC -> screening_eligible=True
        db.upsert_factor(
            {
                "factor_id": "academic_carhart_mom",
                "name": "Carhart Momentum",
                "source": "vibe_academic",
                "family": "academic",
                "role": "candidate_signal",
                "ic_status": "passed",
                "screening_eligible": True,
                "rank_ic_mean": 0.035,
            }
        )
        # 普通候选因子：未通过 IC -> 仍在注册表中，但 screening_eligible=False
        db.upsert_factor(
            {
                "factor_id": "alpha101_001",
                "name": "Alpha 001",
                "source": "vibe_alpha101",
                "family": "alpha101",
                "role": "candidate_signal",
                "ic_status": "failed",
                "screening_eligible": False,
                "rank_ic_mean": 0.004,
            }
        )

        total, all_items = db.list_factors(limit=50)
        assert total == 3
        by_id = {it["factor_id"]: it for it in all_items}
        assert by_id["dsa_alpha158_kmid"]["role"] == "profile_only"
        assert by_id["dsa_alpha158_kmid"]["screening_eligible"] is False
        assert by_id["academic_carhart_mom"]["screening_eligible"] is True
        assert by_id["alpha101_001"]["screening_eligible"] is False

        summary = db.get_registry_summary()
        assert summary["total_factors"] == 3
        assert summary["screening_eligible_count"] == 1
        assert summary["profile_only_count"] == 1


class TestMinuteParquetAdapter:
    def test_load_dedup_and_resample_synthetic_parquet(self, tmp_path: Path):
        ts = pd.date_range("2026-03-02 14:30:00", periods=10, freq="1min", tz="UTC")
        df = pd.DataFrame(
            {
                "timestamp": list(ts) + [ts[0]],  # 故意注入 1 条重复行
                "ticker": ["AAPL"] * 11,
                "open": [100.0 + i for i in range(10)] + [100.0],
                "high": [101.0 + i for i in range(10)] + [101.0],
                "low": [99.0 + i for i in range(10)] + [99.0],
                "close": [100.5 + i for i in range(10)] + [100.5],
                "volume": [1000.0] * 11,
            }
        )
        pq_file = tmp_path / "ohlcv_test.parquet"
        df.to_parquet(pq_file, index=False)

        adapter = MinuteParquetAdapter(tmp_path)
        manifest = adapter.inspect_manifest()
        assert manifest["available"] is True
        assert manifest["row_count"] == 11

        bars_1m = adapter.load_bars("AAPL", resample="1m", deduplicate=True)
        assert len(bars_1m) == 10

        bars_5m = adapter.load_bars("AAPL", resample="5m", deduplicate=True)
        assert len(bars_5m) == 2
        assert float(bars_5m.iloc[0]["volume"]) == 5000.0
        assert float(bars_5m.iloc[0]["open"]) == 100.0
        assert float(bars_5m.iloc[0]["close"]) == 104.5

    @pytest.mark.skipif(
        not DEFAULT_MINUTE_PARQUET_DIR.exists(),
        reason="本地未拉取 us_1m_ohlcv parquet",
    )
    def test_real_us_1m_parquet_predicate_pushdown(self):
        adapter = MinuteParquetAdapter(DEFAULT_MINUTE_PARQUET_DIR)
        manifest = adapter.inspect_manifest()
        assert manifest["available"] is True
        assert manifest["row_count"] > 30_000_000

        aapl_5m = adapter.load_bars(
            "AAPL",
            start="2026-03-02T14:30:00Z",
            end="2026-03-02T21:00:00Z",
            resample="5m",
            limit=100,
        )
        assert len(aapl_5m) > 50
        assert set(aapl_5m["ticker"].unique()) == {"AAPL"}


class TestVibeTradingDiscoveryAndRealQuantDB:
    @pytest.mark.skipif(
        not DEFAULT_VIBE_ALPHAS_DIR.exists(),
        reason="本地未拉取 vibe_trading_alphas",
    )
    def test_discovers_exact_287_us_vibe_factors(self):
        specs = discover_vibe_trading_factors(DEFAULT_VIBE_ALPHAS_DIR)
        assert len(specs) == 287
        by_fam = {}
        for s in specs:
            by_fam[s["family"]] = by_fam.get(s["family"], 0) + 1
        assert by_fam == {"academic": 12, "alpha101": 101, "fundamental": 20, "qlib158": 154}

    def test_sp500_loader_separates_close_and_adj_close_and_excludes_all_nan_dirty_dates(self, tmp_path):
        import numpy as np

        # 1. 真实 parquet：close_raw 覆盖至 >= 2026-12-01；连续复权 adj_close 严禁直接填成普通 close
        panel, _raw, dirty = load_sp500_daily_panel()
        assert panel["freshness"]["close_date_end"] >= "2026-12-01"
        assert pd.Timestamp("2026-12-01") in panel["close_raw"].index
        assert "2026-11-30" not in dirty
        assert "2026-12-01" not in dirty
        # 未回补的日期绝不能被混入连续复权序列 adj_close
        for pending_d in panel["freshness"]["pending_adj_close_dates"]:
            assert pd.Timestamp(pending_d) not in panel["adj_close"].index

        # 2. 合成 parquet：验证 11-30 缺 adj_close 保留在 close_raw + pending_adj_close_dates，
        #    12-01 双空真正脏日被记入 dirty_dates 且剔除
        syn = pd.DataFrame(
            [
                {"code": "NVDA", "date": "2026-11-27", "open": 151.9, "high": 152.0, "low": 145.4, "close": 150.49, "adj_close": 150.49, "volume": 1000.0, "sector": "Tech"},
                {"code": "NVDA", "date": "2026-11-30", "open": 147.3, "high": 153.5, "low": 146.9, "close": 152.55, "adj_close": np.nan, "volume": 1100.0, "sector": "Tech"},
                {"code": "NVDA", "date": "2026-12-01", "open": np.nan, "high": np.nan, "low": np.nan, "close": np.nan, "adj_close": np.nan, "volume": np.nan, "sector": "Tech"},
            ]
        )
        syn_path = tmp_path / "syn_sp500.parquet"
        syn.to_parquet(syn_path, index=False)
        syn_panel, _syn_raw, syn_dirty = load_sp500_daily_panel(syn_path)
        assert syn_panel["freshness"]["close_date_end"] == "2026-11-30"
        assert syn_panel["freshness"]["adj_close_date_end"] == "2026-11-27"
        assert syn_panel["freshness"]["pending_adj_close_dates"] == ["2026-11-30"]
        assert pd.Timestamp("2026-11-30") in syn_panel["close_raw"].index
        assert pd.Timestamp("2026-11-30") not in syn_panel["adj_close"].index
        assert syn_dirty == ["2026-12-01"]
        assert pd.Timestamp("2026-12-01") not in syn_panel["adj_close"].index

    def test_missing_adj_close_column_keeps_close_raw_and_blocks_factor_validation(self, tmp_path):
        from src.quant.factor_registry_pipeline import run_full_factor_registration_and_ic

        # 构造完全移除 adj_close 列的 parquet（含 2026-12-01 NVDA 156.67）
        no_adj = pd.DataFrame(
            [
                {"code": "NVDA", "date": "2026-11-27", "open": 151.90, "high": 151.98, "low": 145.39, "close": 150.49, "volume": 1000.0, "sector": "Tech"},
                {"code": "NVDA", "date": "2026-12-01", "open": 157.04, "high": 159.98, "low": 155.57, "close": 156.67, "volume": 1200.0, "sector": "Tech"},
            ]
        )
        pq = tmp_path / "no_adj_col.parquet"
        no_adj.to_parquet(pq, index=False)

        panel, raw_adj, dirty = load_sp500_daily_panel(pq)
        # 普通报价仍可查看
        assert float(panel["close_raw"].loc[pd.Timestamp("2026-12-01"), "NVDA"]) == pytest.approx(156.67)
        assert panel["freshness"]["close_date_end"] == "2026-12-01"
        # 严禁把普通收盘价放进复权价面板
        assert panel["adj_close"].empty
        assert raw_adj.empty
        assert panel["freshness"]["adj_close_column_present"] is False
        assert panel["freshness"]["adj_close_available"] is False
        assert panel["freshness"]["adj_close_date_end"] is None
        assert "adj_close" in (panel["freshness"]["insufficient_adj_close_reason"] or "")
        assert dirty == []

        # 因子验证入口必须拒绝使用缺复权价的面板
        with pytest.raises(ValueError, match="adj_close"):
            run_full_factor_registration_and_ic(
                db_path=tmp_path / "q.db",
                sp500_parquet=pq,
                max_vibe_factors=1,
            )

    @pytest.mark.skipif(
        not DEFAULT_QUANT_DB_PATH.exists(),
        reason="尚未运行全量因子注册流水线生成 data/quant.db",
    )
    def test_quant_db_endpoints_and_445_registered_factors(self):
        app = FastAPI()
        app.include_router(quant_router, prefix="/api/v1/quant")
        client = TestClient(app)

        resp_sum = client.get("/api/v1/quant/registry/summary")
        assert resp_sum.status_code == 200
        summary = resp_sum.json()
        # 287 Vibe-Trading + 158 DSA Alpha158 = 445
        assert summary["total_factors"] == 445
        assert summary["profile_only_count"] == 158

        # 确认 Alpha158 中没有任何因子被允许进选股
        resp_a158 = client.get("/api/v1/quant/registry/factors", params={"source": "dsa_alpha158", "limit": 200})
        assert resp_a158.status_code == 200
        a158_data = resp_a158.json()
        assert a158_data["total"] == 158
        assert all(it["role"] == "profile_only" and it["screening_eligible"] is False for it in a158_data["items"])

        resp_man = client.get("/api/v1/quant/data/manifest")
        assert resp_man.status_code == 200
        man = resp_man.json()
        assert set(REQUIRED_TABLES).issubset(set(man["tables"]))
        dataset_ids = {d["dataset_id"] for d in man["datasets"]}
        assert "sp500_daily_3y" in dataset_ids
        assert "vibe_trading_alphas_us" in dataset_ids

        if DEFAULT_MINUTE_PARQUET_DIR.exists():
            resp_min = client.get(
                "/api/v1/quant/data/minute/AAPL",
                params={"start": "2026-03-02T14:30:00Z", "end": "2026-03-02T16:30:00Z", "resample": "5m"},
            )
            assert resp_min.status_code == 200
            min_data = resp_min.json()
            assert min_data["ticker"] == "AAPL"
            assert min_data["count"] > 10

        resp_daily = client.get("/api/v1/quant/data/daily/AAPL", params={"limit": 30})
        assert resp_daily.status_code == 200
        daily_data = resp_daily.json()
        assert daily_data["ticker"] == "AAPL"
        assert daily_data["count"] == 30
        assert daily_data["bars"][-1]["timestamp"] >= "2026-12-01"

        sp500_ds = next(d for d in man["datasets"] if d["dataset_id"] == "sp500_daily_3y")
        assert sp500_ds["date_end"] >= "2026-12-01"



@pytest.mark.parametrize("stored_symbol", ["BRK-B", "BRK.B"])
def test_daily_chart_accepts_us_share_class_alias(tmp_path, monkeypatch, stored_symbol):
    from api.app import create_app
    from api.v1.endpoints import quant
    from fastapi.testclient import TestClient

    dataset = tmp_path / "daily.parquet"
    pd.DataFrame(
        {"code": [stored_symbol], "date": ["2026-12-01"], "open": [10], "high": [11],
         "low": [9], "close": [10], "volume": [100]},
    ).to_parquet(dataset)
    monkeypatch.setattr(quant, "DEFAULT_SP500_PARQUET", dataset)
    client = TestClient(create_app())
    dot = client.get("/api/v1/quant/data/daily/BRK.B").json()
    hyphen = client.get("/api/v1/quant/data/daily/BRK-B").json()
    assert dot["count"] == hyphen["count"] == 1
    assert dot["ticker"] == "BRK.B"
    assert dot["bars"][0]["close"] == hyphen["bars"][0]["close"]
