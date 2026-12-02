# -*- coding: utf-8 -*-
"""第 4 期（TradingAgents 多智能体辩论 + SHA-256 哈希链账本 + Kill Switch）单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.v1.endpoints.quant import router as quant_router
from src.quant.governance import GENESIS_HASH, HashChainLedger, QuantKillSwitch
from src.quant.multi_agent_debate import FORBIDDEN_PERSONA_NAMES, run_multi_agent_debate
from src.quant.rl_engine import run_alpaca_paper_dry_run


class TestHashChainLedgerAndKillSwitch:
    def test_hash_chain_links_entries_and_detects_tampering(self, tmp_path: Path):
        db_path = tmp_path / "quant.db"
        ledger = HashChainLedger(db_path=db_path)

        e1 = ledger.append(event_type="debate", ticker="AAPL", action="BUY_CANDIDATE", payload={"score": 1})
        e2 = ledger.append(event_type="risk_check", ticker="AAPL", action="APPROVE", payload={"max_pos": 0.12})
        e3 = ledger.append(event_type="kill_switch", ticker=None, action="ENGAGE", payload={"reason": "test"})

        assert e1["prev_hash"] == GENESIS_HASH
        assert e2["prev_hash"] == e1["entry_hash"]
        assert e3["prev_hash"] == e2["entry_hash"]

        ver_ok = ledger.verify_chain()
        assert ver_ok["valid"] is True
        assert ver_ok["checked_count"] == 3
        assert ver_ok["head_hash"] == e3["entry_hash"]

        # 模拟恶意篡改第 2 条记录内容，验证全链校验精确抓出 broken_seq_id=2
        conn = sqlite3.connect(str(db_path))
        conn.execute("UPDATE decision_ledger SET payload_json = '{\"max_pos\":0.99}' WHERE seq_id = ?", (e2["seq_id"],))
        conn.commit()
        conn.close()

        ver_bad = ledger.verify_chain()
        assert ver_bad["valid"] is False
        assert ver_bad["broken_seq_id"] == e2["seq_id"]

    def test_kill_switch_persistence_fail_closed_and_rl_integration(self, tmp_path: Path):
        ks_file = tmp_path / "QUANT_KILL_SWITCH.json"
        db_file = tmp_path / "quant.db"
        ks = QuantKillSwitch(state_path=ks_file, db_path=db_file)

        assert ks.get_status()["engaged"] is False

        # 开启总开关 -> 持久化 + 写入哈希链账本 + 拦截 RL dry-run
        engaged = ks.set_state(engaged=True, reason="盘中波动异常测试熔断", actor="nx_test")
        assert engaged["engaged"] is True
        assert engaged["ledger_seq_id"] == 1
        assert ks.get_status()["engaged"] is True

        dry_blocked = run_alpaca_paper_dry_run(
            target_weights={"AAPL": 0.04},
            latest_prices={"AAPL": 200.0},
            account_equity=100_000.0,
            cash_available=50_000.0,
            dry_run=True,
            kill_switch_path=ks_file,
        )
        assert dry_blocked["pretrade_risk_passed"] is False
        assert any(c["check"] == "global_kill_switch" and c["passed"] is False for c in dry_blocked["portfolio_checks"])

        # 解除总开关 -> 恢复正常并再写一条哈希链记录
        released = ks.set_state(engaged=False, reason="复核完成解除", actor="nx_test")
        assert released["engaged"] is False
        assert released["ledger_seq_id"] == 2
        assert HashChainLedger(db_file).verify_chain()["valid"] is True

        # 哨兵文件损坏 -> fail-closed 视为熔断开启
        ks_file.write_text("{corrupted json", encoding="utf-8")
        assert ks.get_status()["engaged"] is True


class TestTradingAgentsMultiAgentDebate:
    def test_four_analysts_bull_bear_risk_pm_without_persona_packaging(self, tmp_path: Path):
        db_file = tmp_path / "quant.db"
        ks_file = tmp_path / "QUANT_KILL_SWITCH.json"

        res = run_multi_agent_debate(
            "AAPL",
            quick_report_context={
                "sentiment_score": 76,
                "action_label": "偏多观察",
                "news_summary": "季度营收超预期，服务业务维持高毛利。",
            },
            fundamental_context={"pe_ratio": 24.0, "revenue_growth_yoy": 0.12, "roe": 0.35},
            db_path=db_file,
            kill_switch_path=ks_file,
        )

        assert res["ticker"] == "AAPL"
        assert res["persona_packaging_used"] is False
        assert len(res["analysts"]) == 4
        assert {a["agent_id"] for a in res["analysts"]} == {
            "technical_analyst",
            "fundamental_analyst",
            "sentiment_news_analyst",
            "quant_profile_analyst",
        }
        assert res["debate"]["bull"]["agent_id"] == "bull_researcher"
        assert res["debate"]["bear"]["agent_id"] == "bear_researcher"
        assert res["risk_manager"]["agent_id"] == "risk_manager"
        assert res["portfolio_manager"]["agent_id"] == "portfolio_manager"
        assert res["portfolio_manager"]["auto_trade_executed"] is False
        assert res["ledger"]["seq_id"] == 1

        # 硬断言：绝不借人物包装
        serialized = json.dumps(res, ensure_ascii=False).lower()
        for forbidden in FORBIDDEN_PERSONA_NAMES:
            assert forbidden.lower() not in serialized

        # 开启 Kill Switch 后再次辩论：风控官必须 VETO、组合经理必须 HOLD_WATCH 且建议仓位 0%
        QuantKillSwitch(state_path=ks_file, db_path=db_file).set_state(engaged=True, reason="全局风控暂停")
        res_veto = run_multi_agent_debate(
            "AAPL",
            quick_report_context={"sentiment_score": 85},
            fundamental_context={"pe_ratio": 20.0, "revenue_growth_yoy": 0.20, "roe": 0.30},
            db_path=db_file,
            kill_switch_path=ks_file,
        )
        assert res_veto["risk_manager"]["verdict"] == "VETO"
        assert res_veto["risk_manager"]["kill_switch_engaged"] is True
        assert res_veto["portfolio_manager"]["final_action"] == "HOLD_WATCH"
        assert res_veto["portfolio_manager"]["max_suggested_position_pct"] == 0.0
        assert HashChainLedger(db_file).verify_chain()["valid"] is True


class TestPhase4GovernanceEndpoints:
    def test_debate_ledger_and_kill_switch_endpoints(self, tmp_path: Path, monkeypatch):
        # 隔离测试专用的 quant.db 与 kill switch 文件，避免污染本地生产状态
        import api.v1.endpoints.quant as q_ep

        tmp_db = tmp_path / "quant_ep.db"
        tmp_ks = tmp_path / "KS.json"
        monkeypatch.setattr(q_ep, "HashChainLedger", lambda: HashChainLedger(db_path=tmp_db))
        monkeypatch.setattr(q_ep, "QuantKillSwitch", lambda: QuantKillSwitch(state_path=tmp_ks, db_path=tmp_db))
        orig_debate = q_ep.run_multi_agent_debate
        monkeypatch.setattr(
            q_ep,
            "run_multi_agent_debate",
            lambda ticker, **kw: orig_debate(ticker, db_path=tmp_db, kill_switch_path=tmp_ks, **kw),
        )

        app = FastAPI()
        app.include_router(quant_router, prefix="/api/v1/quant")
        client = TestClient(app)

        r_debate = client.post(
            "/api/v1/quant/debate/run",
            json={"ticker": "MSFT", "sentiment_score": 72, "action_label": "关注"},
        )
        assert r_debate.status_code == 200
        d_body = r_debate.json()
        assert d_body["ticker"] == "MSFT"
        assert d_body["persona_packaging_used"] is False
        assert len(d_body["analysts"]) == 4

        r_ks_on = client.post(
            "/api/v1/quant/governance/kill-switch",
            json={"engaged": True, "reason": "API 测试熔断", "actor": "test"},
        )
        assert r_ks_on.status_code == 200
        assert r_ks_on.json()["engaged"] is True

        r_ks_get = client.get("/api/v1/quant/governance/kill-switch")
        assert r_ks_get.status_code == 200
        assert r_ks_get.json()["engaged"] is True

        r_ledger = client.get("/api/v1/quant/ledger")
        assert r_ledger.status_code == 200
        l_body = r_ledger.json()
        assert l_body["total"] == 2
        assert l_body["chain_verification"]["valid"] is True

        r_ver = client.get("/api/v1/quant/ledger/verify")
        assert r_ver.status_code == 200
        assert r_ver.json()["valid"] is True
        assert r_ver.json()["checked_count"] == 2

    def test_nvda_case_price_separation_backfill_and_historical_as_of_cutoff(self, tmp_path):
        """固定英伟达验收用例：
        1) 11-27(150.49, 含复权)、11-30(152.55, 缺复权)、12-01(156.67, 缺复权)：
           打开 12-02 报告必须展示 156.67(12-01 普通收盘价)，同时复权指标标明截至 11-27；
        2) 幂等回补 adj_close 后（重复运行第 2 次更新 0 条），复权指标推进至 12-01；
        3) 打开 11-27 历史报告严禁读到 11-30/12-01 行情；显式选择按最新行情重跑才读到 12-01。
        """
        import numpy as np
        import pandas as pd
        import pytest
        from scripts.update_us_daily import backfill_adj_close, summarize_price_freshness
        from src.quant.multi_agent_debate import _load_ticker_market_snapshot, run_multi_agent_debate

        # 构造 28 个历史交易日 + 固定 2026-11-27 / 2026-11-30 / 2026-12-01 三日英伟达数据
        pre_dates = pd.bdate_range("2026-10-19", periods=28)
        rows = []
        for idx, d in enumerate(pre_dates):
            px = 135.0 + idx * 0.5
            rows.append(
                {
                    "code": "NVDA",
                    "date": d,
                    "open": px - 0.5,
                    "high": px + 0.5,
                    "low": px - 1.0,
                    "close": px,
                    "adj_close": px,
                    "volume": 200_000_000.0,
                    "sector": "Information Technology",
                }
            )
        rows.extend(
            [
                {
                    "code": "NVDA",
                    "date": pd.Timestamp("2026-11-27"),
                    "open": 151.90,
                    "high": 151.98,
                    "low": 145.39,
                    "close": 150.49,
                    "adj_close": 150.49,
                    "volume": 185_759_600.0,
                    "sector": "Information Technology",
                },
                {
                    "code": "NVDA",
                    "date": pd.Timestamp("2026-11-30"),
                    "open": 147.32,
                    "high": 153.47,
                    "low": 146.88,
                    "close": 152.55,
                    "adj_close": np.nan,
                    "volume": 282_858_200.0,
                    "sector": "Information Technology",
                },
                {
                    "code": "NVDA",
                    "date": pd.Timestamp("2026-12-01"),
                    "open": 157.04,
                    "high": 159.98,
                    "low": 155.57,
                    "close": 156.67,
                    "adj_close": np.nan,
                    "volume": 233_019_800.0,
                    "sector": "Information Technology",
                },
            ]
        )
        df_base = pd.DataFrame(rows)
        pq = tmp_path / "nvda_case.parquet"
        df_base.to_parquet(pq, index=False)

        # 检查更新器双日期统计
        fr = summarize_price_freshness(df_base)
        assert fr["close_date_end"] == "2026-12-01"
        assert fr["adj_close_date_end"] == "2026-11-27"
        assert fr["pending_adj_close_dates"] == ["2026-11-30", "2026-12-01"]
        assert fr["pending_backfill_fields"] == ["adj_close"]

        # 验收 1：12-02 盘前报告 -> 普通收盘价 156.67(12-01)，复权指标截至 11-27，不混用口径
        db_file = tmp_path / "quant.db"
        ks_file = tmp_path / "ks.json"
        res_dec02 = run_multi_agent_debate(
            "NVDA",
            as_of_date="2026-12-02T09:00:00-05:00",
            sp500_parquet=pq,
            db_path=db_file,
            kill_switch_path=ks_file,
        )
        snap02 = res_dec02["market_snapshot"]
        assert snap02["available"] is True
        assert snap02["close_as_of"] == "2026-12-01"
        assert snap02["last_close"] == pytest.approx(156.67)
        assert snap02["adj_close_as_of"] == "2026-11-27"
        assert snap02["last_adj_close"] == pytest.approx(150.49)
        assert snap02["adj_close_lagging"] is True
        assert snap02["pending_adj_close_dates"] == ["2026-11-30", "2026-12-01"]
        tech_summary = res_dec02["analysts"][0]["summary"]
        assert "156.67" in tech_summary and "2026-12-01" in tech_summary and "2026-11-27" in tech_summary

        # 验收 2：历史报告（2026-11-27）严禁读到 11-30 / 12-01 行情
        snap_hist = _load_ticker_market_snapshot("NVDA", sp500_parquet=pq, as_of_date="2026-11-27")
        assert snap_hist["close_as_of"] == "2026-11-27"
        assert snap_hist["last_close"] == pytest.approx(150.49)
        assert snap_hist["adj_close_as_of"] == "2026-11-27"
        assert snap_hist["adj_close_lagging"] is False

        # 验收 3：历史报告显式选择“按最新行情重新分析” -> 作为新分析读到 12-01
        res_re = run_multi_agent_debate(
            "NVDA",
            as_of_date="2026-11-27",
            use_latest_market_data=True,
            sp500_parquet=pq,
            db_path=db_file,
            kill_switch_path=ks_file,
        )
        assert res_re["market_snapshot"]["analysis_mode"] == "latest_reanalysis"
        assert res_re["market_snapshot"]["close_as_of"] == "2026-12-01"
        assert res_re["market_snapshot"]["last_close"] == pytest.approx(156.67)

        # 验收 4：幂等回补 adj_close（同一股票同一日期只更新一条，重复运行第 2 次 updated_rows==0）
        updates = pd.DataFrame(
            [
                {"code": "NVDA", "date": "2026-11-30", "adj_close": 152.55},
                {"code": "NVDA", "date": "2026-12-01", "adj_close": 156.67},
                # 故意重复一条验证去重幂等
                {"code": "NVDA", "date": "2026-12-01", "adj_close": 156.67},
            ]
        )
        filled_1, st_1 = backfill_adj_close(df_base, updates)
        assert len(filled_1) == len(df_base)
        assert st_1["updated_rows"] == 2
        assert st_1["freshness"]["adj_close_date_end"] == "2026-12-01"
        assert st_1["freshness"]["pending_adj_close_dates"] == []

        filled_2, st_2 = backfill_adj_close(filled_1, updates)
        assert len(filled_2) == len(df_base)
        assert st_2["updated_rows"] == 0

        # 回补写入后，复权指标推进到 12-01
        pq_filled = tmp_path / "nvda_filled.parquet"
        filled_2.to_parquet(pq_filled, index=False)
        snap_after = _load_ticker_market_snapshot("NVDA", sp500_parquet=pq_filled, as_of_date="2026-12-02T09:00:00-05:00")
        assert snap_after["close_as_of"] == "2026-12-01"
        assert snap_after["adj_close_as_of"] == "2026-12-01"
        assert snap_after["adj_close_lagging"] is False
        assert snap_after["last_adj_close"] == pytest.approx(156.67)

    def test_early_close_day_uses_calendar_actual_close_time(self, tmp_path):
        """验证提前收盘日（2026-11-27 美东 13:00 收盘）按交易日历实际收盘时间截断：
        - 11-27 12:30 ET（提前收盘前）-> 11-25 (149.30)
        - 11-27 14:00 ET（提前收盘后）-> 11-27 (150.49)
        - 12-01 15:30 ET（正常收盘前）-> 11-30 (152.55)
        - 12-01 16:30 ET（正常收盘后）-> 12-01 (156.67)
        """
        import pandas as pd
        import pytest
        from src.quant.multi_agent_debate import _load_ticker_market_snapshot

        pre_dates = pd.bdate_range("2026-10-16", periods=28)
        rows = [
            {
                "code": "NVDA",
                "date": d,
                "open": 140.0 + i * 0.2,
                "high": 141.0 + i * 0.2,
                "low": 139.0 + i * 0.2,
                "close": 140.0 + i * 0.2,
                "adj_close": 140.0 + i * 0.2,
                "volume": 200_000_000.0,
                "sector": "Information Technology",
            }
            for i, d in enumerate(pre_dates)
        ]
        rows.extend(
            [
                {"code": "NVDA", "date": pd.Timestamp("2026-11-25"), "open": 144.06, "high": 150.37, "low": 141.17, "close": 149.30, "adj_close": 149.30, "volume": 366_571_900.0, "sector": "Information Technology"},
                {"code": "NVDA", "date": pd.Timestamp("2026-11-27"), "open": 151.90, "high": 151.98, "low": 145.39, "close": 150.49, "adj_close": 150.49, "volume": 185_759_600.0, "sector": "Information Technology"},
                {"code": "NVDA", "date": pd.Timestamp("2026-11-30"), "open": 147.32, "high": 153.47, "low": 146.88, "close": 152.55, "adj_close": 152.55, "volume": 282_858_200.0, "sector": "Information Technology"},
                {"code": "NVDA", "date": pd.Timestamp("2026-12-01"), "open": 157.04, "high": 159.98, "low": 155.57, "close": 156.67, "adj_close": 156.67, "volume": 233_019_800.0, "sector": "Information Technology"},
            ]
        )
        pq = tmp_path / "nvda_early_close.parquet"
        pd.DataFrame(rows).to_parquet(pq, index=False)

        before_early = _load_ticker_market_snapshot("NVDA", sp500_parquet=pq, as_of_date="2026-11-27T12:30:00-05:00")
        assert before_early["close_as_of"] == "2026-11-25"
        assert before_early["last_close"] == pytest.approx(149.30)

        after_early = _load_ticker_market_snapshot("NVDA", sp500_parquet=pq, as_of_date="2026-11-27T14:00:00-05:00")
        assert after_early["close_as_of"] == "2026-11-27"
        assert after_early["last_close"] == pytest.approx(150.49)

        before_regular = _load_ticker_market_snapshot("NVDA", sp500_parquet=pq, as_of_date="2026-12-01T15:30:00-05:00")
        assert before_regular["close_as_of"] == "2026-11-30"
        assert before_regular["last_close"] == pytest.approx(152.55)

        after_regular = _load_ticker_market_snapshot("NVDA", sp500_parquet=pq, as_of_date="2026-12-01T16:30:00-05:00")
        assert after_regular["close_as_of"] == "2026-12-01"
        assert after_regular["last_close"] == pytest.approx(156.67)

    def test_daily_updater_run_backfills_adj_close_idempotently_and_keeps_pending_when_upstream_empty(self, tmp_path, monkeypatch):
        """验证从日常更新入口 scripts/update_us_daily.py::run() 运行：
        1) 上游暂无复权数据时保留待补状态；
        2) 上游提供数据后自动补入缺口；
        3) 再次运行不增加重复行、保持幂等。
        """
        import json
        from datetime import datetime
        from zoneinfo import ZoneInfo
        import numpy as np
        import pandas as pd
        import pytest
        import scripts.update_us_daily as updater

        # 固定今日美东为 2026-12-02，确保不触发 Massive 网络请求，仅走日常入口待补逻辑
        class _FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 12, 2, 6, 0, tzinfo=tz or ZoneInfo("America/New_York"))

        monkeypatch.setattr(updater, "datetime", _FixedDateTime)
        monkeypatch.setattr(updater, "LOG", tmp_path / "update.log")

        pq = tmp_path / "sp500_daily_3y.parquet"
        df_init = pd.DataFrame(
            [
                {"code": "NVDA", "date": pd.Timestamp("2026-11-27"), "open": 151.90, "high": 151.98, "low": 145.39, "close": 150.49, "adj_close": 150.49, "volume": 185_759_600.0, "sector": "Tech"},
                {"code": "NVDA", "date": pd.Timestamp("2026-11-30"), "open": 147.32, "high": 153.47, "low": 146.88, "close": 152.55, "adj_close": np.nan, "volume": 282_858_200.0, "sector": "Tech"},
                {"code": "NVDA", "date": pd.Timestamp("2026-12-01"), "open": 157.04, "high": 159.98, "low": 155.57, "close": 156.67, "adj_close": np.nan, "volume": 233_019_800.0, "sector": "Tech"},
            ]
        )
        df_init.to_parquet(pq, index=False)

        # 1. 上游暂无数据时：返回 0，保留待补状态
        rc1 = updater.run(pq, dry_run=False, adj_fetcher=lambda tickers, s, e: pd.DataFrame(columns=["code", "date", "adj_close"]))
        assert rc1 == 0
        fr1 = json.loads((tmp_path / "freshness.json").read_text(encoding="utf-8"))
        assert fr1["close_date_end"] == "2026-12-01"
        assert fr1["adj_close_date_end"] == "2026-11-27"
        assert fr1["pending_adj_close_dates"] == ["2026-11-30", "2026-12-01"]

        # 2. 上游有数据时：从日常入口运行，自动补入缺口
        def _mock_fetcher(tickers, start_d, end_d):
            assert "NVDA" in tickers
            return pd.DataFrame(
                [
                    {"code": "NVDA", "date": pd.Timestamp("2026-11-30"), "adj_close": 152.55},
                    {"code": "NVDA", "date": pd.Timestamp("2026-12-01"), "adj_close": 156.67},
                ]
            )

        rc2 = updater.run(pq, dry_run=False, adj_fetcher=_mock_fetcher)
        assert rc2 == 0
        df_after = pd.read_parquet(pq)
        assert len(df_after) == 3
        assert df_after.loc[df_after["date"] == pd.Timestamp("2026-12-01"), "adj_close"].iloc[0] == pytest.approx(156.67)
        fr2 = json.loads((tmp_path / "freshness.json").read_text(encoding="utf-8"))
        assert fr2["adj_close_date_end"] == "2026-12-01"
        assert fr2["pending_adj_close_dates"] == []

        # 3. 再次运行日常入口：不再触发拉取、不增加重复行
        called = {"n": 0}

        def _should_not_be_called(*args, **kwargs):
            called["n"] += 1
            return pd.DataFrame(columns=["code", "date", "adj_close"])

        rc3 = updater.run(pq, dry_run=False, adj_fetcher=_should_not_be_called)
        assert rc3 == 0
        assert called["n"] == 0
        assert len(pd.read_parquet(pq)) == 3
