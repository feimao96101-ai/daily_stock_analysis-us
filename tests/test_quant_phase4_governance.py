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

    def test_debate_snapshot_uses_latest_close_when_adj_close_is_nan(self, tmp_path):
        import numpy as np
        import pandas as pd
        import pytest
        from src.quant.multi_agent_debate import _load_ticker_market_snapshot

        dates = pd.bdate_range("2026-10-01", periods=30)
        rows = []
        for idx, d in enumerate(dates):
            px = 100.0 + idx
            # 最后两天模拟 Massive 增量行：close 有效、adj_close 为 NaN
            adj = np.nan if idx >= 28 else px
            rows.append(
                {
                    "code": "TEST",
                    "date": d,
                    "open": px - 0.5,
                    "high": px + 0.5,
                    "low": px - 1.0,
                    "close": px,
                    "adj_close": adj,
                    "volume": 1000000.0,
                    "sector": "Information Technology",
                }
            )
        # 追加一天双空脏日，验证仍被过滤
        rows.append(
            {
                "code": "TEST",
                "date": dates[-1] + pd.Timedelta(days=1),
                "open": np.nan,
                "high": np.nan,
                "low": np.nan,
                "close": np.nan,
                "adj_close": np.nan,
                "volume": np.nan,
                "sector": "Information Technology",
            }
        )
        pq = tmp_path / "debate_freshness.parquet"
        pd.DataFrame(rows).to_parquet(pq, index=False)

        snap = _load_ticker_market_snapshot("TEST", sp500_parquet=pq)
        assert snap["available"] is True
        assert snap["as_of"] == dates[-1].strftime("%Y-%m-%d")
        assert snap["last_close"] == pytest.approx(129.0)
        assert snap["price_source"] == "close_split_adjusted_fallback"
        assert snap["bars"] == 30
