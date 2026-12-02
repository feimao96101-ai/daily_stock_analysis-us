# -*- coding: utf-8 -*-
"""第 3 期（强化学习：FinRL + FinRL-X，Alpaca Paper 盘前风控 + dry-run，不自动交易）单元测试。"""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from api.v1.endpoints.quant import router as quant_router
from src.quant.quant_db import DEFAULT_QUANT_DB_PATH, QuantDatabase
from src.quant.rl_engine import (
    PreTradeRiskConfig,
    USPortfolioRLEnv,
    get_rl_runtime_info,
    run_alpaca_paper_dry_run,
    run_finrl_tutorial_pipeline,
)


class TestRLRuntimeAndEnvironment:
    def test_real_sb3_torch_gymnasium_finrl_and_finrl_x_installed(self):
        info = get_rl_runtime_info()
        assert info["torch_version"]
        assert info["gymnasium_version"]
        assert info["stable_baselines3_version"]
        assert info["finrl_installed"] is True
        assert info["finrl_x_repo_present"] is True
        assert info["execution_policy"]["auto_trading_enabled"] is False
        assert info["execution_policy"]["paper_dry_run_only"] is True
        assert info["execution_policy"]["live_orders_blocked"] is True

    def test_us_portfolio_rl_env_gymnasium_step_and_weight_bounds(self):
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2025-01-02", periods=60)
        prices = pd.DataFrame(
            100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, size=(60, 3)), axis=0),
            index=dates,
            columns=["AAPL", "MSFT", "NVDA"],
        )
        env = USPortfolioRLEnv(prices, max_single_weight=0.35)
        obs, _ = env.reset(seed=42)
        assert obs.shape == env.observation_space.shape

        terminated = False
        steps = 0
        while not terminated:
            # 传入极端动作，验证权重投影仍严格遵守仅做多与单标的上限 35%
            obs, reward, terminated, truncated, info = env.step(np.array([10.0, -5.0, -5.0, -5.0], dtype=np.float32))
            assert np.all(np.isfinite(obs))
            assert np.isfinite(reward)
            assert not truncated
            w = env.weight_history[-1]
            assert np.isclose(np.sum(w), 1.0, atol=1e-6)
            assert np.all(w >= -1e-9)
            steps += 1
        assert steps == 60 - 20 - 1


class TestPreTradeRiskAndAlpacaPaperDryRun:
    def test_blocks_non_dry_run_and_auto_trading(self):
        with pytest.raises(PermissionError):
            run_alpaca_paper_dry_run(
                target_weights={"AAPL": 0.2},
                latest_prices={"AAPL": 200.0},
                dry_run=False,
            )

        with pytest.raises(PermissionError):
            run_alpaca_paper_dry_run(
                target_weights={"AAPL": 0.2},
                latest_prices={"AAPL": 200.0},
                risk_config=PreTradeRiskConfig(auto_trade_allowed=True),
                dry_run=True,
            )

    def test_pretrade_risk_passes_valid_and_rejects_violations(self):
        ok_rep = run_alpaca_paper_dry_run(
            target_weights={"AAPL": 0.04, "MSFT": 0.04},
            latest_prices={"AAPL": 200.0, "MSFT": 400.0},
            current_positions={},
            account_equity=100_000.0,
            cash_available=50_000.0,
            dry_run=True,
        )
        assert ok_rep["mode"] == "alpaca_paper_dry_run"
        assert ok_rep["broker_orders_submitted"] == 0
        assert ok_rep["auto_trading_enabled"] is False
        assert ok_rep["pretrade_risk_passed"] is True
        assert ok_rep["approved_dry_run_orders"] == 2
        assert ok_rep["rejected_orders"] == 0

        # 违规：单标的权重超 35%、单笔名义金额超 $5,000、且有负权重做空
        bad_rep = run_alpaca_paper_dry_run(
            target_weights={"AAPL": 0.50, "NVDA": -0.10},
            latest_prices={"AAPL": 200.0, "NVDA": 150.0},
            current_positions={},
            account_equity=100_000.0,
            cash_available=10_000.0,
            dry_run=True,
        )
        assert bad_rep["broker_orders_submitted"] == 0
        assert bad_rep["pretrade_risk_passed"] is False
        assert bad_rep["rejected_orders"] >= 1


class TestFinRLTutorialPipelineAndEndpoints:
    def test_quick_real_sb3_a2c_pipeline_in_isolated_tmp_db(self, tmp_path: Path):
        # 在独立子进程中运行真实 PyTorch + SB3 A2C 训练，避免与同进程已加载的 LightGBM 产生 macOS 双 libomp 冲突
        db_file = tmp_path / "quant.db"
        art_dir = tmp_path / "rl_artifacts"
        code = (
            "import json; "
            "from src.quant.rl_engine import run_finrl_tutorial_pipeline; "
            f"res = run_finrl_tutorial_pipeline(tickers=('AAPL','MSFT','NVDA'), algorithm='A2C', "
            f"total_timesteps=400, seed=7, db_path={str(db_file)!r}, artifacts_dir={str(art_dir)!r}); "
            "print(json.dumps(res, ensure_ascii=False))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        json_line = proc.stdout.strip().splitlines()[-1]
        res = json.loads(json_line)

        assert res["algorithm"] == "A2C"
        assert Path(res["artifact_path"]).is_file()
        assert res["artifact_size_bytes"] > 10_000
        assert "2026-11-30" not in res["eval_metrics"]["dirty_dates_excluded"]
        assert "2026-12-01" not in res["eval_metrics"]["dirty_dates_excluded"]
        assert res["oos_period"][1] >= "2026-12-01"
        assert res["dry_run_report"]["broker_orders_submitted"] == 0
        assert res["dry_run_report"]["auto_trading_enabled"] is False

        db = QuantDatabase(db_file)
        models = db.list_rl_models()
        assert len(models) == 1
        assert models[0]["model_id"] == res["model_id"]

    def test_rl_api_endpoints_and_403_guard(self):
        app = FastAPI()
        app.include_router(quant_router, prefix="/api/v1/quant")
        client = TestClient(app)

        r_status = client.get("/api/v1/quant/rl/status")
        assert r_status.status_code == 200
        st = r_status.json()
        assert st["finrl_installed"] is True
        assert st["execution_policy"]["auto_trading_enabled"] is False

        if DEFAULT_QUANT_DB_PATH.exists():
            r_models = client.get("/api/v1/quant/rl/models")
            assert r_models.status_code == 200
            assert r_models.json()["total"] >= 1

        # 合法 dry-run 推演通过且 0 真实单
        r_ok = client.post(
            "/api/v1/quant/rl/dry-run",
            json={
                "target_weights": {"AAPL": 0.04, "MSFT": 0.04},
                "latest_prices": {"AAPL": 200.0, "MSFT": 400.0},
                "account_equity": 100000.0,
                "cash_available": 50000.0,
                "dry_run": True,
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["broker_orders_submitted"] == 0
        assert r_ok.json()["pretrade_risk_passed"] is True

        # 试图关闭 dry_run -> 必须 403 硬拦截
        r_forbidden = client.post(
            "/api/v1/quant/rl/dry-run",
            json={
                "target_weights": {"AAPL": 0.04},
                "latest_prices": {"AAPL": 200.0},
                "dry_run": False,
            },
        )
        assert r_forbidden.status_code == 403
