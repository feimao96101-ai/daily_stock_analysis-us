# -*- coding: utf-8 -*-
"""第 1 期量化验证方法核心库与 /api/v1/quant/validation/* 接口单元测试。"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.v1.endpoints.quant import router as quant_router
from src.quant.validation import (
    VALIDATION_METHODOLOGY,
    block_bootstrap_ci,
    dsr,
    evaluate_factor_alphalens,
    evaluate_validation_gate,
    expected_max_sharpe,
    monte_carlo_test,
    pbo,
    psr,
    run_return_series_validation,
    sharpe,
    walk_forward_validate,
)


def _make_positive_alpha_returns(n: int = 320, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0022, scale=0.009, size=n)


def _make_noise_returns(n: int = 320, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=0.01, size=n)


class TestStatisticalOverfittingGuards:
    def test_sharpe_psr_and_dsr_monotonicity(self):
        strong = _make_positive_alpha_returns(300, seed=1)
        noise = _make_noise_returns(300, seed=2)

        assert sharpe(strong) > 0.15
        assert psr(strong) > 0.95
        assert psr(noise) < 0.95

        # n_trials=1 时 DSR 严格等于 PSR(0)
        assert math.isclose(dsr(strong, n_trials=1), psr(strong, benchmark_sr=0.0), rel_tol=1e-9)

        # 增加试错次数 n_trials 应使期望最大夏普上升、DSR 下降
        e10 = expected_max_sharpe(10, var_sr=0.02)
        e100 = expected_max_sharpe(100, var_sr=0.02)
        assert e100 > e10 > 0.0
        assert dsr(strong, n_trials=100, var_sr=0.02) < dsr(strong, n_trials=10, var_sr=0.02)

        with pytest.raises(ValueError):
            dsr(strong, n_trials=5, var_sr=None)

    def test_pbo_distinguishes_true_edge_from_pure_noise(self):
        rng = np.random.default_rng(123)
        t = 240
        # 1 个真有效策略 + 7 个纯噪声候选 -> PBO 应远低于 0.5
        edge_matrix = rng.normal(0.0, 0.01, size=(t, 8))
        edge_matrix[:, 0] = rng.normal(0.003, 0.008, size=t)
        pbo_edge, combos_edge = pbo(edge_matrix, n_splits=8)
        assert combos_edge == 70
        assert pbo_edge < 0.25

        # 去均值纯过拟合矩阵（各候选全样本均值严格为 0，IS 挑最高者 OOS 必然偏负）-> PBO > 0.85
        raw_noise = rng.normal(0.0, 0.01, size=(t, 8))
        zero_mean_noise = raw_noise - raw_noise.mean(axis=0, keepdims=True)
        pbo_overfit, combos_noise = pbo(zero_mean_noise, n_splits=8)
        assert combos_noise == 70
        assert pbo_overfit > 0.85
        assert pbo_overfit > pbo_edge + 0.5


class TestWalkForwardMonteCarloBootstrap:
    def test_walk_forward_rolling_and_expanding_with_embargo(self):
        rets = _make_positive_alpha_returns(300, seed=3)

        wf_roll = walk_forward_validate(
            rets, is_window=100, oos_window=40, embargo_days=5, mode="rolling"
        )
        assert wf_roll["n_folds"] >= 4
        assert wf_roll["embargo_days"] == 5
        for f in wf_roll["folds"]:
            # 严格无泄露：OOS 起点 = IS 终点 + embargo_days
            assert f["oos_start"] == f["is_end"] + 5
            assert f["is_samples"] == 100
            assert f["oos_samples"] == 40
        assert wf_roll["oos_stitched_sharpe_ann"] > 1.0

        wf_exp = walk_forward_validate(
            rets, is_window=100, oos_window=40, embargo_days=5, mode="expanding"
        )
        assert wf_exp["folds"][0]["is_start"] == 0
        assert wf_exp["folds"][-1]["is_start"] == 0
        assert wf_exp["folds"][-1]["is_samples"] > wf_exp["folds"][0]["is_samples"]

    def test_monte_carlo_and_block_bootstrap(self):
        strong = _make_positive_alpha_returns(300, seed=9)
        noise = _make_noise_returns(300, seed=10)

        mc_strong = monte_carlo_test(strong, n_trials=250, method="sign_flip", seed=42)
        mc_strong_blk = monte_carlo_test(strong, n_trials=250, method="block_permute", block_size=5, seed=42)
        mc_noise = monte_carlo_test(noise, n_trials=250, method="sign_flip", seed=42)

        assert mc_strong["p_value"] < 0.05
        assert mc_strong["percentile_rank"] >= 95.0
        assert mc_strong_blk["p_value"] < 0.05
        assert mc_noise["p_value"] > 0.05

        bb_strong = block_bootstrap_ci(strong, n_boot=400, block_size=10, ci=0.95, seed=42)
        bb_noise = block_bootstrap_ci(noise, n_boot=400, block_size=10, ci=0.95, seed=42)

        assert bb_strong["sharpe_ci_strictly_positive"] is True
        assert bb_strong["sharpe_ci_lower"] > 0.0
        assert bb_noise["sharpe_ci_strictly_positive"] is False


class TestAlphalensFactorValidation:
    def _build_synthetic_panel(self, signal_strength: float, seed: int = 21):
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2025-01-02", periods=60)
        tickers = [f"STK{i:02d}" for i in range(30)]
        # 生成带轻微时间自相关的因子，以便检验换手率合理（< 1.0）
        raw = rng.normal(0.0, 1.0, size=(len(dates), len(tickers)))
        for t in range(1, len(dates)):
            raw[t] = 0.7 * raw[t - 1] + 0.3 * raw[t]
        noise = rng.normal(0.0, 0.015, size=(len(dates), len(tickers)))
        fwd = signal_strength * raw + noise
        return (
            pd.DataFrame(raw, index=dates, columns=tickers),
            pd.DataFrame(fwd, index=dates, columns=tickers),
        )

    def test_positive_factor_passes_and_noise_factor_fails(self):
        f_good, r_good = self._build_synthetic_panel(signal_strength=0.004, seed=21)
        rep_good = evaluate_factor_alphalens(f_good, r_good, n_quantiles=5, min_cross_section=10)
        assert rep_good["rank_ic_mean"] > 0.10
        assert rep_good["rank_ic_nw_tstat"] > 3.0
        assert rep_good["top_minus_bottom_mean"] > 0.0
        assert rep_good["quantile_monotonicity"] >= 0.8
        assert 0.0 < rep_good["top_quantile_turnover_mean"] < 0.9

        gate_good = evaluate_validation_gate(factor_report=rep_good)
        assert gate_good["passed"] is True
        assert gate_good["verdict"] == "passed"

        f_bad, r_bad = self._build_synthetic_panel(signal_strength=0.0, seed=22)
        rep_bad = evaluate_factor_alphalens(f_bad, r_bad, n_quantiles=5, min_cross_section=10)
        gate_bad = evaluate_validation_gate(factor_report=rep_bad)
        assert gate_bad["passed"] is False
        assert gate_bad["verdict"] == "failed"


class TestValidationGateAndVectorBTDowngrade:
    def test_vectorbt_cannot_pass_validation_gate_alone(self):
        gate = evaluate_validation_gate(engine="vectorbt")
        assert gate["stage"] == "screening_only"
        assert gate["verdict"] == "screening_only_not_validated"
        assert gate["passed"] is False
        assert VALIDATION_METHODOLOGY["vectorbt_policy"]["role"] == "screening_only"
        assert VALIDATION_METHODOLOGY["one_day_validation_default_view"] == "position_only"

    def test_full_return_suite_pass_and_fail(self):
        strong = _make_positive_alpha_returns(320, seed=5)
        res_good = run_return_series_validation(
            strong, is_window=100, oos_window=40, embargo_days=2, mc_trials=200, bootstrap_n=300, seed=42
        )
        assert res_good["gate"]["passed"] is True
        assert res_good["gate"]["verdict"] == "passed"

        noise = _make_noise_returns(320, seed=6)
        res_bad = run_return_series_validation(
            noise, is_window=100, oos_window=40, embargo_days=2, mc_trials=200, bootstrap_n=300, seed=42
        )
        assert res_bad["gate"]["passed"] is False
        assert res_bad["gate"]["verdict"] == "failed"


class TestQuantValidationEndpoints:
    def _client(self) -> TestClient:
        app = FastAPI()
        app.include_router(quant_router, prefix="/api/v1/quant")
        return TestClient(app)

    def test_methodology_and_vectorbt_screening_only_endpoint(self):
        client = self._client()

        resp_meta = client.get("/api/v1/quant/validation/methodology")
        assert resp_meta.status_code == 200
        meta = resp_meta.json()
        assert meta["one_day_validation_default_view"] == "position_only"
        assert meta["vectorbt_policy"]["role"] == "screening_only"
        assert meta["vectorbt_policy"]["can_pass_validation_gate_alone"] is False

        # 提交 engine=vectorbt -> 强制返回 screening_only 且 passed=False
        resp_vbt = client.post(
            "/api/v1/quant/validation/run",
            json={"returns": [0.002] * 60, "engine": "vectorbt"},
        )
        assert resp_vbt.status_code == 200
        body_vbt = resp_vbt.json()
        assert body_vbt["gate"]["passed"] is False
        assert body_vbt["gate"]["stage"] == "screening_only"

    def test_return_and_factor_validation_endpoints(self):
        client = self._client()
        strong = _make_positive_alpha_returns(260, seed=15).tolist()

        resp_run = client.post(
            "/api/v1/quant/validation/run",
            json={
                "returns": strong,
                "is_window": 90,
                "oos_window": 35,
                "embargo_days": 2,
                "mc_trials": 200,
                "bootstrap_n": 200,
                "seed": 42,
            },
        )
        assert resp_run.status_code == 200
        data = resp_run.json()
        assert data["gate"]["passed"] is True
        assert data["walk_forward"]["n_folds"] >= 3
        assert data["monte_carlo"]["p_value"] < 0.05
        assert data["block_bootstrap"]["sharpe_ci_strictly_positive"] is True

        # Factor validation endpoint
        rng = np.random.default_rng(77)
        dates = [f"2025-02-{d:02d}" for d in range(1, 21)]
        tickers = [f"T{i:02d}" for i in range(15)]
        factor_values = {}
        forward_returns = {}
        for dt in dates:
            fv = rng.normal(0.0, 1.0, size=len(tickers))
            rv = 0.005 * fv + rng.normal(0.0, 0.01, size=len(tickers))
            factor_values[dt] = {t: float(v) for t, v in zip(tickers, fv)}
            forward_returns[dt] = {t: float(v) for t, v in zip(tickers, rv)}

        resp_fac = client.post(
            "/api/v1/quant/validation/factor",
            json={
                "factor_values": factor_values,
                "forward_returns": forward_returns,
                "n_quantiles": 5,
                "min_cross_section": 10,
            },
        )
        assert resp_fac.status_code == 200
        fac_data = resp_fac.json()
        assert fac_data["gate"]["passed"] is True
        assert fac_data["factor_report"]["rank_ic_mean"] > 0.1
