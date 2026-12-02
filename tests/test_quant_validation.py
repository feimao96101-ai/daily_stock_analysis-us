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
from src.quant.cross_check import (
    run_crosscheck_verification,
    run_nautilus_event_driven_verification,
    run_quantdinger_secondary_backtest,
)
from src.quant.pit import (
    PointInTimePanelLoader,
    PointInTimeUniverse,
    check_no_lookahead,
)
from src.quant.validation import (
    VALIDATION_METHODOLOGY,
    block_bootstrap_ci,
    build_alphalens_tearsheet,
    dsr,
    evaluate_evidence_boundary,
    evaluate_factor_alphalens,
    evaluate_validation_gate,
    expected_max_sharpe,
    min_track_record_length,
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
        assert gate_good["stage"] == "factor_validated"
        assert gate_good["verdict"] == "factor_correlation_passed"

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
        assert res_good["gate"]["stage"] == "validated"
        assert res_good["gate"]["verdict"] == "strategy_passed"

        noise = _make_noise_returns(320, seed=6)
        res_bad = run_return_series_validation(
            noise, is_window=100, oos_window=40, embargo_days=2, mc_trials=200, bootstrap_n=300, seed=42
        )
        assert res_bad["gate"]["passed"] is False
        assert res_bad["gate"]["verdict"] == "failed"

    def test_walk_forward_overlapping_window_deduplicates_unique_days_no_double_counting(self):
        """对照实验：20 期每天固定 +1%，训练窗 5、验证窗 5、步长 1。
        实际仅 15 个唯一验证日，复利收益应为 1.01**15 - 1 ≈ 16.10%，绝不能重复累计成 55 期 / 72.85%。
        """
        returns = [0.01] * 20
        expected_15d = 1.01**15 - 1.0  # 0.160968955...

        wf_overlap = walk_forward_validate(returns, is_window=5, oos_window=5, step=1)
        assert wf_overlap["n_folds"] == 11
        assert wf_overlap["oos_windows_overlap"] is True
        assert wf_overlap["oos_stitch_policy"] == "deduplicated_unique_days"
        assert wf_overlap["oos_total_samples"] == 15
        assert wf_overlap["oos_unique_samples"] == 15
        assert wf_overlap["oos_raw_fold_samples"] == 55
        assert wf_overlap["oos_stitched_total_return"] == pytest.approx(expected_15d, rel=1e-6)
        # 每折自身独立统计仍保留 5 期
        assert all(f["oos_samples"] == 5 for f in wf_overlap["folds"])

        # 默认步长（step=None -> 5）不重叠，行为保持不变
        wf_default = walk_forward_validate(returns, is_window=5, oos_window=5)
        assert wf_default["n_folds"] == 3
        assert wf_default["oos_windows_overlap"] is False
        assert wf_default["oos_stitch_policy"] == "non_overlapping_stitched"
        assert wf_default["oos_total_samples"] == 15
        assert wf_default["oos_raw_fold_samples"] == 15
        assert wf_default["oos_stitched_total_return"] == pytest.approx(expected_15d, rel=1e-6)

    def test_validation_gate_rejects_single_metric_and_distinguishes_validation_scopes(self):
        """只传调整后夏普 0.99 必须返回“该项通过，策略证据不足”并列出缺项；
        因子/复核/策略三类验证结果互相区分，且策略级可强制校验项目 5 条纪律。
        """
        # 1. 只传一项 DSR=0.99 -> 单项通过但策略证据不足
        g_dsr_only = evaluate_validation_gate(dsr_value=0.99)
        assert g_dsr_only["passed"] is False
        assert g_dsr_only["stage"] == "incomplete"
        assert g_dsr_only["verdict"] == "insufficient_evidence"
        assert g_dsr_only["verdict_label"] == "该项通过，策略证据不足"
        assert g_dsr_only["missing_required_evidence"] == [
            "walk_forward",
            "monte_carlo",
            "block_bootstrap",
        ]
        assert g_dsr_only["checks"][0]["gate"] == "deflated_sharpe_ratio"
        assert g_dsr_only["checks"][0]["passed"] is True

        # 2. 局部校验各自独立结果，不冒充整套策略通过
        g_cc = evaluate_validation_gate(
            crosscheck_report={"passed": True, "verdict": "crosscheck_passed", "secondary_vs_nautilus": {"total_return_diff": 0.001}}
        )
        assert g_cc["passed"] is True
        assert g_cc["stage"] == "crosscheck_validated"
        assert g_cc["verdict"] == "engines_consistent"

        g_nl = evaluate_validation_gate(no_lookahead_report={"passed": True, "mismatched_cells": 0, "detail": "ok"})
        assert g_nl["passed"] is True
        assert g_nl["stage"] == "no_lookahead_validated"
        assert g_nl["verdict"] == "no_lookahead_passed"

        # 3. 策略级 + require_project_discipline=True：缺项目 5 条纪律时仍返回证据不足
        wf_ok = {"n_folds": 3, "oos_stitched_sharpe_ann": 1.2, "oos_positive_fold_ratio": 1.0}
        mc_ok = {"n_trials": 200, "p_value": 0.01}
        bb_ok = {"sharpe_ci_lower": 0.3}
        g_missing_disc = evaluate_validation_gate(
            walk_forward=wf_ok,
            monte_carlo=mc_ok,
            block_bootstrap=bb_ok,
            dsr_value=0.99,
            require_project_discipline=True,
        )
        assert g_missing_disc["passed"] is False
        assert g_missing_disc["verdict"] == "insufficient_evidence"
        assert len(g_missing_disc["missing_required_evidence"]) == 5

        g_full_disc = evaluate_validation_gate(
            walk_forward=wf_ok,
            monte_carlo=mc_ok,
            block_bootstrap=bb_ok,
            dsr_value=0.99,
            require_project_discipline=True,
            strategy_discipline={
                "preregistered": True,
                "two_period_t_ge_2": True,
                "beats_equal_weight_and_random": True,
                "style_adjusted": True,
                "net_positive_after_cost": True,
            },
        )
        assert g_full_disc["passed"] is True
        assert g_full_disc["verdict"] == "strategy_passed"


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

    def test_tearsheet_and_crosscheck_endpoints(self):
        client = self._client()
        rng = np.random.default_rng(88)
        dates = pd.bdate_range("2025-01-02", periods=35)
        tickers = [f"S{i:02d}" for i in range(14)]
        rets = rng.normal(0.0005, 0.012, size=(len(dates), len(tickers)))
        prices_arr = 100.0 * np.cumprod(1.0 + rets, axis=0)
        # 构造与次日收益正相关的因子（模拟有 alpha 信号）
        factor_arr = np.zeros_like(prices_arr)
        factor_arr[:-1] = rets[1:] * 50.0 + rng.normal(0.0, 0.3, size=(len(dates) - 1, len(tickers)))

        factor_values = {
            dt.strftime("%Y-%m-%d"): {t: float(v) for t, v in zip(tickers, row)}
            for dt, row in zip(dates, factor_arr)
        }
        prices_payload = {
            dt.strftime("%Y-%m-%d"): {t: float(v) for t, v in zip(tickers, row)}
            for dt, row in zip(dates, prices_arr)
        }
        resp_ts = client.post(
            "/api/v1/quant/validation/tearsheet",
            json={
                "factor_values": factor_values,
                "prices": prices_payload,
                "periods": [1, 5],
                "n_quantiles": 5,
                "min_cross_section": 10,
            },
        )
        assert resp_ts.status_code == 200
        ts = resp_ts.json()["tearsheet"]
        assert ts["periods_evaluated"] == [1, 5]
        assert len(ts["ic_decay"]) == 2
        assert len(ts["cumulative_quantile_curves"]["dates"]) >= 10

        # Crosscheck endpoint
        n_bars = 40
        bar_dates = pd.bdate_range("2025-03-03", periods=n_bars)
        close_seq = 100.0 * np.cumprod(1.0 + rng.normal(0.002, 0.01, size=n_bars))
        bars_payload = []
        for dt, c in zip(bar_dates, close_seq):
            bars_payload.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "open": float(c * 0.998),
                    "high": float(c * 1.01),
                    "low": float(c * 0.99),
                    "close": float(c),
                }
            )
        signals = [1 if i % 6 < 4 else 0 for i in range(n_bars)]

        resp_cc = client.post(
            "/api/v1/quant/validation/crosscheck",
            json={"bars": bars_payload, "signals": signals, "fee_bps": 10.0, "slippage_bps": 5.0},
        )
        assert resp_cc.status_code == 200
        cc_body = resp_cc.json()
        assert cc_body["crosscheck"]["passed"] is True
        assert cc_body["gate"]["passed"] is True


class TestQlibPITAndNoLookahead:
    def test_pit_universe_and_dirty_date_cleaning(self):
        # AAPL 全程在池；DELISTED 于 2025-01-10 退市；NEWCO 于 2025-01-15 入池
        membership = pd.DataFrame(
            [
                {"ticker": "AAPL", "start_date": "2024-01-01", "end_date": None},
                {"ticker": "DELISTED", "start_date": "2024-01-01", "end_date": "2025-01-10"},
                {"ticker": "NEWCO", "start_date": "2025-01-15", "end_date": None},
            ]
        )
        pit = PointInTimeUniverse.from_dataframe(membership)
        assert pit.members_as_of("2025-01-08") == {"AAPL", "DELISTED"}
        assert pit.members_as_of("2025-01-12") == {"AAPL"}
        assert pit.members_as_of("2025-01-20") == {"AAPL", "NEWCO"}

        # 快照模式等价构造
        pit_snap = PointInTimeUniverse.from_snapshot_dict(
            {
                "2025-01-01": ["AAPL", "DELISTED"],
                "2025-01-11": ["AAPL"],
                "2025-01-15": ["AAPL", "NEWCO"],
            }
        )
        assert pit_snap.members_as_of("2025-01-08") == {"AAPL", "DELISTED"}
        assert pit_snap.members_as_of("2025-01-12") == {"AAPL"}
        assert pit_snap.members_as_of("2025-01-20") == {"AAPL", "NEWCO"}

        # 构造含全 NaN 脏交易日（模拟 2026-11-30）的面板
        dates = pd.to_datetime(["2025-01-08", "2025-01-12", "2025-01-20", "2026-11-30"])
        panel = pd.DataFrame(
            {
                "AAPL": [100.0, 101.0, 102.0, np.nan],
                "DELISTED": [50.0, 49.0, 48.0, np.nan],
                "NEWCO": [20.0, 21.0, 22.0, np.nan],
            },
            index=dates,
        )
        loader = PointInTimePanelLoader(panel, universe=pit, drop_all_nan_dates=True)
        assert loader.dropped_dirty_dates == ["2026-11-30"]

        # 严格按 as_of_date=2025-01-12 加载：绝不包含 2025-01-20；NEWCO 必须为 NaN；2025-01-12 DELISTED 为 NaN
        sliced = loader.load_as_of("2025-01-12")
        assert list(sliced.index) == [pd.Timestamp("2025-01-08"), pd.Timestamp("2025-01-12")]
        assert pd.isna(sliced.loc["2025-01-08", "NEWCO"])
        assert pd.notna(sliced.loc["2025-01-08", "DELISTED"])
        assert pd.isna(sliced.loc["2025-01-12", "DELISTED"])

    def test_no_lookahead_perturbation_passes_causal_and_catches_leaky(self):
        rng = np.random.default_rng(33)
        dates = pd.bdate_range("2025-01-02", periods=40)
        prices = pd.DataFrame(
            100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, size=(40, 5)), axis=0),
            index=dates,
            columns=[f"A{i}" for i in range(5)],
        )

        # 严格因果：5 日历史动量 -> 通过
        causal_res = check_no_lookahead(lambda df: df.pct_change(5), prices, cutoff_index=25)
        assert causal_res["passed"] is True
        assert causal_res["mismatched_cells"] == 0

        # 未来函数：使用了 shift(-1) -> 必须被拦截
        leaky_res = check_no_lookahead(lambda df: df.shift(-1) / df - 1.0, prices, cutoff_index=25)
        assert leaky_res["passed"] is False
        assert leaky_res["mismatched_cells"] > 0

        gate_leaky = evaluate_validation_gate(no_lookahead_report=leaky_res)
        assert gate_leaky["passed"] is False
        empty_res = check_no_lookahead(lambda df: df * np.nan, prices, cutoff_index=25)
        assert empty_res["passed"] is False
        assert "证据不足" in empty_res["detail"]

        def with_leaky_labels(df):
            return pd.DataFrame(0, index=df.index, columns=[str(x) for x in df.iloc[-1]])

        mismatched_labels = check_no_lookahead(with_leaky_labels, prices, cutoff_index=25)
        assert mismatched_labels["passed"] is False

        integer_prices = prices.astype(int)
        assert check_no_lookahead(lambda df: df.pct_change(5), integer_prices, cutoff_index=25)["passed"]

        missing_future = prices.copy()
        missing_future.iloc[25:] = np.nan
        missing_future_res = check_no_lookahead(lambda df: df, missing_future, cutoff_index=25)
        assert missing_future_res["passed"] is False
        assert "没有可扰动" in missing_future_res["detail"]




class TestAlphalensTearsheetAndEvidenceBoundary:
    def test_evidence_boundary_mintrl(self):
        strong = _make_positive_alpha_returns(320, seed=5)
        noise = _make_noise_returns(320, seed=6)

        eb_good = evaluate_evidence_boundary(strong, min_effective_samples=30)
        assert eb_good["passed"] is True
        assert eb_good["mintrl_satisfied"] is True
        assert eb_good["min_trl_periods"] < 320

        eb_bad = evaluate_evidence_boundary(noise, min_effective_samples=30)
        assert eb_bad["mintrl_satisfied"] is False
        assert eb_bad["passed"] is False
        assert math.isinf(min_track_record_length(-np.abs(strong)))

    def test_alphalens_tearsheet_multi_period(self):
        rng = np.random.default_rng(44)
        dates = pd.bdate_range("2025-01-02", periods=60)
        tickers = [f"T{i:02d}" for i in range(20)]
        rets = rng.normal(0.0005, 0.012, size=(len(dates), len(tickers)))
        prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=tickers)
        factor = pd.DataFrame(
            np.vstack([rets[1:] * 40.0, np.zeros((1, len(tickers)))]) + rng.normal(0.0, 0.2, size=(len(dates), len(tickers))),
            index=dates,
            columns=tickers,
        )
        ts = build_alphalens_tearsheet(factor, prices, periods=(1, 5, 10), n_quantiles=5, min_cross_section=10)
        assert ts["periods_evaluated"] == [1, 5, 10]
        assert ts["best_period_label"] == "1D"
        assert ts["period_reports"]["1D"]["rank_ic_mean"] > 0.3
        assert len(ts["cumulative_quantile_curves"]["long_short"]) >= 40


class TestQuantDingerAndNautilusCrosscheck:
    def _sample_bars(self, n: int = 50, seed: int = 99) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2025-01-02", periods=n)
        closes = 100.0 * np.cumprod(1.0 + rng.normal(0.0015, 0.012, size=n))
        opens = closes * (1.0 + rng.normal(0.0, 0.002, size=n))
        highs = np.maximum(opens, closes) * 1.01
        lows = np.minimum(opens, closes) * 0.99
        return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=dates)

    def test_secondary_and_nautilus_alignment_and_screening_divergence(self):
        bars = self._sample_bars(60, seed=99)
        signals = [1 if (i % 10) < 6 else 0 for i in range(60)]

        cc_ok = run_crosscheck_verification(bars, signals, fee_bps=10.0, slippage_bps=5.0)
        assert cc_ok["passed"] is True
        assert cc_ok["nautilus_event_driven"]["nautilus_trader_installed"] is True
        assert cc_ok["nautilus_event_driven"]["runtime_backend"] == "nautilus_trader"
        assert cc_ok["nautilus_event_driven"]["engine"] == "nautilus_trader_backtest_engine"
        assert cc_ok["nautilus_event_driven"]["nautilus_trader_version"]
        assert cc_ok["secondary_vs_nautilus"]["total_return_diff"] < 0.02

        # 若 VectorBT 初筛报了严重虚高的收益（例如存在前视导致 +40% 偏差），必须被复核拦截
        cc_div = run_crosscheck_verification(
            bars,
            signals,
            screening_metrics={"total_return": cc_ok["nautilus_event_driven"]["metrics"]["total_return"] + 0.40},
        )
        assert cc_div["passed"] is False
        assert cc_div["verdict"] == "crosscheck_diverged"

    def test_nautilus_real_engine_t_plus_1_open_stop_loss_and_take_profit(self):
        dates = pd.bdate_range("2025-01-02", periods=6)
        # 场景 A：Day 0 收盘买入信号 -> Day 1 开盘真实 MARKET 成交；Day 2 盘中跌破 -5% 止损 -> 真实 STOP_MARKET 触发
        bars_sl = pd.DataFrame(
            {
                "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                "high": [101.0, 101.0, 102.0, 101.0, 101.0, 101.0],
                "low": [99.0, 99.0, 88.0, 99.0, 99.0, 99.0],
                "close": [100.0, 100.0, 92.0, 100.0, 100.0, 100.0],
            },
            index=dates,
        )
        signals = [1, 1, 1, 0, 0, 0]
        res_sl = run_nautilus_event_driven_verification(
            bars_sl,
            signals,
            fee_bps=0.0,
            slippage_bps=0.0,
            stop_loss_pct=0.05,
            take_profit_pct=0.10,
        )
        assert res_sl["runtime_backend"] == "nautilus_trader"
        assert res_sl["fills"][0]["bar_index"] == 1
        assert res_sl["fills"][0]["side"] == "BUY"
        assert res_sl["fills"][0]["order_type"] == "MARKET"
        assert res_sl["fills"][1]["bar_index"] == 2
        assert res_sl["fills"][1]["order_type"] == "STOP_MARKET"
        assert res_sl["fills"][1]["reason"] == "stop_loss"
        assert math.isclose(res_sl["fills"][1]["fill_price"], 95.0, rel_tol=1e-4)

        # 场景 B：Day 2 盘中涨破 +10% 止盈 -> 真实 LIMIT 触发
        bars_tp = pd.DataFrame(
            {
                "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                "high": [101.0, 101.0, 115.0, 101.0, 101.0, 101.0],
                "low": [99.0, 99.0, 98.0, 99.0, 99.0, 99.0],
                "close": [100.0, 100.0, 112.0, 100.0, 100.0, 100.0],
            },
            index=dates,
        )
        res_tp = run_nautilus_event_driven_verification(
            bars_tp,
            signals,
            fee_bps=0.0,
            slippage_bps=0.0,
            stop_loss_pct=0.05,
            take_profit_pct=0.10,
        )
        assert res_tp["runtime_backend"] == "nautilus_trader"
        assert res_tp["fills"][1]["bar_index"] == 2
        assert res_tp["fills"][1]["order_type"] == "LIMIT"
        assert res_tp["fills"][1]["reason"] == "take_profit"
        assert math.isclose(res_tp["fills"][1]["fill_price"], 110.0, rel_tol=1e-4)

