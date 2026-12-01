# -*- coding: utf-8 -*-
"""Unit tests for BacktestEngine.compute_summary()."""

import unittest
from dataclasses import dataclass

from src.core.backtest_engine import BacktestEngine


@dataclass
class FakeRow:
    eval_status: str = "completed"
    position_recommendation: str = "long"
    outcome: str = "win"
    direction_correct: bool | None = True
    stock_return_pct: float | None = 1.0
    simulated_return_pct: float | None = 1.0
    hit_stop_loss: bool | None = False
    hit_take_profit: bool | None = False
    first_hit: str | None = "neither"
    first_hit_trading_days: int | None = None
    operation_advice: str | None = "买入"


class BacktestSummaryTestCase(unittest.TestCase):
    def test_trigger_rates_use_applicable_denominators(self) -> None:
        # One row has stop-loss configured, one row doesn't.
        rows = [
            FakeRow(hit_stop_loss=True, hit_take_profit=None, first_hit="stop_loss"),
            FakeRow(hit_stop_loss=None, hit_take_profit=True, first_hit="take_profit"),
        ]

        summary = BacktestEngine.compute_summary(
            results=rows,
            scope="stock",
            code="600519",
            eval_window_days=3,
            engine_version="v1",
        )

        # stop_loss_trigger_rate denominator should be 1 (only applicable row)
        self.assertEqual(summary["stop_loss_trigger_rate"], 100.0)

        # take_profit_trigger_rate denominator should be 1 (only applicable row)
        self.assertEqual(summary["take_profit_trigger_rate"], 100.0)

        # ambiguous_rate denominator should be 2 (any target applicable)
        self.assertEqual(summary["ambiguous_rate"], 0.0)

    def test_position_only_view_and_direction_breakdown(self) -> None:
        def wait(correct: bool, ret: float) -> SplitRow:
            return SplitRow(position_recommendation="cash", direction_expected="flat",
                            outcome="win" if correct else "loss", direction_correct=correct,
                            stock_return_pct=ret, simulated_return_pct=0.0, operation_advice="观望")

        rows = [
            wait(True, 0.5), wait(True, -1.0), wait(True, 1.2), wait(False, 3.1),
            # three long rows, two of them repeated analyses of the same price path
            SplitRow(code="AAPL", start_price=100.0, end_close=98.7, stock_return_pct=-1.3,
                     simulated_return_pct=-1.3, outcome="neutral", direction_correct=None),
            SplitRow(code="AAPL", start_price=100.0, end_close=98.7, stock_return_pct=-1.3,
                     simulated_return_pct=-1.3, outcome="neutral", direction_correct=None),
            SplitRow(code="NVDA", start_price=50.0, end_close=51.5, stock_return_pct=3.0,
                     simulated_return_pct=3.0, outcome="win", direction_correct=True),
            # a bearish call that went the wrong way but stayed inside the band
            SplitRow(position_recommendation="cash", direction_expected="down", outcome="neutral",
                     direction_correct=None, stock_return_pct=0.6, simulated_return_pct=0.0,
                     operation_advice="减仓"),
        ]
        summary = BacktestEngine.compute_summary(
            results=rows, scope="overall", code=None, eval_window_days=1, engine_version="v1.1",
            neutral_band_pct=2.0,
        )

        # The headline accuracy keeps its original definition: 4 hits / 5 evaluated.
        self.assertEqual(summary["direction_accuracy_pct"], 80.0)

        po = summary["position_only"]
        self.assertEqual(po["sample_count"], 3)
        self.assertEqual(po["independent_sample_count"], 2)
        self.assertFalse(po["statistically_meaningful"])
        self.assertEqual((po["win_count"], po["loss_count"]), (1, 2))
        self.assertEqual(po["win_rate_pct"], 33.33)
        self.assertEqual(po["avg_return_pct"], 0.13)
        self.assertEqual(po["profit_factor"], 1.15)

        db = summary["direction_breakdown"]
        self.assertEqual(db["neutral_band_pct"], 2.0)
        self.assertEqual((db["wait_count"], db["wait_hit_count"], db["wait_miss_count"]), (4, 3, 1))
        self.assertEqual(db["wait_share_of_hits_pct"], 75.0)
        self.assertEqual(db["directional_count"], 4)
        self.assertEqual(db["directional_evaluated_count"], 1)
        self.assertEqual(db["directional_neutral_count"], 3)
        self.assertEqual(db["accuracy_ex_wait_pct"], 100.0)

        # Persisted summaries only keep diagnostics_json: both views must live there too.
        self.assertEqual(summary["diagnostics"]["position_only"], po)
        self.assertEqual(summary["diagnostics"]["direction_breakdown"], db)

        # Expectancy / Sharpe no longer count the wait rows' zero returns.
        qm = summary["quant_metrics"]
        self.assertEqual(qm["sample_count"], 3)
        self.assertEqual(qm["expectancy_pct"], 0.13)


@dataclass
class SplitRow:
    eval_status: str = "completed"
    position_recommendation: str = "long"
    direction_expected: str = "not_down"
    outcome: str = "win"
    direction_correct: bool | None = True
    stock_return_pct: float | None = 1.0
    simulated_return_pct: float | None = 1.0
    hit_stop_loss: bool | None = None
    hit_take_profit: bool | None = None
    first_hit: str | None = "neither"
    first_hit_trading_days: int | None = None
    operation_advice: str | None = "持有"
    code: str = "MSFT"
    eval_window_days: int = 1
    start_price: float | None = 10.0
    end_close: float | None = 10.1


if __name__ == "__main__":
    unittest.main()

