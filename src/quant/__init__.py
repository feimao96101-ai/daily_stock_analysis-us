# -*- coding: utf-8 -*-
"""Quant factor & validation layer (Qlib Alpha158 + Phase 1 validation suite)."""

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

__all__ = [
    "VALIDATION_METHODOLOGY",
    "block_bootstrap_ci",
    "dsr",
    "evaluate_factor_alphalens",
    "evaluate_validation_gate",
    "expected_max_sharpe",
    "monte_carlo_test",
    "pbo",
    "psr",
    "run_return_series_validation",
    "sharpe",
    "walk_forward_validate",
]
