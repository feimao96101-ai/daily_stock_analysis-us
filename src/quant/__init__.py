# -*- coding: utf-8 -*-
"""Quant factor & validation layer (Qlib Alpha158 + Phase 1 validation suite)."""

from src.quant.cross_check import (
    EventFill,
    get_nautilus_trader_version,
    is_nautilus_trader_installed,
    run_crosscheck_verification,
    run_nautilus_event_driven_verification,
    run_quantdinger_secondary_backtest,
)
from src.quant.pit import (
    MembershipInterval,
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

__all__ = [
    "EventFill",
    "MembershipInterval",
    "PointInTimePanelLoader",
    "PointInTimeUniverse",
    "VALIDATION_METHODOLOGY",
    "block_bootstrap_ci",
    "build_alphalens_tearsheet",
    "check_no_lookahead",
    "dsr",
    "evaluate_evidence_boundary",
    "evaluate_factor_alphalens",
    "evaluate_validation_gate",
    "expected_max_sharpe",
    "get_nautilus_trader_version",
    "is_nautilus_trader_installed",
    "min_track_record_length",
    "monte_carlo_test",
    "pbo",
    "psr",
    "run_crosscheck_verification",
    "run_nautilus_event_driven_verification",
    "run_quantdinger_secondary_backtest",
    "run_return_series_validation",
    "sharpe",
    "walk_forward_validate",
]
