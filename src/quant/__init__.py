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
from src.quant.factor_registry_pipeline import (
    discover_vibe_trading_factors,
    load_sp500_daily_panel,
    run_full_factor_registration_and_ic,
)
from src.quant.governance import (
    DEFAULT_KILL_SWITCH_PATH,
    GENESIS_HASH,
    HashChainLedger,
    QuantKillSwitch,
    compute_entry_hash,
)
from src.quant.minute_adapter import MinuteParquetAdapter
from src.quant.multi_agent_debate import run_multi_agent_debate
from src.quant.pit import (
    MembershipInterval,
    PointInTimePanelLoader,
    PointInTimeUniverse,
    check_no_lookahead,
)
from src.quant.quant_db import DEFAULT_QUANT_DB_PATH, REQUIRED_TABLES, QuantDatabase
from src.quant.rl_engine import (
    PreTradeRiskConfig,
    USPortfolioRLEnv,
    get_rl_runtime_info,
    run_alpaca_paper_dry_run,
    run_finrl_tutorial_pipeline,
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
