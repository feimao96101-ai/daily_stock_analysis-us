# -*- coding: utf-8 -*-
"""Quant factor (Alpha158) endpoints.

GET /api/v1/quant/factors?code=AAPL
GET /api/v1/quant/factors?codes=AAPL,MSFT,NVDA
GET /api/v1/quant/model   -> 模型元信息 + walk-forward 验证结果
"""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
import pandas as pd

from api.v1.schemas.quant import (
    QuantCrosscheckRequest,
    QuantCrosscheckResponse,
    QuantFactorValidationRequest,
    QuantFactorValidationResponse,
    QuantModelResponse,
    QuantPanelItem,
    QuantPanelResponse,
    QuantReturnValidationRequest,
    QuantReturnValidationResponse,
    QuantTearsheetRequest,
    QuantTearsheetResponse,
    QuantValidationMethodologyResponse,
)
from src.quant.cross_check import run_crosscheck_verification
from src.quant.validation import (
    VALIDATION_METHODOLOGY,
    build_alphalens_tearsheet,
    evaluate_factor_alphalens,
    evaluate_validation_gate,
    run_return_series_validation,
)
from src.services.quant_factor_service import get_quant_service

logger = logging.getLogger(__name__)

router = APIRouter()


def _parse_codes(code: Optional[str], codes: Optional[str]) -> List[str]:
    raw: List[str] = []
    if codes:
        raw.extend(c.strip().upper() for c in codes.split(",") if c.strip())
    if code:
        raw.append(code.strip().upper())
    seen: List[str] = []
    for item in raw:
        if item and item not in seen:
            seen.append(item)
    return seen[:50]


@router.get(
    "/factors",
    response_model=QuantPanelResponse,
    summary="Alpha158 量化因子面板",
    description="计算指定股票的 Alpha158 因子、模型分与截面百分位（与 LLM 报告并排展示）",
)
def get_factors(
    code: Optional[str] = Query(None, description="股票代码，如 AAPL"),
    codes: Optional[str] = Query(None, description="逗号分隔的多个股票代码"),
    days: int = Query(140, ge=61, le=500, description="取多少个交易日计算因子"),
) -> QuantPanelResponse:
    targets = _parse_codes(code, codes)
    if not targets:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_params", "message": "code or codes is required"},
        )
    try:
        panel = get_quant_service().get_panel(targets, days=days)
    except Exception as exc:  # 量化面板失败不应影响主报告
        logger.error("Alpha158 因子计算失败: %s", exc, exc_info=True)
        return QuantPanelResponse(
            available=False,
            reason="internal_error",
            hint=f"量化因子计算失败：{exc}",
            items=[],
        )

    items = [QuantPanelItem(**{k: v for k, v in item.items() if k != "_ts"}) for item in panel.get("items", [])]
    return QuantPanelResponse(
        available=bool(panel.get("available")),
        reason=panel.get("reason"),
        hint=panel.get("hint"),
        model=panel.get("model"),
        model_trained_at=panel.get("model_trained_at"),
        label_convention=panel.get("label_convention"),
        walk_forward=panel.get("walk_forward", []),
        avg_pearson_ic=panel.get("avg_pearson_ic"),
        avg_spearman_ic=panel.get("avg_spearman_ic"),
        avg_long_net_pct_per_day=panel.get("avg_long_net_pct_per_day"),
        alpha_verdict=panel.get("alpha_verdict"),
        composite_ic_by_year=panel.get("composite_ic_by_year", []),
        composite_note=panel.get("composite_note"),
        universe_size=panel.get("universe_size"),
        snapshot_as_of=panel.get("snapshot_as_of"),
        caveats=panel.get("caveats", []),
        items=items,
    )


@router.get(
    "/model",
    response_model=QuantModelResponse,
    summary="Alpha158 模型元信息",
    description="返回模型训练时间、walk-forward 验证结果与注意事项",
)
def get_model_info() -> QuantModelResponse:
    service = get_quant_service()
    loaded = service._load_model()
    meta = service._meta or {}
    return QuantModelResponse(
        available=loaded,
        model=meta.get("model"),
        trained_at=meta.get("trained_at"),
        universe_size=meta.get("universe_size"),
        rows=meta.get("rows"),
        date_range=meta.get("date_range", []),
        label=meta.get("label"),
        cost_model=meta.get("cost_model"),
        walk_forward=meta.get("walk_forward", []),
        avg_pearson_ic=meta.get("avg_pearson_ic"),
        avg_spearman_ic=meta.get("avg_spearman_ic"),
        avg_long_net_pct_per_day=meta.get("avg_long_net_pct_per_day"),
        avg_long_short_net_pct_per_day=meta.get("avg_long_short_net_pct_per_day"),
        alpha_verdict=meta.get("alpha_verdict"),
        top_features=meta.get("top_features", []),
        caveats=meta.get("caveats", []),
    )


@router.get(
    "/validation/methodology",
    response_model=QuantValidationMethodologyResponse,
    summary="量化验证方法论与门禁规范",
    description="返回第 1 期验证方法规范（Walk-Forward / Monte Carlo / Block Bootstrap / Alphalens / PSR-DSR-PBO）、VectorBT 初筛降级策略与 1 日验证仅持仓口径声明",
)
def get_validation_methodology() -> QuantValidationMethodologyResponse:
    return QuantValidationMethodologyResponse(**VALIDATION_METHODOLOGY)


@router.post(
    "/validation/run",
    response_model=QuantReturnValidationResponse,
    summary="运行收益序列统计验证套件",
    description="对收益序列执行 Walk-Forward + Monte Carlo + Block Bootstrap + PSR/DSR（可选 PBO）检验，并返回统一门禁结论；若 engine=vectorbt 则强制标记为 screening_only。",
)
def run_validation_suite(req: QuantReturnValidationRequest) -> QuantReturnValidationResponse:
    if req.engine.strip().lower() == "vectorbt":
        gate = evaluate_validation_gate(engine="vectorbt")
        return QuantReturnValidationResponse(
            samples=len(req.returns),
            n_trials=req.n_trials,
            gate=gate,
        )
    try:
        result = run_return_series_validation(
            req.returns,
            is_window=req.is_window,
            oos_window=req.oos_window,
            embargo_days=req.embargo_days,
            wf_mode=req.wf_mode,  # type: ignore[arg-type]
            mc_trials=req.mc_trials,
            mc_method=req.mc_method,  # type: ignore[arg-type]
            bootstrap_n=req.bootstrap_n,
            bootstrap_block_size=req.bootstrap_block_size,
            n_trials=req.n_trials,
            var_sr=req.var_sr,
            candidate_returns_matrix=req.candidate_returns_matrix,
            seed=req.seed,
            periods_per_year=req.periods_per_year,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_validation_input", "message": str(exc)},
        ) from exc
    return QuantReturnValidationResponse(**result)


@router.post(
    "/validation/factor",
    response_model=QuantFactorValidationResponse,
    summary="运行 Alphalens 风格截面因子验证",
    description="计算截面 Pearson IC / Spearman RankIC / ICIR / Newey-West t / 分层收益 / 单调性 / Top 分位换手率并返回门禁结论",
)
def run_factor_validation(req: QuantFactorValidationRequest) -> QuantFactorValidationResponse:
    try:
        factor_df = pd.DataFrame.from_dict(req.factor_values, orient="index")
        fwd_df = pd.DataFrame.from_dict(req.forward_returns, orient="index")
        report = evaluate_factor_alphalens(
            factor_df,
            fwd_df,
            n_quantiles=req.n_quantiles,
            min_cross_section=req.min_cross_section,
        )
        gate = evaluate_validation_gate(
            engine="alphalens_validation_v1",
            factor_report=report,
            min_abs_rank_ic=req.min_abs_rank_ic,
            min_abs_ic_tstat=req.min_abs_ic_tstat,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_factor_validation_input", "message": str(exc)},
        ) from exc
    return QuantFactorValidationResponse(factor_report=report, gate=gate)


@router.post(
    "/validation/tearsheet",
    response_model=QuantTearsheetResponse,
    summary="生成 Alphalens 多持有期因子 Tearsheet",
    description="按多个持有期（默认 1/5/10/20 日）自动计算严格滞后远期收益、IC 衰减表与分层累计净值曲线",
)
def run_factor_tearsheet(req: QuantTearsheetRequest) -> QuantTearsheetResponse:
    try:
        factor_df = pd.DataFrame.from_dict(req.factor_values, orient="index")
        prices_df = pd.DataFrame.from_dict(req.prices, orient="index")
        tearsheet = build_alphalens_tearsheet(
            factor_df,
            prices_df,
            periods=req.periods,
            n_quantiles=req.n_quantiles,
            min_cross_section=req.min_cross_section,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_tearsheet_input", "message": str(exc)},
        ) from exc
    return QuantTearsheetResponse(tearsheet=tearsheet)


@router.post(
    "/validation/crosscheck",
    response_model=QuantCrosscheckResponse,
    summary="QuantDinger 二道关 + Nautilus 事件驱动复核",
    description="对同一组 OHLC 与收盘信号并行运行独立资金池二道关与事件驱动逐 Bar 复核（t 收盘信号 -> t+1 开盘撮合），并可选与 VectorBT 初筛指标做偏差校验",
)
def run_crosscheck(req: QuantCrosscheckRequest) -> QuantCrosscheckResponse:
    try:
        bars_df = pd.DataFrame(
            [
                {"open": b.open, "high": b.high, "low": b.low, "close": b.close}
                for b in req.bars
            ],
            index=[b.date for b in req.bars],
        )
        cc = run_crosscheck_verification(
            bars_df,
            req.signals,
            screening_metrics=req.screening_metrics,
            initial_cash=req.initial_cash,
            position_weight=req.position_weight,
            fee_bps=req.fee_bps,
            slippage_bps=req.slippage_bps,
            stop_loss_pct=req.stop_loss_pct,
            take_profit_pct=req.take_profit_pct,
            max_total_return_diff=req.max_total_return_diff,
            max_sharpe_diff=req.max_sharpe_diff,
            periods_per_year=req.periods_per_year,
        )
        gate = evaluate_validation_gate(
            engine="crosscheck_v1",
            crosscheck_report=cc,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_crosscheck_input", "message": str(exc)},
        ) from exc
    return QuantCrosscheckResponse(crosscheck=cc, gate=gate)
