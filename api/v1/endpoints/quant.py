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

from api.v1.schemas.quant import QuantModelResponse, QuantPanelResponse, QuantPanelItem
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
