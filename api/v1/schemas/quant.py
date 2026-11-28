# -*- coding: utf-8 -*-
"""Quant factor (Alpha158) API schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QuantPanelItem(BaseModel):
    code: str
    available: bool = Field(True, description="该股票是否有足够历史数据")
    reason: Optional[str] = Field(None, description="不可用原因")
    hint: Optional[str] = Field(None, description="不可用时的提示文案")
    hint: Optional[str] = Field(None, description="不可用时的提示文案")
    bars: int = Field(0, description="用于计算因子的交易日数")
    as_of: Optional[str] = Field(None, description="因子计算截止日期")
    data_source: Optional[str] = Field(None, description="数据来源")
    model_score_pct: Optional[float] = Field(None, description="模型预测的 2 日收益（%）")
    model_percentile: Optional[float] = Field(None, description="模型分在 universe 快照中的百分位")
    composite_z: Optional[float] = Field(None, description="158 个因子 z-score 均值（透明合成分）")
    universe_percentile: Optional[float] = Field(None, description="合成因子分在 universe 中的百分位")
    signal: Optional[str] = Field(None, description="profile_high / profile_mid / profile_low（描述性画像分位，不代表方向）")
    category_scores: Dict[str, Any] = Field(default_factory=dict, description="按因子类别的 0-100 分数")
    display_features: List[Dict[str, Any]] = Field(default_factory=list, description="可解释的关键因子原始值")
    top_features: List[Dict[str, Any]] = Field(default_factory=list, description="贡献最大的因子（按 |z|）")


class QuantPanelResponse(BaseModel):
    available: bool = Field(..., description="模型是否可用（未训练时为 false）")
    reason: Optional[str] = Field(None, description="不可用原因")
    hint: Optional[str] = Field(None, description="不可用时的提示")
    model: Optional[str] = Field(None, description="模型名称")
    model_trained_at: Optional[str] = Field(None, description="模型训练时间")
    label_convention: Optional[str] = Field(None, description="标签口径")
    walk_forward: List[Dict[str, Any]] = Field(default_factory=list, description="walk-forward 验证结果")
    avg_pearson_ic: Optional[float] = Field(None, description="OOS 平均 Pearson IC")
    avg_spearman_ic: Optional[float] = Field(None, description="OOS 平均 Spearman IC")
    avg_long_net_pct_per_day: Optional[float] = Field(None, description="做多 top  quintile 的日均净收益（%）")
    alpha_verdict: Optional[Dict[str, Any]] = Field(None, description="OOS 验证结论：usable / weak / no_alpha")
    composite_ic_by_year: List[Dict[str, Any]] = Field(default_factory=list, description="透明合成因子分的逐年截面 IC")
    composite_note: Optional[str] = Field(None, description="headline 因子分的口径说明")
    universe_size: Optional[int] = Field(None, description="截面快照的 universe 大小")
    snapshot_as_of: Optional[str] = Field(None, description="截面快照日期")
    caveats: List[str] = Field(default_factory=list, description="口径与限制说明")
    items: List[QuantPanelItem] = Field(default_factory=list)


class QuantModelResponse(BaseModel):
    available: bool
    model: Optional[str] = None
    trained_at: Optional[str] = None
    universe_size: Optional[int] = None
    rows: Optional[int] = None
    date_range: List[str] = Field(default_factory=list)
    label: Optional[str] = None
    cost_model: Optional[Dict[str, Any]] = None
    walk_forward: List[Dict[str, Any]] = Field(default_factory=list)
    avg_pearson_ic: Optional[float] = None
    avg_spearman_ic: Optional[float] = None
    avg_long_net_pct_per_day: Optional[float] = None
    avg_long_short_net_pct_per_day: Optional[float] = None
    alpha_verdict: Optional[Dict[str, Any]] = None
    top_features: List[Dict[str, Any]] = Field(default_factory=list)
    caveats: List[str] = Field(default_factory=list)
