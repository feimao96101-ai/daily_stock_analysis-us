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


class QuantValidationMethodologyResponse(BaseModel):
    version: str
    phase: str
    aligned_with: Optional[str] = None
    one_day_validation_default_view: str
    one_day_validation_note: str
    vectorbt_policy: Dict[str, Any]
    required_gates: List[Dict[str, Any]]


class QuantReturnValidationRequest(BaseModel):
    returns: List[float] = Field(..., min_length=10, description="按时间排序的每期收益率序列（小数形式，如 0.01 表示 +1%）")
    engine: str = Field("quant_validation_v1", description="验证来源引擎；若为 vectorbt 将被强制判定为仅初筛")
    is_window: int = Field(126, ge=5, description="Walk-Forward 样本内窗口长度")
    oos_window: int = Field(42, ge=3, description="Walk-Forward 样本外窗口长度")
    embargo_days: int = Field(0, ge=0, description="IS 与 OOS 之间的隔离期天数")
    wf_mode: str = Field("rolling", description="rolling 或 expanding")
    mc_trials: int = Field(200, ge=20, le=5000, description="Monte Carlo 随机对照试验次数")
    mc_method: str = Field("sign_flip", description="sign_flip 或 block_permute")
    bootstrap_n: int = Field(500, ge=50, le=5000, description="Block Bootstrap 重采样次数")
    bootstrap_block_size: int = Field(10, ge=1, description="Block Bootstrap 块大小")
    n_trials: int = Field(1, ge=1, description="独立试错/假设次数（用于 DSR 缩水）")
    var_sr: Optional[float] = Field(None, ge=0.0, description="各次试验夏普比方差（n_trials > 1 时必填）")
    candidate_returns_matrix: Optional[List[List[float]]] = Field(
        None,
        description="可选：T×N 候选策略收益矩阵，用于计算 CSCV 回测过拟合概率 PBO",
    )
    seed: int = Field(42, description="固定随机种子，确保结果可复现")
    periods_per_year: int = Field(252, ge=1, description="年化周期数（日频为 252）")


class QuantReturnValidationResponse(BaseModel):
    samples: int
    sharpe_period: Optional[float] = None
    sharpe_annualized: Optional[float] = None
    psr: Optional[float] = None
    dsr: Optional[float] = None
    n_trials: int
    pbo: Optional[Dict[str, Any]] = None
    evidence_boundary: Optional[Dict[str, Any]] = None
    walk_forward: Optional[Dict[str, Any]] = None
    monte_carlo: Optional[Dict[str, Any]] = None
    block_bootstrap: Optional[Dict[str, Any]] = None
    gate: Dict[str, Any]


class QuantFactorValidationRequest(BaseModel):
    factor_values: Dict[str, Dict[str, Optional[float]]] = Field(
        ...,
        description="日期 -> {股票代码: 因子值} 映射（t 日可得值）",
    )
    forward_returns: Dict[str, Dict[str, Optional[float]]] = Field(
        ...,
        description="日期 -> {股票代码: 远期收益} 映射（严格对应 t 之后收益）",
    )
    n_quantiles: int = Field(5, ge=2, le=10, description="分层组数，默认 5 组")
    min_cross_section: int = Field(10, ge=3, description="每日最少有效截面标的数")
    min_abs_rank_ic: float = Field(0.02, ge=0.0, description="通过门槛：最小 |RankIC|")
    min_abs_ic_tstat: float = Field(2.0, ge=0.0, description="通过门槛：最小 |Newey-West t|")


class QuantFactorValidationResponse(BaseModel):
    factor_report: Dict[str, Any]
    gate: Dict[str, Any]


class QuantTearsheetRequest(BaseModel):
    factor_values: Dict[str, Dict[str, Optional[float]]] = Field(
        ...,
        description="日期 -> {股票代码: 因子值} 映射（t 日可得值）",
    )
    prices: Dict[str, Dict[str, Optional[float]]] = Field(
        ...,
        description="日期 -> {股票代码: 复权收盘价} 映射",
    )
    periods: List[int] = Field(default_factory=lambda: [1, 5, 10, 20], description="多持有期（交易日）")
    n_quantiles: int = Field(5, ge=2, le=10)
    min_cross_section: int = Field(10, ge=3)


class QuantTearsheetResponse(BaseModel):
    tearsheet: Dict[str, Any]


class QuantBarItem(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float


class QuantCrosscheckRequest(BaseModel):
    bars: List[QuantBarItem] = Field(..., min_length=5, description="按时间排序的 OHLC K 线序列")
    signals: List[int] = Field(..., min_length=5, description="与 bars 等长的收盘目标仓位信号（1=多，0=空）")
    screening_metrics: Optional[Dict[str, float]] = Field(
        None,
        description="可选：VectorBT 等初筛引擎给出的 total_return / sharpe_ann，用于三方偏差校验",
    )
    initial_cash: float = Field(100_000.0, gt=0.0)
    position_weight: float = Field(1.0, gt=0.0, le=1.0)
    fee_bps: float = Field(10.0, ge=0.0)
    slippage_bps: float = Field(5.0, ge=0.0)
    stop_loss_pct: Optional[float] = Field(None, gt=0.0)
    take_profit_pct: Optional[float] = Field(None, gt=0.0)
    max_total_return_diff: float = Field(0.05, gt=0.0)
    max_sharpe_diff: float = Field(0.35, gt=0.0)
    periods_per_year: int = Field(252, ge=1)


class QuantCrosscheckResponse(BaseModel):
    crosscheck: Dict[str, Any]
    gate: Dict[str, Any]


class QuantFactorRegistryItem(BaseModel):
    factor_id: str
    name: str
    source: str
    family: str
    role: str
    ic_status: str
    screening_eligible: bool
    eval_horizon_days: Optional[int] = None
    n_periods: Optional[int] = None
    pearson_ic_mean: Optional[float] = None
    rank_ic_mean: Optional[float] = None
    rank_ic_std: Optional[float] = None
    rank_icir: Optional[float] = None
    rank_ic_nw_tstat: Optional[float] = None
    top_minus_bottom_mean: Optional[float] = None
    quantile_monotonicity: Optional[float] = None
    top_quantile_turnover_mean: Optional[float] = None
    columns_required: List[str] = Field(default_factory=list)
    note: str = ""
    meta: Dict[str, Any] = Field(default_factory=dict)
    validated_at: Optional[str] = None


class QuantFactorRegistryListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[QuantFactorRegistryItem]


class QuantFactorRegistrySummaryResponse(BaseModel):
    db_path: str
    total_factors: int
    screening_eligible_count: int
    profile_only_count: int
    alpha158_policy: str
    by_status: Dict[str, int]
    by_source: List[Dict[str, Any]]


class QuantDataManifestResponse(BaseModel):
    db_path: str
    tables: List[str]
    datasets: List[Dict[str, Any]]


class QuantMinuteBarItem(BaseModel):
    timestamp: str
    ticker: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class QuantMinuteBarsResponse(BaseModel):
    ticker: str
    resample: str
    count: int
    bars: List[QuantMinuteBarItem]


class QuantRLStatusResponse(BaseModel):
    torch_version: str
    gymnasium_version: str
    stable_baselines3_version: str
    finrl_installed: bool
    finrl_x_repo_present: bool
    finrl_x_repo_path: str
    supported_algorithms: List[str]
    execution_policy: Dict[str, Any]
    registered_models_count: int


class QuantRLModelsResponse(BaseModel):
    total: int
    models: List[Dict[str, Any]]


class QuantRLDryRunRequest(BaseModel):
    target_weights: Dict[str, float] = Field(..., description="目标仓位权重，如 {'AAPL': 0.2, 'MSFT': 0.2}")
    latest_prices: Dict[str, float] = Field(..., description="各标的最新价格")
    current_positions: Dict[str, float] = Field(default_factory=dict, description="当前持仓股数")
    account_equity: float = Field(100_000.0, gt=0.0)
    cash_available: Optional[float] = Field(None, ge=0.0)
    max_order_notional: float = Field(5_000.0, gt=0.0)
    min_order_notional: float = Field(100.0, ge=0.0)
    max_single_weight: float = Field(0.35, gt=0.0, le=1.0)
    max_gross_exposure: float = Field(0.95, gt=0.0, le=1.0)
    max_portfolio_turnover: float = Field(0.50, gt=0.0, le=2.0)
    dry_run: bool = Field(True, description="必须为 true；传 false 将被安全红线 403 硬拦截")


class QuantRLDryRunResponse(BaseModel):
    mode: str
    broker_orders_submitted: int
    auto_trading_enabled: bool
    pretrade_risk_passed: bool
    account_equity: float
    gross_target_exposure: float
    estimated_turnover_ratio: float
    approved_dry_run_orders: int
    rejected_orders: int
    portfolio_checks: List[Dict[str, Any]]
    orders: List[Dict[str, Any]]
    risk_config: Dict[str, Any]


class QuantDebateRequest(BaseModel):
    ticker: str = Field(..., min_length=1, description="股票代码，如 AAPL")
    sentiment_score: Optional[float] = Field(None, description="快速版 AI 报告情绪分（0-100）")
    action_label: Optional[str] = Field(None, description="快速版 AI 报告建议标签")
    news_summary: Optional[str] = Field(None, description="资讯摘要上下文")
    fundamental_context: Optional[Dict[str, Any]] = Field(None, description="可选基本面字段（pe_ratio/roe/revenue_growth_yoy）")
    as_of_date: Optional[str] = Field(None, description="报告生成时间或截止日期（ISO 时间戳或 YYYY-MM-DD），传入后严禁读取该时点之后的行情")
    use_latest_market_data: bool = Field(False, description="是否按最新行情作为一次新分析重跑")


class QuantDebateResponse(BaseModel):
    ticker: str
    framework: str
    persona_packaging_used: bool
    generated_at: str
    market_snapshot: Dict[str, Any]
    analysts: List[Dict[str, Any]]
    debate: Dict[str, Any]
    risk_manager: Dict[str, Any]
    portfolio_manager: Dict[str, Any]
    ledger: Dict[str, Any]


class QuantLedgerListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    chain_verification: Dict[str, Any]
    items: List[Dict[str, Any]]


class QuantLedgerVerifyResponse(BaseModel):
    valid: bool
    checked_count: int
    broken_seq_id: Optional[int] = None
    reason: str
    head_hash: str


class QuantKillSwitchStatusResponse(BaseModel):
    engaged: bool
    reason: str
    actor: str
    updated_at: Optional[str] = None
    state_path: str
    ledger_seq_id: Optional[int] = None
    ledger_entry_hash: Optional[str] = None


class QuantKillSwitchUpdateRequest(BaseModel):
    engaged: bool = Field(..., description="true=开启全局熔断，false=解除熔断")
    reason: str = Field("", description="操作原因")
    actor: str = Field("user", description="操作人")
