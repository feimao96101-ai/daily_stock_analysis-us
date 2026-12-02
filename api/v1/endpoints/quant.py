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
    QuantDataManifestResponse,
    QuantDebateRequest,
    QuantDebateResponse,
    QuantFactorRegistryItem,
    QuantFactorRegistryListResponse,
    QuantFactorRegistrySummaryResponse,
    QuantFactorValidationRequest,
    QuantFactorValidationResponse,
    QuantKillSwitchStatusResponse,
    QuantKillSwitchUpdateRequest,
    QuantLedgerListResponse,
    QuantLedgerVerifyResponse,
    QuantMinuteBarItem,
    QuantMinuteBarsResponse,
    QuantModelResponse,
    QuantPanelItem,
    QuantPanelResponse,
    QuantRLDryRunRequest,
    QuantRLDryRunResponse,
    QuantRLModelsResponse,
    QuantRLStatusResponse,
    QuantReturnValidationRequest,
    QuantReturnValidationResponse,
    QuantTearsheetRequest,
    QuantTearsheetResponse,
    QuantValidationMethodologyResponse,
)
from data_provider.us_index_mapping import get_us_stock_yf_symbol, normalize_us_hyphen_symbol
from src.quant.cross_check import run_crosscheck_verification
from src.quant.factor_registry_pipeline import DEFAULT_SP500_PARQUET, sync_sp500_manifest
from src.quant.governance import HashChainLedger, QuantKillSwitch
from src.quant.minute_adapter import MinuteParquetAdapter
from src.quant.multi_agent_debate import run_multi_agent_debate
from src.quant.quant_db import QuantDatabase
from src.quant.rl_engine import (
    PreTradeRiskConfig,
    get_rl_runtime_info,
    run_alpaca_paper_dry_run,
)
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
        logger.error("Alpha158 factor computation failed: %s", exc, exc_info=True)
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
            validation_scope="factor",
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
            validation_scope="crosscheck",
            crosscheck_report=cc,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_crosscheck_input", "message": str(exc)},
        ) from exc
    return QuantCrosscheckResponse(crosscheck=cc, gate=gate)


@router.get(
    "/registry/summary",
    response_model=QuantFactorRegistrySummaryResponse,
    summary="因子注册表统计摘要（data/quant.db）",
    description="返回 factor_registry 各家族因子总数、IC 验证通过/失败/缺列数量及 Alpha158 画像策略声明",
)
def get_factor_registry_summary() -> QuantFactorRegistrySummaryResponse:
    db = QuantDatabase()
    return QuantFactorRegistrySummaryResponse(**db.get_registry_summary())


@router.get(
    "/registry/factors",
    response_model=QuantFactorRegistryListResponse,
    summary="查询量化因子注册表",
    description="支持按来源家族、角色（candidate_signal/profile_only）、IC 状态与选股资格筛选因子注册表",
)
def list_registered_factors(
    source: Optional[str] = Query(None, description="来源，如 vibe_academic / vibe_alpha101 / vibe_fundamental / vibe_qlib158 / dsa_alpha158"),
    family: Optional[str] = Query(None, description="家族，如 academic / alpha101 / fundamental / qlib158 / alpha158"),
    role: Optional[str] = Query(None, description="角色：candidate_signal 或 profile_only"),
    ic_status: Optional[str] = Query(None, description="IC 状态：passed / failed / missing_required_columns / error / unverified"),
    screening_eligible: Optional[bool] = Query(None, description="是否允许进入选股（Alpha158 恒为 false）"),
    search: Optional[str] = Query(None, description="关键字搜索 factor_id / name / note"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> QuantFactorRegistryListResponse:
    db = QuantDatabase()
    total, items = db.list_factors(
        source=source,
        family=family,
        role=role,
        ic_status=ic_status,
        screening_eligible=screening_eligible,
        search=search,
        limit=limit,
        offset=offset,
    )
    return QuantFactorRegistryListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[QuantFactorRegistryItem(**it) for it in items],
    )


@router.get(
    "/data/manifest",
    response_model=QuantDataManifestResponse,
    summary="量化数据集清单（data/quant.db）",
    description="返回 data/quant.db 表清单及已登记的数据集元信息（日线、1 分钟 parquet、287 因子库等）",
)
def get_quant_data_manifest() -> QuantDataManifestResponse:
    db = QuantDatabase()
    try:
        sync_sp500_manifest(db, DEFAULT_SP500_PARQUET)
    except Exception:
        pass
    return QuantDataManifestResponse(
        db_path=str(db.db_path),
        tables=db.list_tables(),
        datasets=db.list_data_manifest(),
    )


@router.get(
    "/data/minute/{ticker}",
    response_model=QuantMinuteBarsResponse,
    summary="读取美股 1 分钟 Parquet K 线（支持重采样）",
    description="通过 MinuteParquetAdapter 按标的谓词下推读取美股 1 分钟 OHLCV 数据，自动去重并支持 1m/5m/15m/30m/60m/1D 重采样",
)
def get_minute_bars(
    ticker: str,
    start: Optional[str] = Query(None, description="起始时间 ISO 字符串（UTC），如 2026-03-02T14:30:00Z"),
    end: Optional[str] = Query(None, description="结束时间 ISO 字符串（UTC）"),
    resample: str = Query("5m", description="周期：1m / 5m / 15m / 30m / 60m / 1D"),
    limit: int = Query(200, ge=1, le=2000, description="最多返回条数（取最近 N 条）"),
) -> QuantMinuteBarsResponse:
    adapter = MinuteParquetAdapter()
    try:
        df = adapter.load_bars(
            ticker,
            start=start,
            end=end,
            resample=resample,
            deduplicate=True,
            limit=limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "minute_parquet_not_found", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_minute_query", "message": str(exc)},
        ) from exc

    bars = [
        QuantMinuteBarItem(
            timestamp=pd.Timestamp(r["timestamp"]).isoformat(),
            ticker=str(r["ticker"]),
            open=float(r["open"]),
            high=float(r["high"]),
            low=float(r["low"]),
            close=float(r["close"]),
            volume=float(r["volume"]),
        )
        for _, r in df.iterrows()
    ]
    return QuantMinuteBarsResponse(
        ticker=ticker.strip().upper(),
        resample=resample,
        count=len(bars),
        bars=bars,
    )


@router.get(
    "/data/daily/{ticker}",
    response_model=QuantMinuteBarsResponse,
    summary="读取本地 S&P 500 日线 OHLCV（有效收盘价口径）",
    description="供持仓页、个股详情页与量化数据页的 lightweight-charts K 线图读取本地日线数据（使用拆股调整 OHLC，仅过滤 OHLC 缺失行）",
)
def get_daily_bars(
    ticker: str,
    limit: int = Query(180, ge=10, le=800, description="返回最近 N 个交易日"),
) -> QuantMinuteBarsResponse:
    tk = ticker.strip().upper()
    if not DEFAULT_SP500_PARQUET.is_file():
        raise HTTPException(
            status_code=404,
            detail={"error": "daily_parquet_not_found", "message": "本地日线 parquet 不存在"},
        )
    provider_code = get_us_stock_yf_symbol(tk) or tk
    alternate_code = normalize_us_hyphen_symbol(tk) or provider_code
    candidates = list(dict.fromkeys([tk, alternate_code]))
    try:
        df = pd.read_parquet(DEFAULT_SP500_PARQUET, filters=[("code", "in", candidates)])
    except Exception:
        df = pd.read_parquet(DEFAULT_SP500_PARQUET)
    codes = df["code"].astype(str).str.upper()
    selected_code = tk if codes.eq(tk).any() else alternate_code
    df = df.loc[codes.eq(selected_code)].dropna(subset=["open", "high", "low", "close"]).sort_values("date")
    if df.empty:
        return QuantMinuteBarsResponse(ticker=tk, resample="1D", count=0, bars=[])

    df = df.tail(int(limit))
    bars = [
        QuantMinuteBarItem(
            timestamp=pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
            ticker=tk,
            open=float(r["open"]),
            high=float(r["high"]),
            low=float(r["low"]),
            close=float(r["close"]),
            volume=float(r["volume"]) if pd.notna(r["volume"]) else 0.0,
        )
        for _, r in df.iterrows()
    ]
    return QuantMinuteBarsResponse(ticker=tk, resample="1D", count=len(bars), bars=bars)


@router.get(
    "/rl/status",
    response_model=QuantRLStatusResponse,
    summary="强化学习（FinRL + FinRL-X）运行时与安全策略状态",
    description="返回真实安装的 PyTorch / Gymnasium / Stable-Baselines3 / FinRL / FinRL-X 状态及禁止自动交易声明",
)
def get_rl_status() -> QuantRLStatusResponse:
    info = get_rl_runtime_info()
    models = QuantDatabase().list_rl_models(limit=200)
    return QuantRLStatusResponse(**info, registered_models_count=len(models))


@router.get(
    "/rl/models",
    response_model=QuantRLModelsResponse,
    summary="查询已登记强化学习模型（data/quant.db）",
    description="返回 data/quant.db 中 rl_models 表记录的模型元信息、样本外评估结果与盘前风控配置",
)
def list_rl_models(limit: int = Query(50, ge=1, le=200)) -> QuantRLModelsResponse:
    models = QuantDatabase().list_rl_models(limit=limit)
    return QuantRLModelsResponse(total=len(models), models=models)


@router.post(
    "/rl/dry-run",
    response_model=QuantRLDryRunResponse,
    summary="FinRL-X 盘前风控 + Alpaca Paper Dry-Run 推演（严禁自动下单）",
    description="对目标组合权重执行盘前风控检查并生成模拟单预览；dry_run=false 将被 403 硬拦截，broker_orders_submitted 恒为 0",
)
def run_rl_paper_dry_run(req: QuantRLDryRunRequest) -> QuantRLDryRunResponse:
    cfg = PreTradeRiskConfig(
        max_order_notional=req.max_order_notional,
        min_order_notional=req.min_order_notional,
        max_single_weight=req.max_single_weight,
        max_gross_exposure=req.max_gross_exposure,
        max_portfolio_turnover=req.max_portfolio_turnover,
        require_dry_run=True,
        auto_trade_allowed=False,
    )
    try:
        report = run_alpaca_paper_dry_run(
            target_weights=req.target_weights,
            latest_prices=req.latest_prices,
            current_positions=req.current_positions,
            account_equity=req.account_equity,
            cash_available=req.cash_available,
            risk_config=cfg,
            dry_run=req.dry_run,
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail={"error": "auto_trading_forbidden", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_rl_dry_run_input", "message": str(exc)},
        ) from exc
    return QuantRLDryRunResponse(**report)


@router.post(
    "/debate/run",
    response_model=QuantDebateResponse,
    summary="运行 TradingAgents 多智能体深度辩论（无人物包装）",
    description="4 位客观职能型分析师 + 多空研究员辩论 + 风控官（联动 Kill Switch）+ 组合经理；自动写入 SHA-256 哈希链决策账本，严禁自动下单",
)
def run_debate(req: QuantDebateRequest) -> QuantDebateResponse:
    try:
        res = run_multi_agent_debate(
            req.ticker,
            quick_report_context={
                "sentiment_score": req.sentiment_score,
                "action_label": req.action_label,
                "news_summary": req.news_summary,
            },
            fundamental_context=req.fundamental_context,
            as_of_date=req.as_of_date,
            use_latest_market_data=req.use_latest_market_data,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_debate_input", "message": str(exc)},
        ) from exc
    return QuantDebateResponse(**res)


@router.get(
    "/ledger",
    response_model=QuantLedgerListResponse,
    summary="查询 SHA-256 哈希链决策账本",
    description="分页返回 data/quant.db 中 decision_ledger 记录，并附带全链完整性校验结果",
)
def get_decision_ledger(
    ticker: Optional[str] = Query(None, description="按股票代码过滤"),
    event_type: Optional[str] = Query(None, description="按事件类型过滤，如 debate / kill_switch"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> QuantLedgerListResponse:
    ledger = HashChainLedger()
    data = ledger.list_entries(ticker=ticker, event_type=event_type, limit=limit, offset=offset)
    verify = ledger.verify_chain()
    return QuantLedgerListResponse(**data, chain_verification=verify)


@router.get(
    "/ledger/verify",
    response_model=QuantLedgerVerifyResponse,
    summary="校验决策账本 SHA-256 哈希链完整性",
    description="从 GENESIS 起逐条重算哈希，检测任何篡改或断链",
)
def verify_decision_ledger() -> QuantLedgerVerifyResponse:
    return QuantLedgerVerifyResponse(**HashChainLedger().verify_chain())


@router.get(
    "/governance/kill-switch",
    response_model=QuantKillSwitchStatusResponse,
    summary="查询量化全局总开关（Kill Switch）状态",
)
def get_kill_switch_status() -> QuantKillSwitchStatusResponse:
    return QuantKillSwitchStatusResponse(**QuantKillSwitch().get_status())


@router.post(
    "/governance/kill-switch",
    response_model=QuantKillSwitchStatusResponse,
    summary="开启或解除量化全局总开关（Kill Switch）",
    description="切换全局熔断开关，并强制写入一条 SHA-256 哈希链审计记录",
)
def update_kill_switch_status(req: QuantKillSwitchUpdateRequest) -> QuantKillSwitchStatusResponse:
    res = QuantKillSwitch().set_state(
        engaged=req.engaged,
        reason=req.reason,
        actor=req.actor,
    )
    return QuantKillSwitchStatusResponse(**res)
