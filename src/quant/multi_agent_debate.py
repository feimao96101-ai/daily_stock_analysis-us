# -*- coding: utf-8 -*-
"""第 4 期：TradingAgents 风格多智能体深度辩论引擎（只借结构，不借人物包装）。

结构严格对齐《26 项借鉴 vs 我们现有》：
- 现有单一 AI 分析报告保留为「快速版」；深度分析走本多智能体辩论流水线，接在 AI 报告下方。
- 借鉴 TradingAgents（4 分析师 + 多空辩论 + 风控 + 组合经理）与 ai-hedge-fund 的多智能体
  协同结构，**绝不引入巴菲特/芒格等人物角色包装**，全部采用客观职能型角色：
  1. 技术与量价分析师（technical_analyst）
  2. 基本面与估值分析师（fundamental_analyst）
  3. 舆情与新闻分析师（sentiment_news_analyst）
  4. 量化画像与因子门禁分析师（quant_profile_analyst）
  -> 多方研究员（bull_researcher） vs 空方研究员（bear_researcher）结构化辩论
  -> 风控官（risk_manager，强联动 Kill Switch 总开关）
  -> 组合经理（portfolio_manager，输出最终研究结论；绝不自动下单）
- 每次辩论自动写入 `data/quant.db` 的 SHA-256 哈希链决策账本（`decision_ledger`）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.quant.factor_registry_pipeline import DEFAULT_SP500_PARQUET
from src.quant.governance import DEFAULT_KILL_SWITCH_PATH, HashChainLedger, QuantKillSwitch
from src.quant.quant_db import DEFAULT_QUANT_DB_PATH, QuantDatabase


FORBIDDEN_PERSONA_NAMES = ("buffett", "munger", "graham", "lynch", "wood", "burry", "dalio", "巴菲特", "芒格")


@dataclass
class AnalystReport:
    agent_id: str
    role_title: str
    stance: str            # bullish | neutral | bearish
    confidence: float      # 0.0 ~ 1.0
    summary: str
    evidence: List[str]
    data_gaps: List[str]


def _resolve_visible_cutoff_date(as_of_date: Optional[str]) -> Optional[pd.Timestamp]:
    """将报告生成时间或截止日期转为当时已可见的最新收盘交易日上限（防止历史报告前视）。

    规则：
    - 纯日期（如 '2026-11-27'）：允许读取 <= 2026-11-27 的收盘数据；
    - 带时间的 ISO 时间戳（如 '2026-11-27T14:00:00-05:00' 或 '2026-12-01T15:30:00-05:00'）：
      换算到美东时区（America/New_York），调用项目交易日历 `get_effective_trading_date("us", current_time=...)`
      按当天实际收盘时间（含 13:00 提前收盘日，如感恩节次日 2026-11-27）判定已完成收盘日；
      仅当日历不可用时回退至 16:00 固定规则。
    """
    if not as_of_date or not str(as_of_date).strip():
        return None
    raw_str = str(as_of_date).strip()
    if len(raw_str) == 10 and raw_str[4] == "-" and raw_str[7] == "-":
        return pd.Timestamp(raw_str).normalize()

    from datetime import timedelta
    from zoneinfo import ZoneInfo

    ts = pd.Timestamp(raw_str)
    et = ZoneInfo("America/New_York")
    if ts.tzinfo is None:
        et_dt = ts.to_pydatetime().replace(tzinfo=et)
    else:
        et_dt = ts.tz_convert(et).to_pydatetime()

    try:
        from src.core.trading_calendar import get_effective_trading_date

        cutoff_day = get_effective_trading_date("us", current_time=et_dt)
        return pd.Timestamp(cutoff_day).normalize()
    except Exception:
        cutoff_day = et_dt.date() if et_dt.hour >= 16 else (et_dt.date() - timedelta(days=1))
        return pd.Timestamp(cutoff_day).normalize()


def _load_ticker_market_snapshot(
    ticker: str,
    *,
    sp500_parquet: Optional[Path | str] = None,
    as_of_date: Optional[str] = None,
) -> Dict[str, Any]:
    """从本地日线 parquet 读取指定标的快照（严格分离普通收盘价与连续复权指标，支持历史时点防前视）。"""
    path = Path(sp500_parquet) if sp500_parquet is not None else DEFAULT_SP500_PARQUET
    tk = ticker.strip().upper()
    if not path.is_file():
        return {"available": False, "ticker": tk, "reason": "本地日线 parquet 不存在"}

    try:
        df = pd.read_parquet(path, filters=[("code", "==", tk)])
    except Exception:
        df = pd.read_parquet(path)
        df = df[df["code"].astype(str).str.upper() == tk]

    if df.empty:
        return {"available": False, "ticker": tk, "reason": f"本地日线库未收录 {tk}"}

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    cutoff_ts = _resolve_visible_cutoff_date(as_of_date)
    if cutoff_ts is not None:
        df = df[df["date"] <= cutoff_ts]
        if df.empty:
            return {
                "available": False,
                "ticker": tk,
                "effective_cutoff_date": cutoff_ts.strftime("%Y-%m-%d"),
                "reason": f"{tk} 在 {cutoff_ts.strftime('%Y-%m-%d')} 及之前无本地日线数据",
            }

    # 1. 最新普通收盘价（展示最近收盘价使用 close，不因缺 adj_close 退回旧日）
    close_df = df.dropna(subset=["close"]).sort_values("date")
    if close_df.empty:
        return {"available": False, "ticker": tk, "reason": f"{tk} 缺少有效收盘价数据"}

    close_as_of = str(pd.Timestamp(close_df["date"].iloc[-1]))[:10]
    last_close = float(close_df["close"].iloc[-1])

    # 2. 连续复权序列（收益、均线、波动率、回撤严格使用口径一致的真实 adj_close，绝不填成普通 close）
    if "adj_close" in df.columns:
        adj_df = df.dropna(subset=["adj_close"]).sort_values("date")
        pending_mask = df["close"].notna() & df["adj_close"].isna()
        pending_adj_dates = sorted(
            pd.Timestamp(d).strftime("%Y-%m-%d") for d in df.loc[pending_mask, "date"].dropna().unique()
        )
    else:
        adj_df = df.iloc[0:0]
        pending_adj_dates = sorted(
            pd.Timestamp(d).strftime("%Y-%m-%d") for d in close_df["date"].dropna().unique()
        )

    if len(adj_df) < 25:
        return {
            "available": False,
            "ticker": tk,
            "as_of": close_as_of,
            "close_as_of": close_as_of,
            "last_close": round(last_close, 4),
            "pending_adj_close_dates": pending_adj_dates,
            "reason": f"{tk} 有效复权历史不足 25 个交易日",
        }

    px = adj_df["adj_close"].to_numpy(dtype=float)
    vol = adj_df["volume"].to_numpy(dtype=float)
    rets = np.diff(px) / px[:-1]

    adj_close_as_of = str(pd.Timestamp(adj_df["date"].iloc[-1]))[:10]
    last_adj_close = float(px[-1])
    adj_close_lagging = adj_close_as_of < close_as_of

    ret_5d = float(px[-1] / px[-6] - 1.0)
    ret_20d = float(px[-1] / px[-21] - 1.0)
    ret_60d = float(px[-1] / px[-61] - 1.0) if len(px) >= 61 else None
    ma20 = float(np.mean(px[-20:]))
    ma60 = float(np.mean(px[-60:])) if len(px) >= 60 else None
    vol_20d_ann = float(np.std(rets[-20:], ddof=1) * math.sqrt(252))
    peak_60d = float(np.max(px[-60:])) if len(px) >= 60 else float(np.max(px))
    dd_from_peak = float(last_adj_close / peak_60d - 1.0)
    avg_vol_20 = float(np.mean(vol[-20:]))
    vol_ratio = float(vol[-1] / avg_vol_20) if avg_vol_20 > 0 else 1.0

    return {
        "available": True,
        "ticker": tk,
        "as_of": close_as_of,
        "close_as_of": close_as_of,
        "adj_close_as_of": adj_close_as_of,
        "indicator_as_of": adj_close_as_of,
        "adj_close_lagging": adj_close_lagging,
        "pending_adj_close_dates": pending_adj_dates,
        "effective_cutoff_date": cutoff_ts.strftime("%Y-%m-%d") if cutoff_ts is not None else None,
        "price_source": "adj_close" if not adj_close_lagging else "split_close_and_adj_indicators",
        "bars": int(len(close_df)),
        "adj_bars": int(len(adj_df)),
        "last_close": round(last_close, 4),
        "last_adj_close": round(last_adj_close, 4),
        "ret_5d": round(ret_5d, 6),
        "ret_20d": round(ret_20d, 6),
        "ret_60d": round(ret_60d, 6) if ret_60d is not None else None,
        "above_ma20": bool(last_adj_close > ma20),
        "above_ma60": bool(last_adj_close > ma60) if ma60 is not None else None,
        "vol_20d_ann": round(vol_20d_ann, 6),
        "drawdown_from_60d_high": round(dd_from_peak, 6),
        "volume_ratio_20d": round(vol_ratio, 4),
        "sector": str(df["sector"].dropna().iloc[-1]) if "sector" in df.columns and df["sector"].notna().any() else "Unknown",
    }


def run_multi_agent_debate(
    ticker: str,
    *,
    quick_report_context: Optional[Dict[str, Any]] = None,
    market_snapshot: Optional[Dict[str, Any]] = None,
    fundamental_context: Optional[Dict[str, Any]] = None,
    as_of_date: Optional[str] = None,
    use_latest_market_data: bool = False,
    db_path: Optional[Path | str] = None,
    kill_switch_path: Optional[Path | str] = None,
    sp500_parquet: Optional[Path | str] = None,
    llm_refiner: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """运行 TradingAgents 4 分析师 + 多空辩论 + 风控 + 组合经理深度分析，并写入哈希链账本。"""
    tk = ticker.strip().upper()
    if not tk:
        raise ValueError("ticker 不能为空")

    ctx = quick_report_context or {}
    effective_as_of = None if use_latest_market_data else as_of_date
    if market_snapshot is not None:
        snap = dict(market_snapshot)
    else:
        snap = _load_ticker_market_snapshot(
            tk,
            sp500_parquet=sp500_parquet,
            as_of_date=effective_as_of,
        )
    if use_latest_market_data:
        snap["analysis_mode"] = "latest_reanalysis"
    elif as_of_date:
        snap["analysis_mode"] = "historical_as_of"
    else:
        snap["analysis_mode"] = "latest"
    snap["requested_as_of_date"] = as_of_date
    fund = fundamental_context or {}

    ks = QuantKillSwitch(state_path=kill_switch_path or DEFAULT_KILL_SWITCH_PATH, db_path=db_path or DEFAULT_QUANT_DB_PATH)
    ks_status = ks.get_status()

    # ------------------------------------------------------------------
    # Stage 1: 4 位客观职能型分析师（无任何人物包装）
    # ------------------------------------------------------------------

    # 1) 技术与量价结构分析师
    if snap.get("available"):
        r20 = float(snap.get("ret_20d", 0.0))
        r5 = float(snap.get("ret_5d", 0.0))
        vol_ann = float(snap.get("vol_20d_ann", 0.25))
        above_ma20 = bool(snap.get("above_ma20", False))
        above_ma60 = snap.get("above_ma60")
        tech_score = (1 if above_ma20 else -1) + (1 if r20 > 0.03 else (-1 if r20 < -0.03 else 0))
        if above_ma60 is True:
            tech_score += 1
        elif above_ma60 is False:
            tech_score -= 1

        tech_stance = "bullish" if tech_score >= 2 else ("bearish" if tech_score <= -2 else "neutral")
        tech_conf = min(0.85, 0.50 + 0.10 * abs(tech_score))
        close_as_of = snap.get("close_as_of") or snap.get("as_of")
        adj_as_of = snap.get("adj_close_as_of") or close_as_of
        adj_lagging = bool(snap.get("adj_close_lagging"))
        pending_dates = snap.get("pending_adj_close_dates") or []
        tech_gaps: List[str] = []
        if adj_lagging:
            pending_txt = "、".join(pending_dates) if pending_dates else "最近增量日"
            tech_summary = (
                f"{tk} 最新收盘 {snap.get('last_close')}（{close_as_of} 普通收盘价）；"
                f"连续复权指标（涨跌/均线/波动率）截至 {adj_as_of}（{pending_txt} 复权价待回补），"
                f"5日/20日复权涨跌 {r5:+.2%}/{r20:+.2%}，年化波动率 {vol_ann:.1%}。"
            )
            tech_gaps.append(f"复权收盘价待回补（{pending_txt}），连续复权指标截至 {adj_as_of}")
        else:
            tech_summary = (
                f"{tk} 截至 {close_as_of} 收盘 {snap.get('last_close')}，"
                f"5日/20日复权涨跌 {r5:+.2%}/{r20:+.2%}，年化波动率 {vol_ann:.1%}。"
            )

        tech_report = AnalystReport(
            agent_id="technical_analyst",
            role_title="技术与量价分析师",
            stance=tech_stance,
            confidence=round(tech_conf, 2),
            summary=tech_summary,
            evidence=[
                f"20日均线位置（截至 {adj_as_of} 复权序列）：{'站上 MA20' if above_ma20 else '低于 MA20'}",
                f"60日高点回撤（截至 {adj_as_of} 复权序列）：{float(snap.get('drawdown_from_60d_high', 0.0)):+.2%}",
                f"20日量比：{float(snap.get('volume_ratio_20d', 1.0)):.2f}x",
            ],
            data_gaps=tech_gaps,
        )
    else:
        tech_report = AnalystReport(
            agent_id="technical_analyst",
            role_title="技术与量价分析师",
            stance="neutral",
            confidence=0.35,
            summary=f"未获取到 {tk} 本地日线历史，技术面保持中性。",
            evidence=[],
            data_gaps=[str(snap.get("reason", "缺少本地日线数据"))],
        )

    # 2) 基本面与估值质量分析师
    pe = fund.get("pe_ratio")
    rev_growth = fund.get("revenue_growth_yoy")
    roe = fund.get("roe")
    if pe is not None or rev_growth is not None or roe is not None:
        f_score = 0
        f_ev: List[str] = []
        if pe is not None:
            f_ev.append(f"市盈率 PE={float(pe):.1f}x")
            if 0 < float(pe) <= 25:
                f_score += 1
            elif float(pe) > 50 or float(pe) < 0:
                f_score -= 1
        if rev_growth is not None:
            f_ev.append(f"营收同比={float(rev_growth):+.1%}")
            if float(rev_growth) >= 0.10:
                f_score += 1
            elif float(rev_growth) < 0:
                f_score -= 1
        if roe is not None:
            f_ev.append(f"ROE={float(roe):.1%}")
            if float(roe) >= 0.15:
                f_score += 1
            elif float(roe) < 0.05:
                f_score -= 1
        f_stance = "bullish" if f_score >= 2 else ("bearish" if f_score <= -1 else "neutral")
        fund_report = AnalystReport(
            agent_id="fundamental_analyst",
            role_title="基本面与估值分析师",
            stance=f_stance,
            confidence=0.65,
            summary=f"基于传入基本面快照评估 {tk}，综合倾向 {f_stance}。",
            evidence=f_ev,
            data_gaps=[],
        )
    else:
        fund_report = AnalystReport(
            agent_id="fundamental_analyst",
            role_title="基本面与估值分析师",
            stance="neutral",
            confidence=0.30,
            summary="当前离线日线面板不含财报估值字段，基本面不作臆测、保持中性。",
            evidence=[f"所属行业：{snap.get('sector', 'Unknown')}"],
            data_gaps=["缺少 PIT 财报字段（PE/ROE/营收增速/自由现金流）"],
        )

    # 3) 舆情与新闻事件分析师
    sent_score = ctx.get("sentiment_score")
    quick_action = str(ctx.get("action_label") or ctx.get("operation_advice") or "").strip()
    news_summary = str(ctx.get("news_summary") or "").strip()
    if sent_score is not None:
        sc = float(sent_score)
        s_stance = "bullish" if sc >= 65 else ("bearish" if sc <= 40 else "neutral")
        s_ev = [f"快速版 AI 报告情绪分：{sc:.0f}/100"]
        if quick_action:
            s_ev.append(f"快速版建议：{quick_action}（仅作参考输入，不直接当交易信号）")
        if news_summary:
            s_ev.append(f"资讯摘要：{news_summary[:140]}")
        sent_report = AnalystReport(
            agent_id="sentiment_news_analyst",
            role_title="舆情与新闻分析师",
            stance=s_stance,
            confidence=0.55,
            summary=f"结合快速版报告情绪与资讯上下文，舆情面偏 {s_stance}。",
            evidence=s_ev,
            data_gaps=[] if news_summary else ["未附带原始新闻逐条明细"],
        )
    else:
        sent_report = AnalystReport(
            agent_id="sentiment_news_analyst",
            role_title="舆情与新闻分析师",
            stance="neutral",
            confidence=0.30,
            summary="未提供快速报告情绪或实时新闻摘要，舆情面保持中性。",
            evidence=[],
            data_gaps=["缺少实时新闻与事件情绪输入"],
        )

    # 4) 量化画像与因子门禁分析师
    qdb = QuantDatabase(db_path or DEFAULT_QUANT_DB_PATH)
    reg_sum = qdb.get_registry_summary()
    eligible_cnt = int(reg_sum.get("screening_eligible_count", 0))
    total_fac = int(reg_sum.get("total_factors", 0))
    quant_report = AnalystReport(
        agent_id="quant_profile_analyst",
        role_title="量化画像与因子门禁分析师",
        stance="neutral",
        confidence=0.60,
        summary=(
            f"当前因子库共登记 {total_fac} 个因子，通过 5 日 Alphalens IC 门禁的选股候选共 {eligible_cnt} 个；"
            "Alpha158 仅作描述性画像、不构成方向信号。"
        ),
        evidence=[
            f"已验证选股候选因子数：{eligible_cnt} / {total_fac}",
            "规则约束：VectorBT 仅初筛，Alpha158 仅画像，1 日验证默认仅持仓口径",
        ],
        data_gaps=["单标的多因子实时打分需在多因子组合上线后补全"],
    )

    analysts = [tech_report, fund_report, sent_report, quant_report]

    # ------------------------------------------------------------------
    # Stage 2: 多空研究员结构化辩论（Bull vs Bear）
    # ------------------------------------------------------------------
    bull_points: List[str] = []
    bear_points: List[str] = []
    for a in analysts:
        if a.stance == "bullish":
            bull_points.append(f"[{a.role_title}] {a.summary}")
        elif a.stance == "bearish":
            bear_points.append(f"[{a.role_title}] {a.summary}")
        for gap in a.data_gaps:
            bear_points.append(f"[证据缺口/{a.role_title}] {gap}")

    if not bull_points:
        bull_points.append("当前四维分析未形成显著多头共振，仅存在低置信度观察机会。")
    if not bear_points:
        bear_points.append("需防范高位波动放大及样本外因子失效风险。")

    bull_case = {
        "agent_id": "bull_researcher",
        "role_title": "多方研究员",
        "thesis": f"支持关注 {tk} 的看涨论据共 {len(bull_points)} 条。",
        "arguments": bull_points,
        "invalidation_conditions": [
            "收盘跌破 20 日均线或单笔回撤触及止损线",
            "核心多头催化落空或波动率显著抬升",
        ],
    }
    bear_case = {
        "agent_id": "bear_researcher",
        "role_title": "空方研究员",
        "thesis": f"针对 {tk} 的风险质疑与反驳共 {len(bear_points)} 条。",
        "arguments": bear_points,
        "downside_risks": [
            "单一 AI 报告无独立统计预测力，必须防过度自信",
            "在缺少基本面与 PIT 财报核验时，趋势信号易受财报跳空冲击",
        ],
    }

    # ------------------------------------------------------------------
    # Stage 3: 风控官裁定（强联动 Kill Switch 总开关）
    # ------------------------------------------------------------------
    vol_ann_val = float(snap.get("vol_20d_ann", 0.30)) if snap.get("available") else 0.35
    dd_val = float(snap.get("drawdown_from_60d_high", 0.0)) if snap.get("available") else 0.0
    risk_flags: List[str] = []

    if ks_status["engaged"]:
        risk_verdict = "VETO"
        max_pos_pct = 0.0
        risk_flags.append(f"全局 Kill Switch 已开启：{ks_status['reason']}")
    else:
        if vol_ann_val > 0.45:
            risk_flags.append(f"20 日年化波动率偏高（{vol_ann_val:.1%} > 45%）")
        if dd_val < -0.15:
            risk_flags.append(f"距 60 日高点回撤较大（{dd_val:.1%}）")
        if not snap.get("available"):
            risk_flags.append("缺少本地日线风险数据")

        if len(risk_flags) >= 2 or not snap.get("available"):
            risk_verdict = "REDUCE_SIZE"
            max_pos_pct = 0.05
        elif len(risk_flags) == 1:
            risk_verdict = "REDUCE_SIZE"
            max_pos_pct = 0.08
        else:
            risk_verdict = "APPROVE_RESEARCH"
            max_pos_pct = 0.12

    risk_decision = {
        "agent_id": "risk_manager",
        "role_title": "风控官",
        "verdict": risk_verdict,
        "kill_switch_engaged": bool(ks_status["engaged"]),
        "max_suggested_position_pct": max_pos_pct,
        "risk_flags": risk_flags,
        "note": (
            "总开关处于熔断状态，所有研究建议强制降级为观望/零仓位。"
            if ks_status["engaged"]
            else "风控裁定仅作研究仓位上限参考，任何下单须人工经手动交易审批闸门确认。"
        ),
    }

    # ------------------------------------------------------------------
    # Stage 4: 组合经理最终裁定（绝不自动下单）
    # ------------------------------------------------------------------
    stance_map = {"bullish": 1, "neutral": 0, "bearish": -1}
    net_stance = sum(stance_map[a.stance] for a in analysts)
    if risk_verdict == "VETO":
        pm_action = "HOLD_WATCH"
        pm_summary = "因 Kill Switch 总开关处于开启状态，组合经理一票否决建仓，维持观望（建议仓位 0%）。"
    elif net_stance >= 2 and risk_verdict in ("APPROVE_RESEARCH", "REDUCE_SIZE"):
        pm_action = "BUY_CANDIDATE"
        pm_summary = (
            f"多空辩论后综合偏多（净立场 +{net_stance}），列入研究买入候选，"
            f"建议单标的仓位上限 <= {max_pos_pct:.0%}，须人工核验后决策。"
        )
    elif net_stance <= -2:
        pm_action = "AVOID"
        pm_summary = f"多空辩论后综合偏空（净立场 {net_stance}），建议规避或保持空仓观望。"
    else:
        pm_action = "HOLD_WATCH"
        pm_summary = f"四维分析师存在分歧或证据不足（净立场 {net_stance:+d}），维持观望，等待更高确定性信号。"

    portfolio_decision = {
        "agent_id": "portfolio_manager",
        "role_title": "组合经理",
        "final_action": pm_action,
        "max_suggested_position_pct": max_pos_pct if pm_action == "BUY_CANDIDATE" else 0.0,
        "net_analyst_stance": net_stance,
        "summary": pm_summary,
        "auto_trade_executed": False,
        "governance_notice": "本深度辩论替代单一报告的深度分析定位，但绝不自动下单；实盘/模拟盘下单必须由人工在手动交易闸门审批。",
    }

    result: Dict[str, Any] = {
        "ticker": tk,
        "framework": "trading_agents_structure_v1",
        "persona_packaging_used": False,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "market_snapshot": snap,
        "analysts": [asdict(a) for a in analysts],
        "debate": {
            "bull": bull_case,
            "bear": bear_case,
        },
        "risk_manager": risk_decision,
        "portfolio_manager": portfolio_decision,
    }

    # 可选外部 LLM 润色回调（如果调用方显式传入）
    if llm_refiner is not None:
        refined = llm_refiner(result)
        if isinstance(refined, dict):
            result.update(refined)

    # 强制写入 SHA-256 哈希链决策账本
    ledger = HashChainLedger(db_path=db_path or DEFAULT_QUANT_DB_PATH)
    ledger_entry = ledger.append(
        event_type="debate",
        ticker=tk,
        action=pm_action,
        payload={
            "framework": result["framework"],
            "analysis_mode": snap.get("analysis_mode"),
            "requested_as_of_date": snap.get("requested_as_of_date"),
            "close_as_of": snap.get("close_as_of") or snap.get("as_of"),
            "adj_close_as_of": snap.get("adj_close_as_of"),
            "net_analyst_stance": net_stance,
            "risk_verdict": risk_verdict,
            "kill_switch_engaged": bool(ks_status["engaged"]),
            "max_suggested_position_pct": portfolio_decision["max_suggested_position_pct"],
            "analyst_stances": {a.agent_id: a.stance for a in analysts},
        },
    )
    result["ledger"] = {
        "seq_id": ledger_entry["seq_id"],
        "decision_id": ledger_entry["decision_id"],
        "prev_hash": ledger_entry["prev_hash"],
        "entry_hash": ledger_entry["entry_hash"],
        "created_at": ledger_entry["created_at"],
    }
    return result
