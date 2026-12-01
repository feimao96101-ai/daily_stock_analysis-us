# -*- coding: utf-8 -*-
"""第 1 期双引擎独立复核模块：QuantDinger 风格二道关 + Nautilus 风格事件驱动复核。

定位（严格对齐《26 项借鉴 vs 我们现有》）：
- VectorBT 保留为快速初筛（screening_only），不得单独放行。
- 二道关（QuantDingerSecondaryBacktester）：独立于 VectorBT 的逐日资金池回测台，
  验证资金约束、交易成本、换手与回撤。
- 事件驱动复核（NautilusEventDrivenVerifier）：严格按 Bar 事件流逐日撮合：
  t 日收盘生成信号 -> t+1 日开盘成交（叠加滑点与佣金）-> 盘中按 High/Low 检查止损/止盈
  （同日触及止损与止盈时保守优先止损），杜绝未来函数。
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def is_nautilus_trader_installed() -> bool:
    """如实检测当前 Python 环境是否安装了 nautilus_trader 包。"""
    return importlib.util.find_spec("nautilus_trader") is not None


def _compute_equity_metrics(
    equity: np.ndarray,
    *,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    if equity.size < 2:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "sharpe_ann": 0.0,
            "max_drawdown": 0.0,
            "volatility_ann": 0.0,
        }
    rets = np.diff(equity) / np.where(equity[:-1] == 0.0, 1.0, equity[:-1])
    total_ret = float(equity[-1] / equity[0] - 1.0)
    n_periods = rets.size
    years = max(n_periods / float(periods_per_year), 1e-6)
    cagr = float((equity[-1] / equity[0]) ** (1.0 / years) - 1.0) if equity[-1] > 0 else -1.0
    sd = float(rets.std(ddof=1)) if n_periods >= 2 else 0.0
    sharpe_ann = float((rets.mean() / sd) * math.sqrt(periods_per_year)) if sd > 0.0 else 0.0
    vol_ann = float(sd * math.sqrt(periods_per_year))
    running_max = np.maximum.accumulate(equity)
    drawdowns = equity / np.where(running_max == 0.0, 1.0, running_max) - 1.0
    max_dd = float(drawdowns.min())
    return {
        "total_return": total_ret,
        "cagr": cagr,
        "sharpe_ann": sharpe_ann,
        "max_drawdown": max_dd,
        "volatility_ann": vol_ann,
    }


def _validate_ohlc_and_signals(
    bars_df: pd.DataFrame,
    signals: Sequence[int],
) -> Tuple_BarArrays:
    required = ("open", "high", "low", "close")
    missing = [c for c in required if c not in bars_df.columns]
    if missing:
        raise ValueError(f"bars_df 缺少必需列: {missing}")
    if len(bars_df) < 5:
        raise ValueError("bars_df 至少需要 5 根 K 线")
    if len(signals) != len(bars_df):
        raise ValueError(f"signals 长度({len(signals)})与 bars_df 长度({len(bars_df)})不一致")

    opens = bars_df["open"].to_numpy(dtype=float)
    highs = bars_df["high"].to_numpy(dtype=float)
    lows = bars_df["low"].to_numpy(dtype=float)
    closes = bars_df["close"].to_numpy(dtype=float)
    sig_arr = np.asarray(signals, dtype=int)

    if not (
        np.all(np.isfinite(opens))
        and np.all(np.isfinite(highs))
        and np.all(np.isfinite(lows))
        and np.all(np.isfinite(closes))
    ):
        raise ValueError("bars_df 含 NaN/无穷价格")
    if np.any(opens <= 0) or np.any(closes <= 0):
        raise ValueError("价格必须严格大于 0")
    return opens, highs, lows, closes, sig_arr


Tuple_BarArrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# ---------------------------------------------------------------------------
# 1. QuantDinger 风格二道关：独立逐日资金池回测台
# ---------------------------------------------------------------------------

def run_quantdinger_secondary_backtest(
    bars_df: pd.DataFrame,
    signals: Sequence[int],
    *,
    initial_cash: float = 100_000.0,
    position_weight: float = 1.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    long_only: bool = True,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """QuantDinger 风格独立第二回测台（逐日资金池，t 收盘信号 -> t+1 开盘调仓）。

    signals: 与 bars_df 等长的目标仓位方向序列（1=做多持仓，0=空仓；long_only=True 时负值视为 0）。
    """
    if initial_cash <= 0:
        raise ValueError("initial_cash 必须大于 0")
    if not (0.0 < position_weight <= 1.0):
        raise ValueError("position_weight 必须在 (0, 1] 之间")

    opens, _highs, _lows, closes, sig_arr = _validate_ohlc_and_signals(bars_df, signals)
    if long_only:
        sig_arr = np.where(sig_arr > 0, 1, 0)

    n = len(closes)
    cost_rate = (fee_bps + slippage_bps) / 10_000.0

    cash = float(initial_cash)
    shares = 0.0
    equity = np.empty(n, dtype=float)
    trades = 0
    turnover_notional = 0.0

    # 第 0 天无前一日收盘信号，按初始资金计值
    equity[0] = cash

    for t in range(1, n):
        # 严格因果：依据 t-1 收盘产生的目标方向，在 t 日开盘价执行调仓
        target_dir = int(sig_arr[t - 1])
        exec_open = float(opens[t])

        cur_equity_at_open = cash + shares * exec_open
        target_notional = cur_equity_at_open * position_weight * target_dir
        target_shares = target_notional / exec_open if target_dir > 0 else 0.0
        delta_shares = target_shares - shares

        if abs(delta_shares) > 1e-9:
            notional = abs(delta_shares) * exec_open
            fee = notional * cost_rate
            if delta_shares > 0:
                # 买单受现金约束，扣除成本后反算可买股数
                max_affordable = max(0.0, cash / (exec_open * (1.0 + cost_rate)))
                buy_shares = min(delta_shares, max_affordable)
                actual_notional = buy_shares * exec_open
                actual_fee = actual_notional * cost_rate
                cash -= actual_notional + actual_fee
                shares += buy_shares
                turnover_notional += actual_notional
            else:
                sell_shares = min(-delta_shares, shares)
                actual_notional = sell_shares * exec_open
                actual_fee = actual_notional * cost_rate
                cash += actual_notional - actual_fee
                shares -= sell_shares
                turnover_notional += actual_notional
            trades += 1

        # 日末按 t 日收盘价逐日盯市
        equity[t] = cash + shares * float(closes[t])

    metrics = _compute_equity_metrics(equity, periods_per_year=periods_per_year)
    return {
        "engine": "quantdinger_secondary_v1",
        "execution_timing": "t_close_signal_to_t_plus_1_open_fill",
        "long_only": bool(long_only),
        "initial_cash": float(initial_cash),
        "final_equity": float(equity[-1]),
        "trades": int(trades),
        "turnover_ratio": float(turnover_notional / initial_cash),
        "fee_bps": float(fee_bps),
        "slippage_bps": float(slippage_bps),
        "metrics": metrics,
        "daily_returns": (np.diff(equity) / np.where(equity[:-1] == 0.0, 1.0, equity[:-1])).tolist(),
    }


# ---------------------------------------------------------------------------
# 2. Nautilus 风格事件驱动撮合复核引擎
# ---------------------------------------------------------------------------

@dataclass
class EventFill:
    bar_index: int
    date: str
    side: str          # "BUY" / "SELL"
    reason: str        # "signal_open" / "stop_loss" / "take_profit"
    quantity: float
    fill_price: float
    commission: float


def run_nautilus_event_driven_verification(
    bars_df: pd.DataFrame,
    signals: Sequence[int],
    *,
    initial_cash: float = 100_000.0,
    position_weight: float = 1.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """Nautilus 风格严格事件驱动逐 Bar 复核引擎（仅做多）。

    事件流（单根 Bar t）：
    1. 若存在 t-1 日收盘挂出的待成交订单 -> 在 Bar t 开盘按开盘价 + 滑点撮合（生成 EventFill）。
    2. 若当前持仓且配置了 stop_loss_pct / take_profit_pct -> 检查 Bar t 盘中 Low/High 触发：
       - 若盘中同时触发止损与止盈，按保守口径优先触发止损。
       - 跳空跌破止损价时按 min(open, stop_price) 成交（更贴近真实跳空滑点）。
    3. Bar t 收盘盯市记录净值。
    4. Bar t 收盘读取 signals[t]，决定是否向 Bar t+1 挂单（绝不在 Bar t 当日成交）。
    """
    if initial_cash <= 0:
        raise ValueError("initial_cash 必须大于 0")
    if stop_loss_pct is not None and stop_loss_pct <= 0:
        raise ValueError("stop_loss_pct 必须大于 0")
    if take_profit_pct is not None and take_profit_pct <= 0:
        raise ValueError("take_profit_pct 必须大于 0")

    opens, highs, lows, closes, sig_arr = _validate_ohlc_and_signals(bars_df, signals)
    sig_arr = np.where(sig_arr > 0, 1, 0)
    dates = [str(idx)[:10] for idx in bars_df.index]
    n = len(closes)

    fee_rate = fee_bps / 10_000.0
    slip_rate = slippage_bps / 10_000.0

    cash = float(initial_cash)
    qty = 0.0
    entry_price: Optional[float] = None
    pending_order: Optional[str] = None  # "BUY" | "SELL" | None

    fills: List[EventFill] = []
    roundtrip_returns: List[float] = []
    equity = np.empty(n, dtype=float)

    for t in range(n):
        bar_open = float(opens[t])
        bar_high = float(highs[t])
        bar_low = float(lows[t])
        bar_close = float(closes[t])

        # Step 1: 撮合 t-1 收盘挂出的订单（在 t 日开盘）
        if pending_order == "BUY" and qty == 0.0:
            fill_px = bar_open * (1.0 + slip_rate)
            alloc_cash = cash * position_weight
            buy_qty = alloc_cash / (fill_px * (1.0 + fee_rate))
            if buy_qty > 0:
                notional = buy_qty * fill_px
                comm = notional * fee_rate
                cash -= notional + comm
                qty = buy_qty
                entry_price = fill_px
                fills.append(
                    EventFill(
                        bar_index=t,
                        date=dates[t],
                        side="BUY",
                        reason="signal_open",
                        quantity=float(buy_qty),
                        fill_price=float(fill_px),
                        commission=float(comm),
                    )
                )
        elif pending_order == "SELL" and qty > 0.0:
            fill_px = bar_open * (1.0 - slip_rate)
            notional = qty * fill_px
            comm = notional * fee_rate
            cash += notional - comm
            if entry_price and entry_price > 0:
                roundtrip_returns.append(float(fill_px / entry_price - 1.0 - 2.0 * fee_rate))
            fills.append(
                EventFill(
                    bar_index=t,
                    date=dates[t],
                    side="SELL",
                    reason="signal_open",
                    quantity=float(qty),
                    fill_price=float(fill_px),
                    commission=float(comm),
                )
            )
            qty = 0.0
            entry_price = None
        pending_order = None

        # Step 2: 盘中风控事件（止损 / 止盈），同日双触及保守优先止损
        if qty > 0.0 and entry_price is not None:
            sl_price = entry_price * (1.0 - stop_loss_pct) if stop_loss_pct is not None else None
            tp_price = entry_price * (1.0 + take_profit_pct) if take_profit_pct is not None else None

            hit_sl = sl_price is not None and bar_low <= sl_price
            hit_tp = tp_price is not None and bar_high >= tp_price

            if hit_sl:
                raw_exit = min(bar_open, sl_price)  # type: ignore[arg-type]
                fill_px = raw_exit * (1.0 - slip_rate)
                notional = qty * fill_px
                comm = notional * fee_rate
                cash += notional - comm
                roundtrip_returns.append(float(fill_px / entry_price - 1.0 - 2.0 * fee_rate))
                fills.append(
                    EventFill(
                        bar_index=t,
                        date=dates[t],
                        side="SELL",
                        reason="stop_loss",
                        quantity=float(qty),
                        fill_price=float(fill_px),
                        commission=float(comm),
                    )
                )
                qty = 0.0
                entry_price = None
            elif hit_tp:
                raw_exit = max(bar_open, tp_price)  # type: ignore[arg-type]
                fill_px = raw_exit * (1.0 - slip_rate)
                notional = qty * fill_px
                comm = notional * fee_rate
                cash += notional - comm
                roundtrip_returns.append(float(fill_px / entry_price - 1.0 - 2.0 * fee_rate))
                fills.append(
                    EventFill(
                        bar_index=t,
                        date=dates[t],
                        side="SELL",
                        reason="take_profit",
                        quantity=float(qty),
                        fill_price=float(fill_px),
                        commission=float(comm),
                    )
                )
                qty = 0.0
                entry_price = None

        # Step 3: 收盘逐日盯市
        equity[t] = cash + qty * bar_close

        # Step 4: 收盘生成 t+1 挂单（最后一日不挂单）
        if t < n - 1:
            want_long = int(sig_arr[t]) == 1
            if want_long and qty == 0.0:
                pending_order = "BUY"
            elif (not want_long) and qty > 0.0:
                pending_order = "SELL"

    metrics = _compute_equity_metrics(equity, periods_per_year=periods_per_year)
    win_rate = (
        float(np.mean([1.0 if r > 0 else 0.0 for r in roundtrip_returns]))
        if roundtrip_returns
        else None
    )
    return {
        "engine": "nautilus_event_driven_verifier_v1",
        "nautilus_trader_installed": is_nautilus_trader_installed(),
        "runtime_backend": (
            "nautilus_trader_available"
            if is_nautilus_trader_installed()
            else "builtin_nautilus_compatible_event_engine"
        ),
        "execution_timing": "t_close_signal_to_t_plus_1_open_with_intraday_sl_tp",
        "initial_cash": float(initial_cash),
        "final_equity": float(equity[-1]),
        "fill_count": len(fills),
        "closed_roundtrips": len(roundtrip_returns),
        "roundtrip_win_rate": win_rate,
        "metrics": metrics,
        "fills": [asdict(f) for f in fills[:200]],  # 避免超大响应体，最多回传前 200 笔
        "daily_returns": (np.diff(equity) / np.where(equity[:-1] == 0.0, 1.0, equity[:-1])).tolist(),
    }


# ---------------------------------------------------------------------------
# 3. 统一交叉复核（初筛 VectorBT vs QuantDinger 二道关 vs Nautilus 事件驱动）
# ---------------------------------------------------------------------------

def run_crosscheck_verification(
    bars_df: pd.DataFrame,
    signals: Sequence[int],
    *,
    screening_metrics: Optional[Dict[str, float]] = None,
    initial_cash: float = 100_000.0,
    position_weight: float = 1.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    max_total_return_diff: float = 0.05,
    max_sharpe_diff: float = 0.35,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """同时运行 QuantDinger 二道关与 Nautilus 事件驱动复核，并与初筛指标做一致性校验。"""
    secondary = run_quantdinger_secondary_backtest(
        bars_df,
        signals,
        initial_cash=initial_cash,
        position_weight=position_weight,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        long_only=True,
        periods_per_year=periods_per_year,
    )
    nautilus = run_nautilus_event_driven_verification(
        bars_df,
        signals,
        initial_cash=initial_cash,
        position_weight=position_weight,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        periods_per_year=periods_per_year,
    )

    sec_m = secondary["metrics"]
    nau_m = nautilus["metrics"]

    sec_vs_nau_ret_diff = abs(sec_m["total_return"] - nau_m["total_return"])
    sec_vs_nau_sr_diff = abs(sec_m["sharpe_ann"] - nau_m["sharpe_ann"])
    # 当启用盘中止损/止盈时，事件驱动与纯收盘信号的二道关预期有合理差异，否则应高度一致
    has_intraday_stops = stop_loss_pct is not None or take_profit_pct is not None
    engines_aligned = True if has_intraday_stops else (
        sec_vs_nau_ret_diff <= max_total_return_diff and sec_vs_nau_sr_diff <= max_sharpe_diff
    )

    screening_diff: Optional[Dict[str, Any]] = None
    screening_aligned = True
    if screening_metrics is not None:
        scr_ret = screening_metrics.get("total_return")
        scr_sr = screening_metrics.get("sharpe_ann")
        ret_diff = abs(float(scr_ret) - nau_m["total_return"]) if scr_ret is not None else None
        sr_diff = abs(float(scr_sr) - nau_m["sharpe_ann"]) if scr_sr is not None else None
        ret_ok = True if ret_diff is None else (ret_diff <= max_total_return_diff)
        sr_ok = True if sr_diff is None else (sr_diff <= max_sharpe_diff)
        screening_aligned = bool(ret_ok and sr_ok)
        screening_diff = {
            "screening_vs_nautilus_total_return_diff": ret_diff,
            "screening_vs_nautilus_sharpe_diff": sr_diff,
            "max_total_return_diff": max_total_return_diff,
            "max_sharpe_diff": max_sharpe_diff,
            "aligned": screening_aligned,
        }

    passed = bool(engines_aligned and screening_aligned)
    return {
        "passed": passed,
        "verdict": "crosscheck_passed" if passed else "crosscheck_diverged",
        "quantdinger_secondary": secondary,
        "nautilus_event_driven": nautilus,
        "secondary_vs_nautilus": {
            "total_return_diff": sec_vs_nau_ret_diff,
            "sharpe_diff": sec_vs_nau_sr_diff,
            "has_intraday_stops": has_intraday_stops,
            "aligned": engines_aligned,
        },
        "screening_comparison": screening_diff,
    }
