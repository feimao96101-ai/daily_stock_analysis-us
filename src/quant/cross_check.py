# -*- coding: utf-8 -*-
"""第 1 期双引擎独立复核模块：QuantDinger 风格二道关 + 真实 NautilusTrader 事件驱动复核。

定位（严格对齐《26 项借鉴 vs 我们现有》）：
- VectorBT 保留为快速初筛（screening_only），不得单独放行。
- 二道关（run_quantdinger_secondary_backtest）：独立于 VectorBT 的逐日资金池回测台，
  验证资金约束、交易成本、换手与回撤。
- 事件驱动复核（run_nautilus_event_driven_verification）：强制调用真实安装的
  `nautilus_trader.backtest.engine.BacktestEngine`（Strategy + Venue + Equity +
  MakerTakerFeeModel + OrderFactory），禁止自研循环替代。
  每日拆分为开盘事件 Bar（14:30 UTC）与盘中/收盘事件 Bar（21:00 UTC），确保
  t 日收盘信号严格在 t+1 日开盘以真实 MARKET 单撮合，并在持仓建立后挂出真实
  STOP_MARKET 止损单 / LIMIT 止盈单。
"""

from __future__ import annotations

from decimal import Decimal
import importlib.util
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def is_nautilus_trader_installed() -> bool:
    """如实检测当前 Python 环境是否安装了真实 nautilus_trader 包。"""
    return importlib.util.find_spec("nautilus_trader") is not None


def get_nautilus_trader_version() -> Optional[str]:
    """返回已安装的真实 nautilus_trader 版本号；未安装返回 None。"""
    if not is_nautilus_trader_installed():
        return None
    import nautilus_trader

    return str(getattr(nautilus_trader, "__version__", "unknown"))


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


Tuple_BarArrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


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
            if delta_shares > 0:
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
# 2. 真实 NautilusTrader BacktestEngine 事件驱动撮合复核引擎
# ---------------------------------------------------------------------------

@dataclass
class EventFill:
    bar_index: int
    date: str
    side: str
    order_type: str
    reason: str
    quantity: float
    fill_price: float
    commission: float


def run_nautilus_event_driven_verification(
    bars_df: pd.DataFrame,
    signals: Sequence[int],
    *,
    symbol: str = "SIM",
    initial_cash: float = 100_000.0,
    position_weight: float = 1.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """使用真实 `nautilus_trader.backtest.engine.BacktestEngine` 执行事件驱动复核（仅做多）。

    硬性约束：
    - 必须调用真实安装的 `nautilus_trader`；未安装时直接抛 RuntimeError，绝不使用自研循环替代。
    - 每个交易日构造 2 个真实 Bar 事件（14:30 UTC 开盘 Bar + 21:00 UTC 盘中/收盘 Bar）：
      * t 日收盘（21:00 UTC）读取 signals[t]，挂起次日开盘意图（绝不在当日成交）。
      * t+1 日开盘（14:30 UTC）通过 `OrderFactory.market` 提交真实市价单由 BacktestEngine 撮合。
      * 建仓回调 `on_position_opened` 通过 `OrderFactory.stop_market` / `OrderFactory.limit`
        挂出真实止损单与止盈单，由 BacktestEngine 在盘中 Bar（21:00 UTC）自动按 High/Low 撮合。
    """
    if not is_nautilus_trader_installed():
        raise RuntimeError(
            "真实 nautilus_trader 未安装，无法执行事件驱动复核（请在虚拟环境中安装 nautilus_trader）。"
        )
    if initial_cash <= 0:
        raise ValueError("initial_cash 必须大于 0")
    if not (0.0 < position_weight <= 1.0):
        raise ValueError("position_weight 必须在 (0, 1] 之间")
    if stop_loss_pct is not None and stop_loss_pct <= 0:
        raise ValueError("stop_loss_pct 必须大于 0")
    if take_profit_pct is not None and take_profit_pct <= 0:
        raise ValueError("take_profit_pct 必须大于 0")

    import nautilus_trader
    from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.backtest.models import MakerTakerFeeModel
    from nautilus_trader.config import LoggingConfig, StrategyConfig
    from nautilus_trader.model.currencies import USD
    from nautilus_trader.model.data import Bar, BarSpecification, BarType
    from nautilus_trader.model.enums import (
        AccountType,
        AggregationSource,
        BarAggregation,
        OmsType,
        OrderSide,
        PriceType,
    )
    from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
    from nautilus_trader.model.instruments import Equity
    from nautilus_trader.model.objects import Money, Price, Quantity
    from nautilus_trader.trading.strategy import Strategy

    opens, highs, lows, closes, sig_arr = _validate_ohlc_and_signals(bars_df, signals)
    sig_arr = np.where(sig_arr > 0, 1, 0)
    n = len(closes)

    # 统一将索引规范为 UTC 交易日时间戳，并构造每日开盘(14:30 UTC) + 盘中/收盘(21:00 UTC) 双事件 Bar
    ts_index = pd.DatetimeIndex(pd.to_datetime(bars_df.index))
    if ts_index.tz is None:
        ts_index = ts_index.tz_localize("UTC")
    else:
        ts_index = ts_index.tz_convert("UTC")
    # 去时间部分保留自然日，确保单调递增
    day_stamps = ts_index.normalize()
    for i in range(1, len(day_stamps)):
        if day_stamps[i] <= day_stamps[i - 1]:
            day_stamps = pd.date_range(day_stamps[0], periods=n, freq="B", tz="UTC")
            break
    dates_str = [d.strftime("%Y-%m-%d") for d in day_stamps]

    venue = Venue("XNAS")
    sym = Symbol(symbol.strip().upper() or "SIM")
    inst_id = InstrumentId(sym, venue)
    total_cost_rate = Decimal(str((fee_bps + slippage_bps) / 10_000.0))

    instrument = Equity(
        instrument_id=inst_id,
        raw_symbol=sym,
        currency=USD,
        price_precision=4,
        price_increment=Price.from_str("0.0001"),
        lot_size=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
        maker_fee=total_cost_rate,
        taker_fee=total_cost_rate,
    )
    bar_type = BarType(
        inst_id,
        BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )

    nt_bars: List[Bar] = []
    ts_to_day_idx: Dict[int, int] = {}
    qty_vol = instrument.make_qty(1_000_000)

    for i in range(n):
        o = float(opens[i])
        h = max(float(highs[i]), o, float(closes[i]))
        l = min(float(lows[i]), o, float(closes[i]))
        c = float(closes[i])
        ts_open = int((day_stamps[i] + pd.Timedelta(hours=14, minutes=30)).value)
        ts_close = int((day_stamps[i] + pd.Timedelta(hours=21, minutes=0)).value)
        ts_to_day_idx[ts_open] = i
        ts_to_day_idx[ts_close] = i

        p_o = instrument.make_price(o)
        nt_bars.append(Bar(bar_type, p_o, p_o, p_o, p_o, qty_vol, ts_open, ts_open))
        nt_bars.append(
            Bar(
                bar_type,
                p_o,
                instrument.make_price(h),
                instrument.make_price(l),
                instrument.make_price(c),
                qty_vol,
                ts_close,
                ts_close,
            )
        )

    daily_equity = np.full(n, float(initial_cash), dtype=float)
    cost_rate_f = float(total_cost_rate)

    class _SignalReplayStrategy(Strategy):
        def __init__(self, config: StrategyConfig) -> None:
            super().__init__(config)
            self._bar_seq = 0
            self._pending_action: Optional[str] = None  # "BUY" | "SELL" | None

        def on_start(self) -> None:
            self.subscribe_bars(bar_type)

        def _current_equity(self) -> float:
            acct = self.portfolio.account(venue)
            cash_total = float(acct.balance_total(USD).as_double()) if acct is not None else float(initial_cash)
            pos_net = float(self.portfolio.net_position(inst_id))
            if pos_net != 0.0:
                last_bar = self.cache.bar(bar_type)
                mark_px = float(last_bar.close) if last_bar is not None else 0.0
                return cash_total + pos_net * mark_px
            return cash_total

        def on_bar(self, bar: Bar) -> None:
            day_idx = self._bar_seq // 2
            is_open_bar = (self._bar_seq % 2) == 0

            if is_open_bar:
                net_pos = float(self.portfolio.net_position(inst_id))
                if self._pending_action == "BUY" and net_pos == 0.0:
                    acct = self.portfolio.account(venue)
                    free_cash = float(acct.balance_free(USD).as_double()) if acct is not None else 0.0
                    open_px = float(bar.open)
                    alloc_cash = free_cash * position_weight
                    # 留出极小缓冲防止整数股向下取整后仍触发现金不足拒单
                    raw_shares = int(math.floor(alloc_cash / (open_px * (1.0 + cost_rate_f + 1e-6))))
                    if raw_shares >= 1:
                        order = self.order_factory.market(
                            instrument_id=inst_id,
                            order_side=OrderSide.BUY,
                            quantity=instrument.make_qty(raw_shares),
                        )
                        self.submit_order(order)
                elif self._pending_action == "SELL" and net_pos > 0.0:
                    self.cancel_all_orders(inst_id)
                    self.close_all_positions(inst_id)
                self._pending_action = None
            else:
                # 当日收盘：记录真实逐日盯市净值，并读取 signals[day_idx] 生成次日开盘意图
                if 0 <= day_idx < n:
                    daily_equity[day_idx] = self._current_equity()
                if day_idx < n - 1:
                    want_long = int(sig_arr[day_idx]) == 1
                    net_pos = float(self.portfolio.net_position(inst_id))
                    if want_long and net_pos == 0.0:
                        self._pending_action = "BUY"
                    elif (not want_long) and net_pos > 0.0:
                        self._pending_action = "SELL"

            self._bar_seq += 1

        def on_position_opened(self, event: Any) -> None:
            entry_px = float(event.avg_px_open)
            qty_obj = event.quantity
            if stop_loss_pct is not None:
                sl_px = max(0.0001, entry_px * (1.0 - stop_loss_pct))
                sl_order = self.order_factory.stop_market(
                    instrument_id=inst_id,
                    order_side=OrderSide.SELL,
                    quantity=qty_obj,
                    trigger_price=instrument.make_price(sl_px),
                    reduce_only=True,
                )
                self.submit_order(sl_order)
            if take_profit_pct is not None:
                tp_px = entry_px * (1.0 + take_profit_pct)
                tp_order = self.order_factory.limit(
                    instrument_id=inst_id,
                    order_side=OrderSide.SELL,
                    quantity=qty_obj,
                    price=instrument.make_price(tp_px),
                    reduce_only=True,
                )
                self.submit_order(tp_order)

        def on_position_closed(self, event: Any) -> None:
            self.cancel_all_orders(inst_id)

    engine = BacktestEngine(
        config=BacktestEngineConfig(logging=LoggingConfig(log_level="ERROR"))
    )
    try:
        engine.add_venue(
            venue=venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            base_currency=USD,
            starting_balances=[Money(initial_cash, USD)],
            fee_model=MakerTakerFeeModel(),
            bar_execution=True,
            reject_stop_orders=False,
        )
        engine.add_instrument(instrument)
        engine.add_data(nt_bars)
        engine.add_strategy(_SignalReplayStrategy(StrategyConfig()))
        engine.run()

        fills_df = engine.trader.generate_order_fills_report()
        pos_df = engine.trader.generate_positions_report()
    finally:
        engine.dispose()

    fills_list: List[EventFill] = []
    if fills_df is not None and not fills_df.empty:
        for _, row in fills_df.iterrows():
            ts_last = pd.Timestamp(row["ts_last"])
            ts_ns = int(ts_last.value)
            b_idx = ts_to_day_idx.get(ts_ns, -1)
            if b_idx < 0:
                dt_str = ts_last.strftime("%Y-%m-%d")
                b_idx = dates_str.index(dt_str) if dt_str in dates_str else 0
            else:
                dt_str = dates_str[b_idx]

            otype = str(row.get("type", "MARKET"))
            if otype == "STOP_MARKET":
                reason = "stop_loss"
            elif otype == "LIMIT":
                reason = "take_profit"
            else:
                reason = "signal_open"

            comm_val = 0.0
            raw_comm = row.get("commissions")
            if isinstance(raw_comm, (list, tuple)) and raw_comm:
                first = str(raw_comm[0]).split()[0]
                try:
                    comm_val = float(first)
                except ValueError:
                    comm_val = 0.0
            elif isinstance(raw_comm, str) and raw_comm.strip():
                try:
                    comm_val = float(raw_comm.strip().lstrip("[").split()[0].strip("'\""))
                except ValueError:
                    comm_val = 0.0

            fills_list.append(
                EventFill(
                    bar_index=int(b_idx),
                    date=dt_str,
                    side=str(row.get("side", "")),
                    order_type=otype,
                    reason=reason,
                    quantity=float(row.get("filled_qty", row.get("quantity", 0.0))),
                    fill_price=float(row.get("avg_px", 0.0)),
                    commission=comm_val,
                )
            )

    closed_roundtrips = 0
    win_rate: Optional[float] = None
    if pos_df is not None and not pos_df.empty and "realized_pnl" in pos_df.columns:
        pnl_vals: List[float] = []
        for raw_pnl in pos_df["realized_pnl"]:
            try:
                val = float(str(raw_pnl).split()[0])
                pnl_vals.append(val)
            except (ValueError, IndexError):
                continue
        if pnl_vals:
            closed_roundtrips = len(pnl_vals)
            win_rate = float(np.mean([1.0 if p > 0.0 else 0.0 for p in pnl_vals]))

    metrics = _compute_equity_metrics(daily_equity, periods_per_year=periods_per_year)
    return {
        "engine": "nautilus_trader_backtest_engine",
        "nautilus_trader_installed": True,
        "nautilus_trader_version": str(getattr(nautilus_trader, "__version__", "unknown")),
        "runtime_backend": "nautilus_trader",
        "execution_timing": "t_close_signal_to_t_plus_1_open_with_intraday_sl_tp",
        "initial_cash": float(initial_cash),
        "final_equity": float(daily_equity[-1]),
        "fill_count": len(fills_list),
        "closed_roundtrips": int(closed_roundtrips),
        "roundtrip_win_rate": win_rate,
        "metrics": metrics,
        "fills": [asdict(f) for f in fills_list[:200]],
        "daily_returns": (
            np.diff(daily_equity) / np.where(daily_equity[:-1] == 0.0, 1.0, daily_equity[:-1])
        ).tolist(),
    }


# ---------------------------------------------------------------------------
# 3. 统一交叉复核（初筛 VectorBT vs QuantDinger 二道关 vs 真实 NautilusTrader）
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
    """同时运行 QuantDinger 二道关与真实 NautilusTrader 事件驱动复核，并与初筛指标做一致性校验。"""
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
