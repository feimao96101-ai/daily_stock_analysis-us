"""Unified pessimistic trade-level engine (numpy, per symbol).

One pass per (strategy, stop, target, hold) combo produces *gross* fills;
friction is applied analytically afterwards so the same price path can be
scored under 4 different cost assumptions.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import vectorbt as vbt


@dataclass(frozen=True)
class Friction:
    name: str
    commission_pct: float
    slippage_pct: float
    fixed_fee: float = 0.0  # dollars per order, assumed against a $10k position

    @property
    def fixed_fee_frac(self) -> float:
        """Fixed fee as a fraction of the trade notional."""
        return self.fixed_fee / NOTIONAL if self.fixed_fee else 0.0


NOTIONAL = 10_000.0  # assumed position size per symbol, so "$1/order" means 0.01%

FRICTIONS = {
    "no_cost": Friction("no_cost", 0.0, 0.0, 0.0),
    "realistic": Friction("realistic", 0.0005, 0.0010, 0.0),      # 0.05% + 0.10%
    "pessimistic": Friction("pessimistic", 0.0010, 0.0025, 1.0),  # 0.10% + 0.25% + $1/order
    "extreme": Friction("extreme", 0.0020, 0.0050, 2.0),          # 0.20% + 0.50% + $2/order
}


@dataclass
class GrossTrade:
    symbol: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_raw: float
    exit_raw: float
    bars_held: int
    reason: str
    stop_price: float
    target_price: float
    direction: int = 1  # +1 long, -1 short

    def net_return(self, f: Friction) -> float:
        if self.direction > 0:
            entry = self.entry_raw * (1.0 + f.slippage_pct)
            exit_ = self.exit_raw * (1.0 - f.slippage_pct)
        else:
            entry = self.entry_raw * (1.0 - f.slippage_pct)
            exit_ = self.exit_raw * (1.0 + f.slippage_pct)
        fees = f.commission_pct * (entry + exit_)
        return ((exit_ - entry) * self.direction - fees) / entry - 2.0 * f.fixed_fee_frac


def simulate(bars: pd.DataFrame,
             symbol: str,
             entries: np.ndarray,
             signal_exit: np.ndarray,
             *,
             stop_pct: float | None,
             target_pct: float | None,
             max_hold: int,
             atr_based: bool = False,
             short: bool = False) -> list[GrossTrade]:
    open_ = bars["open"].to_numpy(dtype="float64")
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")
    close = bars["close"].to_numpy(dtype="float64")
    atr = bars["atr14"].to_numpy(dtype="float64")
    dates = bars.index
    n = len(bars)
    d = -1.0 if short else 1.0

    trades: list[GrossTrade] = []
    busy_until = -1
    for e in np.flatnonzero(entries):
        exec_idx = e + 1
        if exec_idx >= n or exec_idx <= busy_until:
            continue
        entry_raw = open_[exec_idx]
        if not np.isfinite(entry_raw) or entry_raw <= 0:
            continue

        stop_price = np.nan
        target_price = np.nan
        if stop_pct is not None:
            a = atr[e] if atr_based else 0.0
            if atr_based and (not np.isfinite(a) or a <= 0):
                a = entry_raw * 0.02
            stop_price = entry_raw - d * stop_pct * a if atr_based else entry_raw * (1.0 - d * stop_pct)
        if target_pct is not None:
            a = atr[e] if atr_based else 0.0
            if atr_based and (not np.isfinite(a) or a <= 0):
                a = entry_raw * 0.02
            target_price = entry_raw + d * target_pct * a if atr_based else entry_raw * (1.0 + d * target_pct)

        exit_idx = None
        exit_raw = None
        reason = None

        if np.isfinite(stop_price) or np.isfinite(target_price):
            horizon = min(exec_idx + max_hold, n - 1)
            if horizon <= exec_idx:
                trades.append(GrossTrade(symbol, dates[e], dates[exec_idx], dates[exec_idx],
                                        entry_raw, close[exec_idx], 0, "open_at_end",
                                        stop_price, target_price, -1 if short else 1))
                busy_until = exec_idx
                continue
            sig_hits = np.flatnonzero(signal_exit[exec_idx + 1:horizon + 1])
            sig_idx = sig_hits[0] + exec_idx + 1 if sig_hits.size else None

            window_low = low[exec_idx:horizon + 1]
            window_high = high[exec_idx:horizon + 1]
            stop_hit = target_hit = None
            bar_stop = window_high if short else window_low
            bar_target = window_low if short else window_high
            if np.isfinite(stop_price) and bar_stop.size:
                hits = np.flatnonzero(bar_stop >= stop_price) if short else np.flatnonzero(bar_stop <= stop_price)
                if hits.size:
                    stop_hit = int(hits[0]) + exec_idx
            if np.isfinite(target_price) and bar_target.size:
                hits = np.flatnonzero(bar_target <= target_price) if short else np.flatnonzero(bar_target >= target_price)
                if hits.size:
                    target_hit = int(hits[0]) + exec_idx

            candidates = [x for x in (stop_hit, target_hit, sig_idx) if x is not None]
            if candidates:
                k = min(candidates)
                exit_idx = k
                if k == stop_hit:
                    reason = "stop"
                    exit_raw = max(stop_price, open_[k]) if short else min(stop_price, open_[k])
                elif k == target_hit:
                    reason = "target"
                    exit_raw = min(target_price, open_[k]) if short else max(target_price, open_[k])
                else:
                    reason = "signal_exit"
                    exit_raw = open_[k]
            else:
                exit_idx = horizon
                exit_raw = open_[exit_idx]
                reason = "time"
        else:
            hits = np.flatnonzero(signal_exit[exec_idx + 1:])
            if hits.size == 0:
                trades.append(GrossTrade(symbol, dates[e], dates[n - 1], dates[n - 1],
                                        entry_raw, close[n - 1], n - 1 - exec_idx,
                                        "open_at_end", np.nan, np.nan))
                busy_until = n - 1
                continue
            k = hits[0] + exec_idx + 1
            exit_idx = k
            exit_raw = open_[k]
            reason = "signal_exit"

        trades.append(GrossTrade(symbol, dates[e], dates[exec_idx], dates[exit_idx],
                                 entry_raw, exit_raw, exit_idx - exec_idx, reason,
                                 stop_price, target_price, -1 if short else 1))
        busy_until = exit_idx
    return trades


def mark_to_market_equity(bars: pd.DataFrame, trades: list[GrossTrade],
                          friction: Friction, cash: float = 1.0) -> pd.Series:
    """Daily mark-to-market equity for ONE symbol: all allocated cash goes into
    the position when a trade opens, comes back (plus/minus PnL) when it closes."""
    comm = friction.commission_pct
    slip = friction.slippage_pct
    fixed_frac = friction.fixed_fee_frac
    dates = bars.index
    close = bars["close"].to_numpy(dtype="float64")
    n = len(bars)
    pos_of_date = {d: i for i, d in enumerate(dates)}
    entry_at = {pos_of_date[t.entry_date]: t for t in trades}
    exit_at = {pos_of_date[t.exit_date]: t for t in trades}
    eq = np.empty(n)
    cur_cash = cash
    pos_notional = 0.0
    entry_fill = np.nan
    cur_dir = 1
    for i in range(n):
        if i in entry_at:
            t = entry_at[i]
            entry_fill = t.entry_raw * (1.0 - slip) if t.direction < 0 else t.entry_raw * (1.0 + slip)
            cur_cash -= (fixed_frac + comm) * cur_cash  # entry-side fee paid out of the cash
            pos_notional = cur_cash
            cur_cash = pos_notional if t.direction < 0 else 0.0
            cur_dir = t.direction
        if i in exit_at:
            t = exit_at[i]
            exit_fill = t.exit_raw * (1.0 + slip) if t.direction < 0 else t.exit_raw * (1.0 - slip)
            value = (pos_notional * (1.0 - exit_fill / entry_fill) if t.direction < 0
                     else pos_notional * (exit_fill / entry_fill))
            cur_cash += value - (fixed_frac + comm) * value  # exit-side fee
            pos_notional = 0.0
            entry_fill = np.nan
            cur_dir = 1
        eq[i] = cur_cash + (pos_notional * close[i] / entry_fill
                            if pos_notional > 0 and cur_dir > 0 and np.isfinite(entry_fill) else 0.0)
    return pd.Series(eq, index=dates)


def aggregate_equity(series: list[pd.Series]) -> pd.Series:
    """Equal-weight portfolio: every symbol gets the same starting cash.

    Symbols listed after the start of the window have no bars before their first
    session; those calendar slots are idle cash (1.0), not NaN — otherwise the
    whole portfolio sum becomes NaN."""
    if not series:
        return pd.Series([1.0])
    calendar = sorted({d for s in series for d in s.index})
    calendar = pd.DatetimeIndex(calendar)
    total = pd.Series(0.0, index=calendar)
    for s in series:
        total += s.reindex(calendar).ffill().fillna(1.0)
    return total


def max_drawdown(equity: pd.Series | np.ndarray) -> float:
    eq = np.asarray(equity, dtype="float64")
    if eq.size == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def portfolio_metrics(equity: pd.Series) -> dict:
    eq = np.asarray(equity, dtype="float64")
    rets = np.diff(eq) / eq[:-1]
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (eq[-1] / eq[0]) ** (1 / years) - 1 if years > 0 else 0.0
    sharpe = (rets.mean() / rets.std(ddof=1) * np.sqrt(252)) if rets.size > 1 and rets.std(ddof=1) > 0 else 0.0
    downside = rets[rets < 0]
    sortino = (rets.mean() / downside.std(ddof=1) * np.sqrt(252)) if downside.size > 1 and downside.std(ddof=1) > 0 else 0.0
    return {
        "final_equity_multiple": float(eq[-1] / eq[0]),
        "cagr_pct": float(cagr * 100),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown_pct": float(max_drawdown(eq) * 100),
        "volatility_ann_pct": float(rets.std(ddof=1) * np.sqrt(252) * 100) if rets.size > 1 else 0.0,
        "worst_day_pct": float(rets.min() * 100) if rets.size else 0.0,
        "best_day_pct": float(rets.max() * 100) if rets.size else 0.0,
        "days_in_market_pct": 0.0,
    }


def trade_stats(trades: list[GrossTrade], friction: Friction) -> dict:
    rets = np.array([t.net_return(friction) for t in trades])
    if rets.size == 0:
        return {"n_trades": 0}
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    mean = float(rets.mean())
    std = float(rets.std(ddof=1)) if rets.size > 1 else 0.0
    se = std / np.sqrt(rets.size) if std > 0 else 0.0
    gross_win = float(wins.sum()) if wins.size else 0.0
    gross_loss = abs(float(losses.sum())) if losses.size else 0.0
    years = 0.0
    if trades:
        years = (max(t.exit_date for t in trades) - min(t.signal_date for t in trades)).days / 365.25
    return {
        "n_trades": int(rets.size),
        "win_rate_pct": float(len(wins) / len(rets) * 100),
        "avg_win_pct": float(wins.mean() * 100) if wins.size else 0.0,
        "avg_loss_pct": float(losses.mean() * 100) if losses.size else 0.0,
        "expectancy_pct": mean * 100,
        "median_pct": float(np.median(rets) * 100),
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else None,
        "std_pct": std * 100,
        "t_stat": mean / se if se > 0 else 0.0,
        "ci95_pct": [ (mean - 1.96 * se) * 100, (mean + 1.96 * se) * 100 ] if se > 0 else [0.0, 0.0],
        "sum_of_trade_returns_pct": float(rets.sum() * 100),
        "avg_bars_held": float(np.mean([t.bars_held for t in trades])),
        "years_covered": years,
        "exit_reasons": {r: int(sum(1 for t in trades if t.reason == r))
                         for r in {t.reason for t in trades}},
    }


def symbol_breakdown(trades: list[GrossTrade], friction: Friction) -> dict:
    """How many individual symbols make money: guards against a few winners
    carrying the aggregate (survivorship / concentration check)."""
    by_symbol: dict[str, list[float]] = defaultdict(list)
    for t in trades:
        by_symbol[t.symbol].append(t.net_return(friction))
    per_symbol_mean = np.array([float(np.mean(v)) for v in by_symbol.values()])
    return {
        "symbols_traded": len(by_symbol),
        "symbols_profitable_pct": float((per_symbol_mean > 0).mean() * 100),
        "median_symbol_expectancy_pct": float(np.median(per_symbol_mean) * 100),
        "p25_symbol_expectancy_pct": float(np.percentile(per_symbol_mean, 25) * 100),
        "p75_symbol_expectancy_pct": float(np.percentile(per_symbol_mean, 75) * 100),
    }


def vbt_equity(bars: pd.DataFrame, entries: np.ndarray, exits: np.ndarray,
               friction: Friction, init_cash: float = 10_000.0) -> vbt.Portfolio:
    return vbt.Portfolio.from_signals(
        close=bars["close"], entries=entries, exits=exits,
        open=bars["open"], high=bars["high"], low=bars["low"],
        fees=friction.commission_pct, fixed_fees=friction.fixed_fee,
        slippage=friction.slippage_pct, init_cash=init_cash,
        pyramiding=False, direction="longonly", freq="1d",
    )
