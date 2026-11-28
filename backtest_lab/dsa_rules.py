"""Exact replication of the deterministic technical rules DSA uses to build a report.

Source of truth:
  - src/stock_analyzer.py  StockTrendAnalyzer (_calculate_mas, _calculate_macd,
    _calculate_rsi/_analyze_trend/_calculate_bias/_analyze_volume/
    _analyze_support_resistance/_generate_signal)
  - src/schemas/decision_scale.py  CANONICAL_DECISION_SCALE
  - strategies/*.yaml             the strategy rule text
Nothing here is optimised or invented: every threshold is copied from the code
that actually runs in production.  Vectorised so it can be replayed over
10 years of daily bars for 500 symbols.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --- constants copied from StockTrendAnalyzer -------------------------------
VOLUME_SHRINK_RATIO = 0.7
VOLUME_HEAVY_RATIO = 1.5
MA_SUPPORT_TOLERANCE = 0.02
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
RSI_SHORT, RSI_MID, RSI_LONG = 6, 12, 24
RSI_OVERBOUGHT, RSI_OVERSOLD = 70, 30
BIAS_THRESHOLD = 5.0            # config default (BIAS_THRESHOLD=5.0)

# canonical score -> action band (src/schemas/decision_scale.py)
def score_band(score: float) -> str:
    if score >= 80:
        return "strong_buy"
    if score >= 60:
        return "buy"
    if score >= 40:
        return "watch"
    if score >= 20:
        return "reduce"
    return "sell"


def wilder_rsi(close: np.ndarray, period: int) -> np.ndarray:
    """TA-Lib style Wilder RSI (plain float arithmetic, warmup = 50)."""
    n = len(close)
    out = np.full(n, 50.0)
    if n <= period:
        return out
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = gain[:period].mean()
    avg_loss = loss[:period].mean()
    for i in range(period, n):
        if i > period:
            avg_gain = (avg_gain * (period - 1) + gain[i - 1]) / period
            avg_loss = (avg_loss * (period - 1) + loss[i - 1]) / period
        if avg_loss == 0:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100.0 - 100.0 / (1.0 + rs)
    # bars with no price movement yet are neutral
    no_move = np.cumsum(np.abs(np.concatenate([[0.0], delta]))) == 0
    out[no_move] = 50.0
    return out


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """df: date-indexed open/high/low/close/volume.  Returns bars + DSA factors."""
    out = df.copy()
    close = out["close"].to_numpy(dtype="float64")
    high = out["high"].to_numpy(dtype="float64")
    low = out["low"].to_numpy(dtype="float64")
    vol = out["volume"].to_numpy(dtype="float64")

    cser = out["close"]
    out["ma5"] = cser.rolling(5).mean()
    out["ma10"] = cser.rolling(10).mean()
    out["ma20"] = cser.rolling(20).mean()
    out["ma60"] = cser.rolling(60).mean()

    ema_fast = cser.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = cser.ewm(span=MACD_SLOW, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=MACD_SIGNAL, adjust=False).mean()
    out["macd_dif"] = dif
    out["macd_dea"] = dea
    out["macd_bar"] = (dif - dea) * 2

    out["rsi6"] = wilder_rsi(close, RSI_SHORT)
    out["rsi12"] = wilder_rsi(close, RSI_MID)
    out["rsi24"] = wilder_rsi(close, RSI_LONG)

    # volume ratio: today / mean of the previous 5 sessions (exactly as
    # df['volume'].iloc[-6:-1].mean() does in the report path)
    vser = out["volume"]
    prev5 = vser.shift(1).rolling(5).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["volume_ratio"] = np.where((prev5.to_numpy() > 0) & np.isfinite(prev5), vol / prev5.to_numpy(), 0.0)

    # ATR(14) — used to size stop/target the way the report's 止损位/目标位 do
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    out["atr14"] = pd.Series(tr, index=out.index).rolling(14).mean()

    out["recent_high20"] = out["high"].rolling(20).max()
    out["recent_low20"] = out["low"].rolling(20).min()
    return out


def classify_trend(bars: pd.DataFrame) -> pd.DataFrame:
    """trend_status + trend_strength exactly as _analyze_trend does."""
    ma5 = bars["ma5"].to_numpy(dtype="float64")
    ma10 = bars["ma10"].to_numpy(dtype="float64")
    ma20 = bars["ma20"].to_numpy(dtype="float64")
    n = len(bars)
    status = np.full(n, "CONSOLIDATION", dtype=object)
    strength = np.full(n, 50.0)

    for i in range(n):
        m5, m10, m20 = ma5[i], ma10[i], ma20[i]
        if not (np.isfinite(m5) and np.isfinite(m10) and np.isfinite(m20)):
            status[i] = "INSUFFICIENT"
            strength[i] = 0.0
            continue
        j = i - 4 if i >= 4 else i
        p5, p10, p20 = ma5[j], ma10[j], ma20[j]
        if m5 > m10 > m20:
            prev_spread = (p5 - p20) / p20 * 100 if p20 > 0 else 0.0
            curr_spread = (m5 - m20) / m20 * 100
            if curr_spread > prev_spread and curr_spread > 5:
                status[i] = "STRONG_BULL"
                strength[i] = 90
            else:
                status[i] = "BULL"
                strength[i] = 75
        elif m5 > m10 and m10 <= m20:
            status[i] = "WEAK_BULL"
            strength[i] = 55
        elif m5 < m10 < m20:
            prev_spread = (p20 - p5) / p5 * 100 if p5 > 0 else 0.0
            curr_spread = (m20 - m5) / m5 * 100
            if curr_spread > prev_spread and curr_spread > 5:
                status[i] = "STRONG_BEAR"
                strength[i] = 10
            else:
                status[i] = "BEAR"
                strength[i] = 25
        elif m5 < m10 and m10 >= m20:
            status[i] = "WEAK_BEAR"
            strength[i] = 40
        else:
            status[i] = "CONSOLIDATION"
            strength[i] = 50
    return pd.DataFrame({"trend_status": status, "trend_strength": strength},
                        index=bars.index)


def composite_score(bars: pd.DataFrame, trend: pd.DataFrame, bias_threshold: float = BIAS_THRESHOLD) -> pd.DataFrame:
    """The exact 100-point technical score from _generate_signal, plus the
    derived buy_signal (which adds the trend gate)."""
    close = bars["close"].to_numpy(dtype="float64")
    ma5 = bars["ma5"].to_numpy(dtype="float64")
    ma10 = bars["ma10"].to_numpy(dtype="float64")
    ma20 = bars["ma20"].to_numpy(dtype="float64")
    dif = bars["macd_dif"].to_numpy(dtype="float64")
    dea = bars["macd_dea"].to_numpy(dtype="float64")
    prev_dif = np.roll(dif, 1)
    prev_dea = np.roll(dea, 1)
    vr = bars["volume_ratio"].to_numpy(dtype="float64")
    rsi12 = bars["rsi12"].to_numpy(dtype="float64")
    status = np.asarray(trend["trend_status"].to_numpy(), dtype=str)
    strength = trend["trend_strength"].to_numpy(dtype="float64")

    # trend (30)
    trend_scores = {"STRONG_BULL": 30, "BULL": 26, "WEAK_BULL": 18,
                    "CONSOLIDATION": 12, "WEAK_BEAR": 8, "BEAR": 4, "STRONG_BEAR": 0}
    score = np.array([trend_scores.get(s, 12) for s in status], dtype=float)

    # bias vs MA5 (20)
    bias = np.where(ma5 > 0, (close - ma5) / ma5 * 100.0, 0.0)
    is_strong_trend = (status == "STRONG_BULL") & (strength >= 70)
    eff = np.where(is_strong_trend, bias_threshold * 1.5, bias_threshold)
    bias_score = np.zeros(len(close))
    for i in range(len(close)):
        b = bias[i]
        if b < 0:
            if b > -3:
                bias_score[i] = 20
            elif b > -5:
                bias_score[i] = 16
            else:
                bias_score[i] = 8
        elif b < 2:
            bias_score[i] = 18
        elif b < bias_threshold:
            bias_score[i] = 14
        elif b > eff[i]:
            bias_score[i] = 4
        elif b > bias_threshold and is_strong_trend[i]:
            bias_score[i] = 10
        else:
            bias_score[i] = 4

    # volume (15)
    price_up = np.concatenate([[False], close[1:] > close[:-1]])
    vol_score = np.full(len(close), 10)
    heavy = vr >= VOLUME_HEAVY_RATIO
    shrink = vr <= VOLUME_SHRINK_RATIO
    vol_score[heavy] = np.where(price_up[heavy], 12, 0)
    vol_score[shrink] = np.where(price_up[shrink], 6, 15)

    # support (10)
    sup = np.zeros(len(close))
    sup += np.where((ma5 > 0) & (np.abs(close - ma5) / np.maximum(ma5, 1e-9) <= MA_SUPPORT_TOLERANCE)
                    & (close >= ma5), 5, 0)
    sup += np.where((ma10 > 0) & (np.abs(close - ma10) / np.maximum(ma10, 1e-9) <= MA_SUPPORT_TOLERANCE)
                    & (close >= ma10), 5, 0)

    # MACD (15)
    # MACD (15) -- exact if/elif chain order from _analyze_macd
    prev_bar = prev_dif - prev_dea
    cur_bar = dif - dea
    golden = (prev_bar <= 0) & (cur_bar > 0)
    death = (prev_bar >= 0) & (cur_bar < 0)
    zero_up = (prev_dif <= 0) & (dif > 0)
    zero_down = (prev_dif >= 0) & (dif < 0)
    macd_score = np.zeros(len(close))
    c1 = golden & (dif > 0)
    c2 = ~c1 & zero_up
    c3 = ~c1 & ~c2 & golden
    c4 = ~c1 & ~c2 & ~c3 & death
    c5 = ~c1 & ~c2 & ~c3 & ~c4 & zero_down
    c6 = ~c1 & ~c2 & ~c3 & ~c4 & ~c5 & (dif > 0) & (dea > 0)
    c7 = ~c1 & ~c2 & ~c3 & ~c4 & ~c5 & ~c6 & (dif < 0) & (dea < 0)
    c8 = ~c1 & ~c2 & ~c3 & ~c4 & ~c5 & ~c6 & ~c7
    macd_score[c1] = 15
    macd_score[c2] = 10
    macd_score[c3] = 12
    macd_score[c4] = 0
    macd_score[c5] = 0
    macd_score[c6] = 8
    macd_score[c7] = 2
    macd_score[c8] = 8

    # RSI(12) (10)
    rsi_score = np.zeros(len(close))
    rsi_score[rsi12 > RSI_OVERBOUGHT] = 0
    rsi_score[(rsi12 > 60) & (rsi12 <= RSI_OVERBOUGHT)] = 8
    rsi_score[(rsi12 >= 40) & (rsi12 <= 60)] = 5
    rsi_score[(rsi12 > RSI_OVERSOLD) & (rsi12 < 40)] = 3
    rsi_score[rsi12 <= RSI_OVERSOLD] = 10

    total = score + bias_score + vol_score + sup + macd_score + rsi_score

    # buy_signal with the trend gate from _generate_signal
    band = np.array([score_band(s) for s in total], dtype=object)
    buy_signal = np.full(len(close), "WAIT", dtype=object)
    for i in range(len(close)):
        b = band[i]
        st = status[i]
        if b == "strong_buy" and st in ("STRONG_BULL", "BULL"):
            buy_signal[i] = "STRONG_BUY"
        elif b in ("strong_buy", "buy") and st in ("STRONG_BULL", "BULL", "WEAK_BULL"):
            buy_signal[i] = "BUY"
        elif b in ("strong_buy", "buy") and st in ("CONSOLIDATION", "WEAK_BEAR"):
            buy_signal[i] = "WAIT"
        elif b == "watch":
            buy_signal[i] = "WAIT"
        elif b == "sell" or st in ("BEAR", "STRONG_BEAR"):
            buy_signal[i] = "STRONG_SELL"
        else:
            buy_signal[i] = "SELL"

    return pd.DataFrame({
        "score": total,
        "band": band,
        "bias_ma5": bias,
        "volume_status_score": vol_score,
        "buy_signal": buy_signal,
    }, index=bars.index)


def build_rule_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Full DSA factor panel: indicators + trend + score + the codified entry
    conditions the report implies."""
    bars = compute_indicators(df)
    trend = classify_trend(bars)
    sc = composite_score(bars, trend)
    out = bars.join(trend).join(sc)

    bull_align = (out["ma5"] > out["ma10"]) & (out["ma10"] > out["ma20"])
    out["bull_align"] = bull_align
    out["bear_align"] = (out["ma5"] < out["ma10"]) & (out["ma10"] < out["ma20"])
    out["ma20_slope_up"] = out["ma20"] > out["ma20"].shift(5)
    out["near_ma5"] = (np.abs(out["close"] - out["ma5"]) / out["ma5"] <= MA_SUPPORT_TOLERANCE) & (out["close"] >= out["ma5"])
    out["macd_zero_golden"] = (out["macd_dif"] > out["macd_dea"]) & (out["macd_dif"] > 0) & \
                             (out["macd_dif"].shift(1) <= out["macd_dea"].shift(1)) & (out["macd_dif"].shift(1) <= 0)
    out["vol_breakout"] = (out["close"] > out["recent_high20"].shift(1)) & (out["volume_ratio"] >= VOLUME_HEAVY_RATIO)
    out["shrink_pullback"] = bull_align & (out["close"] < out["close"].shift(1)) & (out["volume_ratio"] <= VOLUME_SHRINK_RATIO)
    return out
