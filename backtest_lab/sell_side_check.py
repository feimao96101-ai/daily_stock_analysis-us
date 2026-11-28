"""Does the report's *negative* advice carry information?

DSA 报告里除了买入信号，还有 SELL / STRONG_SELL / WAIT（"不宜做多"、"减仓"）。
这条脚本把每一根 bar 的报告信号都取出来，然后看信号之后 1/3/5/10/20 个交易日
的实际收益（次日开盘成交，含真实成本）。这样能回答：
  - 报告说 BUY 的时候，后面确实涨吗？
  - 报告说 STRONG_SELL 的时候，后面确实跌吗（做空/离场有没有价值）？
  - 信号衰减：信号后第几天开始失效？

Run: ../.venv/bin/python sell_side_check.py
Output: reports/sell_side.json
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from trade_engine import FRICTIONS

HERE = Path(__file__).resolve().parent
RULES_DIR = HERE / "cache"
REPORT_DIR = HERE / "reports"
START, END = "2016-01-01", "2026-11-25"
HORIZONS = [1, 3, 5, 10, 20]
COMMISSION = FRICTIONS["realistic"].commission_pct
SLIPPAGE = FRICTIONS["realistic"].slippage_pct


def load(symbol: str) -> pd.DataFrame | None:
    path = RULES_DIR / f"{symbol}.pkl"
    if not path.exists():
        return None
    with path.open("rb") as fh:
        return pickle.load(fh)


def stats(arr: np.ndarray) -> dict:
    if arr.size == 0:
        return {"n": 0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    se = std / np.sqrt(arr.size) if std > 0 else 0.0
    wins = arr[arr > 0]
    return {
        "n": int(arr.size),
        "mean_pct": mean * 100,
        "median_pct": float(np.median(arr)) * 100,
        "win_rate_pct": float(len(wins) / arr.size * 100),
        "std_pct": std * 100,
        "t_vs_zero": mean / se if se > 0 else 0.0,
    }


def main() -> None:
    symbols = sorted(p.stem for p in RULES_DIR.glob("*.pkl"))
    # pools[signal][horizon] -> list of net returns
    pools: dict[str, dict[int, list[float]]] = {}
    baseline: dict[int, list[float]] = {h: [] for h in HORIZONS}
    regime: dict[str, dict[int, list[float]]] = {
        "2016-2019": {h: [] for h in HORIZONS},
        "2020-2021": {h: [] for h in HORIZONS},
        "2022-2023": {h: [] for h in HORIZONS},
        "2024-2026": {h: [] for h in HORIZONS},
    }
    short_pools: dict[str, dict[int, list[float]]] = {}
    yearly: dict[str, dict[int, list[float]]] = {}
    n_bars = 0

    for sym in symbols:
        cols = load(sym)
        if cols is None:
            continue
        sub = cols.loc[pd.Timestamp(START):pd.Timestamp(END)]
        if len(sub) < 60:
            continue
        n_bars += len(sub)
        open_ = sub["open"].to_numpy(dtype="float64")
        signal = sub["buy_signal"].to_numpy(dtype=str)
        n = len(sub)
        # signal on bar t -> executed at open of t+1, exited at open of t+1+h
        for t in range(n - 1):
            s = signal[t]
            entry = open_[t + 1]
            if not np.isfinite(entry) or entry <= 0:
                continue
            year = sub.index[t].year
            bucket = None
            if year <= 2019:
                bucket = "2016-2019"
            elif year <= 2021:
                bucket = "2020-2021"
            elif year <= 2023:
                bucket = "2022-2023"
            else:
                bucket = "2024-2026"
            pool = pools.setdefault(s, {h: [] for h in HORIZONS})
            short = short_pools.setdefault(s, {h: [] for h in HORIZONS})
            year_pool = yearly.setdefault(str(year), {h: [] for h in HORIZONS})
            for h in HORIZONS:
                j = t + 1 + h
                if j >= n:
                    continue
                exit_ = open_[j]
                if not np.isfinite(exit_) or exit_ <= 0:
                    continue
                gross = exit_ / entry - 1.0
                # buy long: pay commission+slippage on both sides
                net_long = ((exit_ * (1 - SLIPPAGE)) - (entry * (1 + SLIPPAGE)) -
                            COMMISSION * (exit_ + entry)) / entry
                # short: sell at open[t+1] minus slippage, buy back at open[j] plus slippage
                net_short = ((entry * (1 - SLIPPAGE)) - (exit_ * (1 + SLIPPAGE)) -
                             COMMISSION * (entry + exit_)) / entry
                pool[h].append(net_long)
                short[h].append(net_short)
                baseline[h].append(net_long)
                regime[bucket][h].append(net_long)
                year_pool[h].append(net_long)

    out = {"meta": {"symbols": len(symbols), "bars": n_bars,
                    "execution": "signal on close of bar t -> fill at open of t+1",
                    "friction": {"commission_pct": COMMISSION, "slippage_pct": SLIPPAGE},
                    "generated": pd.Timestamp.now().isoformat()}}
    out["baseline_all_bars"] = {h: stats(np.array(baseline[h])) for h in HORIZONS}
    out["by_signal"] = {}
    for s, d in pools.items():
        out["by_signal"][s] = {h: stats(np.array(d[h])) for h in HORIZONS}
    out["by_signal_short"] = {}
    for s, d in short_pools.items():
        out["by_signal_short"][s] = {h: stats(np.array(d[h])) for h in HORIZONS}
    out["by_regime"] = {b: {h: stats(np.array(d[h])) for h in HORIZONS} for b, d in regime.items()}
    out["long_vs_short"] = {
        s: {"long_exp_pct": out["by_signal"][s][5]["mean_pct"],
           "short_exp_pct": out["by_signal_short"][s][5]["mean_pct"]}
        for s in pools if out["by_signal"][s][5].get("n", 0) > 100
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "sell_side.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path} ({n_bars} bars, {len(symbols)} symbols)")
    for s in ["STRONG_BUY", "BUY", "WAIT", "SELL", "STRONG_SELL"]:
        if s in out["by_signal"]:
            r5 = out["by_signal"][s][5]
            sh5 = out["by_signal_short"][s][5]
            print(f"{s:>12}: n={r5['n']:>7}  long 5d {r5['mean_pct']:+.3f}% (t={r5['t_vs_zero']:+.2f})  "
                  f"short 5d {sh5['mean_pct']:+.3f}% (t={sh5['t_vs_zero']:+.2f})  win {r5['win_rate_pct']:.1f}%")
    print("baseline all bars 5d: "
          f"{out['baseline_all_bars'][5]['mean_pct']:+.3f}% (n={out['baseline_all_bars'][5]['n']})")


if __name__ == "__main__":
    main()
