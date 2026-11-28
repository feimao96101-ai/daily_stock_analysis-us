"""Merge the per-strategy checkpoints into reports/results.json and add the
pieces the parallel runs did not finish:

  1. forward returns by DSA decision band (vectorised, with t-stats)
  2. an independent vectorbt replay of exactly the same trade list
  3. portfolio-level (equal-weight, one unit of cash per symbol) equity curves
     for every strategy's default config, all four cost tiers
  4. the backtest-expert five-dimension score for every strategy

Run:  python backtest_lab/finalize_results.py
"""
from __future__ import annotations

import importlib.util
import json
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

from run_backtest import (STRATEGIES, FULL_START, FULL_END, load_symbol, simulate,
                         FRICTIONS, GrossTrade, trade_stats, portfolio_metrics,
                         aggregate_equity, mark_to_market_equity)

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
EXPERT_SCRIPT = Path("/Users/feimao/.strata/data/agent/skills-live/backtest-expert/scripts/evaluate_backtest.py")


def merge_parts() -> dict:
    data: dict = {}
    for p in sorted(REPORTS.glob("part_*.json")):
        d = json.loads(p.read_text())
        data["meta"] = d["meta"]
        for k, v in d.items():
            if k == "meta":
                continue
            if k in data and k not in STRATEGIES:
                continue  # benchmark etc: keep the first
            data[k] = v
    return data


# ---------------- forward returns by DSA decision band ----------------
def band_forward_returns(symbols: list[str]) -> dict:
    out = {}
    panels = []
    for s in symbols:
        path = HERE / "cache" / f"{s}.pkl"
        if not path.exists():
            continue
        df = pickle.loads(path.read_bytes())
        if len(df) > 30:
            panels.append((df["band"].to_numpy(dtype=str), df["open"].to_numpy(dtype="float64")))
    for horizon in (1, 3, 5, 10, 20):
        acc = defaultdict(list)
        for band, o in panels:
            n = len(o)
            entry = o[1:n - horizon] * 1.001
            exit_ = o[1 + horizon:n + 1] * 0.999
            r = (exit_ - entry - 0.0005 * (entry + exit_)) / entry
            for b, arr in pd.Series(r).groupby(pd.Series(band[:n - horizon - 1])):
                acc[str(b)].append(arr.to_numpy())
        out[horizon] = {}
        for band_name, v in acc.items():
            arr = np.concatenate([np.asarray(x) for x in v])
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            se = std / np.sqrt(arr.size) if std > 0 else 0.0
            out[horizon][band_name] = {
                "n": int(arr.size),
                "mean_pct": mean * 100,
                "median_pct": float(np.median(arr)) * 100,
                "win_rate_pct": float((arr > 0).mean() * 100),
                "std_pct": std * 100,
                "t_stat": mean / se if se > 0 else 0.0,
            }
        pooled = np.concatenate([np.asarray(x) for v in acc.values() for x in v])
        out[horizon]["__all_bars__"] = {
            "n": int(pooled.size), "mean_pct": float(pooled.mean()) * 100,
            "median_pct": float(np.median(pooled)) * 100,
            "win_rate_pct": float((pooled > 0).mean() * 100),
            "std_pct": float(pooled.std(ddof=1)) * 100,
            "t_stat": 0.0,
        }
    return out


# ---------------- vectorbt replay of the identical trade list ----------------
def _vbt_one_symbol(args):
    symbol, maker_name, stop, target, hold = args
    maker, kind = STRATEGIES[maker_name]
    path = HERE / "cache" / f"{symbol}.pkl"
    if not path.exists():
        return None
    df = pickle.loads(path.read_bytes())
    sub = df.loc[pd.Timestamp(FULL_START):pd.Timestamp(FULL_END)]
    if len(sub) < 120:
        return None
    entry, exit_sig, ds, dt, dh = maker(sub)
    st = stop if stop is not None else ds
    tg = target if target is not None else dt
    hd = hold if hold is not None else dh
    is_short = kind.endswith("_short")
    trades = simulate(sub, symbol, entry, exit_sig, stop_pct=st, target_pct=tg, max_hold=hd,
                      short=is_short)
    if not trades:
        return None
    pos = {d: i for i, d in enumerate(sub.index)}
    ent = np.zeros(len(sub), dtype=bool)
    exi = np.zeros(len(sub), dtype=bool)
    for t in trades:
        ent[pos[t.entry_date]] = True
        exi[pos[t.exit_date]] = True
    closes = sub["open"].to_numpy(dtype="float64")
    init_cash = 10_000.0  # $10k per symbol so the fixed-fee tiers are meaningful
    per_friction = {}
    dd = sharpe = n_trades = 0.0
    for fname, fr in FRICTIONS.items():
        pf = vbt.Portfolio.from_signals(closes, ent, exi,
                                        direction="shortonly" if is_short else "longonly",
                                        fees=fr.commission_pct, fixed_fees=fr.fixed_fee,
                                        slippage=fr.slippage_pct, init_cash=init_cash, freq="1d")
        per_friction[fname] = float(pf.final_value()) / init_cash
        if fname == "realistic":
            dd = float(pf.max_drawdown()) * 100
            sharpe = float(pf.sharpe_ratio())
            n_trades = int(pf.trades.count())
    return {"symbol": symbol, "n_trades": n_trades, "equity": per_friction,
            "vbt_max_dd_pct": dd, "vbt_sharpe": sharpe}


def vbt_crosscheck(name: str, symbols: list[str]) -> dict:
    kind = STRATEGIES[name][1]
    default = (0.05, 0.10, 10) if kind in ("grid", "grid_short") else (None, None, 0)
    args = [(s, name, *default) for s in symbols]
    chunks = [args[i:i + 20] for i in range(0, len(args), 20)]
    eq_sum = defaultdict(float)
    n_trades = 0
    n_syms = 0
    per_symbol = []
    dds = []
    sharpes = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for chunk in chunks:
            for res in ex.map(_vbt_one_symbol, chunk):
                if res is None:
                    continue
                n_trades += res["n_trades"]
                n_syms += 1
                for f, v in res["equity"].items():
                    eq_sum[f] += v
                per_symbol.append(res["equity"]["realistic"])
                dds.append(res["vbt_max_dd_pct"])
                sharpes.append(res["vbt_sharpe"])
    arr = np.array(per_symbol)
    out = {"n_trades": n_trades, "symbols": n_syms, "frictions": {}}
    for f in FRICTIONS:
        out["frictions"][f] = {"final_equity_multiple": eq_sum[f] / max(n_syms, 1)}
    out["per_symbol_mean_multiple"] = float(arr.mean())
    out["per_symbol_median_multiple"] = float(np.median(arr))
    out["per_symbol_profitable_pct"] = float((arr > 1.0).mean() * 100)
    out["per_symbol_std_pct"] = float(arr.std(ddof=1) * 100)
    out["mean_max_dd_pct"] = float(np.mean(dds))
    out["median_max_dd_pct"] = float(np.median(dds))
    out["mean_sharpe"] = float(np.mean(sharpes))
    return out


# ---------------- portfolio equity for the default config ----------------
def recompute_portfolio(name: str, symbols: list[str]) -> dict:
    maker, kind = STRATEGIES[name]
    kind_is_grid = kind in ("grid", "grid_short")
    cfg = {"stop": 0.05 if kind_is_grid else None,
           "target": 0.10 if kind_is_grid else None,
           "hold": 10 if kind_is_grid else 0}
    series = {f: [] for f in FRICTIONS}
    n_trades = 0
    for s in symbols:
        path = HERE / "cache" / f"{s}.pkl"
        if not path.exists():
            continue
        df = pickle.loads(path.read_bytes())
        sub = df.loc[pd.Timestamp(FULL_START):pd.Timestamp(FULL_END)]
        if len(sub) < 120:
            continue
        entry, exit_sig, ds, dt, dh = maker(sub)
        trades = simulate(sub, s, entry, exit_sig,
                          stop_pct=cfg["stop"] if cfg["stop"] is not None else ds,
                          target_pct=cfg["target"] if cfg["target"] is not None else dt,
                          max_hold=cfg["hold"] if kind_is_grid else dh,
                          short=kind.endswith("_short"))
        if not trades:
            continue
        n_trades += len(trades)
        for f, fr in FRICTIONS.items():
            series[f].append(mark_to_market_equity(sub, trades, fr))
    out = {"n_trades": n_trades}
    for f in FRICTIONS:
        agg = aggregate_equity(series[f])
        out[f] = portfolio_metrics(agg)
    return out


def expert_score(strategy: dict, portfolio: dict) -> dict:
    spec = importlib.util.spec_from_file_location("expert_eval", EXPERT_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    st = strategy["default_config"]["realistic"]
    dd = abs(portfolio["realistic"]["max_drawdown_pct"])
    return mod.evaluate(total_trades=st["n_trades"],
                        win_rate=st["win_rate_pct"],
                        avg_win_pct=st["avg_win_pct"],
                        avg_loss_pct=abs(st["avg_loss_pct"]),
                        max_drawdown_pct=dd,
                        years_tested=11,
                        num_parameters=3,
                        slippage_tested=True)


def main():
    data = merge_parts()
    symbols = sorted(p.stem for p in (HERE / "cache").glob("*.pkl"))
    print(f"merging {len([k for k in data if k in STRATEGIES])} strategies, {len(symbols)} symbols", flush=True)

    data["band_forward_returns"] = band_forward_returns(symbols)
    print("band forward returns done", flush=True)

    for name in STRATEGIES:
        if name not in data:
            continue
        data[name]["portfolio_default"] = recompute_portfolio(name, symbols)
        print(f"{name}: portfolio multiple "
              f"{data[name]['portfolio_default']['realistic']['final_equity_multiple']:.3f} "
              f"cagr {data[name]['portfolio_default']['realistic']['cagr_pct']:.2f}% "
              f"dd {data[name]['portfolio_default']['realistic']['max_drawdown_pct']:.1f}%", flush=True)
        data[name]["vbt_crosscheck"] = vbt_crosscheck(name, symbols)
        print(f"{name}: vbt replay {data[name]['vbt_crosscheck']['n_trades']} trades, "
              f"vbt multiple {data[name]['vbt_crosscheck']['frictions']['realistic']['final_equity_multiple']:.3f}",
              flush=True)
        data[name]["expert_score"] = expert_score(data[name], data[name]["portfolio_default"])

    eqs = []
    bh_stats = []
    for s in symbols:
        b = load_symbol(s)
        if b is None:
            continue
        eqs.append(b["close"] / float(b["open"].iloc[0]))
        bh_stats.append(GrossTrade(s, b.index[0], b.index[0], b.index[-1],
                                   float(b["open"].iloc[0]), float(b["close"].iloc[-1]),
                                   len(b) - 1, "buy_and_hold", np.nan, np.nan))
    agg_bh = aggregate_equity(eqs)
    data["benchmark_buy_and_hold"] = {
        "stats_realistic": trade_stats(bh_stats, FRICTIONS["realistic"]),
        "portfolio": portfolio_metrics(agg_bh),
        "symbol_multiples": sorted(float(b["close"].iloc[-1] / float(b["open"].iloc[0]))
                                   for b in (load_symbol(s) for s in symbols) if b is not None),
    }
    print("benchmark: ", data["benchmark_buy_and_hold"]["portfolio"], flush=True)

    out = REPORTS / "results.json"
    out.write_text(json.dumps(data, indent=2, default=str))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
