"""DSA implicit-rule validation: sweep -> control -> yearly -> walk-forward -> vbt cross-check.

Run:  python backtest_lab/run_backtest.py [--symbols AAPL,MSFT] [--strategies S2_ma_align_follow]
Output: backtest_lab/reports/results.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import vectorbt as vbt

from dsa_rules import build_rule_columns
from trade_engine import (FRICTIONS, GrossTrade, aggregate_equity, mark_to_market_equity,
                          portfolio_metrics, simulate, symbol_breakdown, trade_stats)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RULES_DIR = HERE / "cache"
REPORT_DIR = HERE / "reports"

MIN_YEAR = 2016
FULL_START, FULL_END = "2016-01-01", "2026-11-25"
STOP_GRID = [0.02, 0.03, 0.05, 0.07, 0.10]
TARGET_GRID = [0.04, 0.06, 0.08, 0.12, 0.20]
HOLD_GRID = [5, 10, 20]
# For the pure "follow the signal" strategies there is no stop/target in the
# DSA logic itself, so we test whether bolting a stop/target on helps or hurts.
SIGNAL_OVERLAYS = [(None, None, 0), (0.02, 0.04, 5), (0.03, 0.06, 10),
                   (0.05, 0.10, 10), (0.07, 0.15, 20)]
WF_GRID = [(s, t, 10) for s in (0.03, 0.05, 0.07) for t in (0.06, 0.10)]
THRESH_GRID = [(55, 40), (60, 40), (65, 40), (70, 40), (60, 50), (70, 50)]
RNG = np.random.default_rng(20261127)


# ---------------------------------------------------------------- data
def load_symbol(symbol: str) -> pd.DataFrame | None:
    path = DATA_DIR / f"{symbol}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    date_col = "Date" if "Date" in df.columns else "date"
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: "date"}).set_index("date").sort_index()
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    if len(df) < 400:
        return None
    return df


def rule_columns(symbol: str, force: bool = False) -> pd.DataFrame | None:
    RULES_DIR.mkdir(parents=True, exist_ok=True)
    cache = RULES_DIR / f"{symbol}.pkl"
    if cache.exists() and not force:
        with cache.open("rb") as fh:
            return pickle.load(fh)
    df = load_symbol(symbol)
    if df is None:
        return None
    cols = build_rule_columns(df)
    with cache.open("wb") as fh:
        pickle.dump(cols, fh)
    return cols


# ---------------------------------------------------------------- strategies
def strat_score_follow(score_min: int, exit_below: int):
    """DSA composite score in the buy band -> long.  Pure signal, no stops."""
    def make(sub: pd.DataFrame):
        score = sub["score"].to_numpy(dtype="float64")
        status = sub["trend_status"].to_numpy(dtype=str)
        entries = score >= score_min
        exits = (score < exit_below) | (status == "BEAR") | (status == "STRONG_BEAR")
        return entries, exits, None, None, 0
    return make


def strat_pullback(score_min: int, bias_max: float):
    """报告里的'理想买入点': 多头排列 + 价格回踩到 MA5 附近（不追高）。"""
    def make(sub: pd.DataFrame):
        entry = ((sub["score"].to_numpy(dtype="float64") >= score_min)
                & sub["bull_align"].to_numpy(dtype=bool)
                & (sub["bias_ma5"].to_numpy(dtype="float64") <= bias_max))
        exit_sig = ~sub["bull_align"].to_numpy(dtype=bool) | (sub["score"].to_numpy(dtype="float64") < 40)
        return entry, exit_sig, None, None, 0
    return make


def strat_align_follow(require_slope: bool):
    """经典多头排列跟随 (bull_trend.yaml 核心规则)。"""
    def make(sub: pd.DataFrame):
        bull = sub["bull_align"].to_numpy(dtype=bool)
        prev = np.roll(bull, 1)
        prev[0] = False
        entry = bull & ~prev
        if require_slope:
            entry = entry & sub["ma20_slope_up"].to_numpy(dtype=bool)
        return entry, ~bull, None, None, 0
    return make


def strat_vol_breakout():
    def make(sub: pd.DataFrame):
        entry = sub["vol_breakout"].to_numpy(dtype=bool) & sub["bull_align"].to_numpy(dtype=bool)
        return entry, ~sub["bull_align"].to_numpy(dtype=bool), None, None, 0
    return make


def strat_shrink_pullback():
    def make(sub: pd.DataFrame):
        return (sub["shrink_pullback"].to_numpy(dtype=bool),
                ~sub["bull_align"].to_numpy(dtype=bool), None, None, 0)
    return make


def strat_macd_golden():
    def make(sub: pd.DataFrame):
        return (sub["macd_zero_golden"].to_numpy(dtype=bool),
                sub["bear_align"].to_numpy(dtype=bool), None, None, 0)
    return make


def strat_strong_buy():
    def make(sub: pd.DataFrame):
        score = sub["score"].to_numpy(dtype="float64")
        entry = (score >= 80) & sub["bull_align"].to_numpy(dtype=bool)
        exit_sig = ~sub["bull_align"].to_numpy(dtype=bool) | (score < 60)
        return entry, exit_sig, None, None, 0
    return make


def strat_random(base_maker, p_entry: float):
    """Statistical control: random entry days, IDENTICAL exit rule and stops."""
    def make(sub: pd.DataFrame):
        _, exit_sig, ds, dt, dh = base_maker(sub)
        return RNG.random(len(sub)) < p_entry, exit_sig, ds, dt, dh
    return make



def strat_short_bear_align():
    """Short side of the same logic: fresh bear alignment -> short."""
    def make(sub: pd.DataFrame):
        bear = sub["bear_align"].to_numpy(dtype=bool)
        prev = np.roll(bear, 1)
        prev[0] = False
        return bear & ~prev, sub["bull_align"].to_numpy(dtype=bool), None, None, 0
    return make


def strat_short_score():
    """DSA says SELL/AVOID (score < 20, or strong bear) -> short."""
    def make(sub: pd.DataFrame):
        score = sub["score"].to_numpy(dtype="float64")
        entry = score < 20
        exit_sig = (score >= 40) | sub["bull_align"].to_numpy(dtype=bool)
        return entry, exit_sig, None, None, 0
    return make


STRATEGIES = {
    "S1_score60_follow": (strat_score_follow(60, 40), "signal_only"),
    "S2_score70_follow": (strat_score_follow(70, 40), "signal_only"),
    "S3_align_follow": (strat_align_follow(False), "grid"),
    "S4_align_follow_slope": (strat_align_follow(True), "grid"),
    "S5_pullback_ma5": (strat_pullback(60, 2.0), "grid"),
    "S6_vol_breakout": (strat_vol_breakout(), "grid"),
    "S7_shrink_pullback": (strat_shrink_pullback(), "grid"),
    "S8_macd_golden": (strat_macd_golden(), "grid"),
    "S9_strong_buy": (strat_strong_buy(), "grid"),
    "S10_short_bear_align": (strat_short_bear_align(), "grid_short"),
    "S11_short_score20": (strat_short_score(), "grid_short"),
}


def slice_bars(cols: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return cols.loc[pd.Timestamp(start):pd.Timestamp(end)]


MASK_CACHE: dict[tuple, tuple] = {}
SLICE_CACHE: dict[tuple, pd.DataFrame] = {}


def get_slice(cols_map, symbol, start, end) -> pd.DataFrame:
    key = (symbol, start, end)
    if key not in SLICE_CACHE:
        SLICE_CACHE[key] = slice_bars(cols_map[symbol], start, end)
    return SLICE_CACHE[key]


def run_config(maker, symbols, cols_map, start, end, stop, target, hold, cache_key=None,
              short: bool = False) -> dict:
    """Entry/exit masks depend only on the strategy + window, not on the stop/target/hold
    combo, so memoise them: the 75-combo sweep otherwise recomputes them 75 times."""
    trades: list[GrossTrade] = []
    eqs = []
    total_bars = 0
    for s in symbols:
        sub = get_slice(cols_map, s, start, end)
        if len(sub) < 120:
            continue
        total_bars += len(sub)
        key = (cache_key, s, start, end)
        cached = MASK_CACHE.get(key)
        if cached is not None:
            entry, exit_sig, d_stop, d_target, d_hold = cached
        else:
            entry, exit_sig, d_stop, d_target, d_hold = maker(sub)
            MASK_CACHE[key] = (entry, exit_sig, d_stop, d_target, d_hold)
        st = stop if stop is not None else d_stop
        tg = target if target is not None else d_target
        hd = hold if hold is not None else d_hold
        tr = simulate(sub, s, entry, exit_sig, stop_pct=st, target_pct=tg, max_hold=hd, short=short)
        if tr:
            trades.extend(tr)
            eqs.append(mark_to_market_equity(sub, tr, FRICTIONS["realistic"], cash=1.0))
    return {"trades": trades, "equity": aggregate_equity(eqs) if eqs else None,
            "bars": total_bars, "symbols": len(eqs)}


def combo_row(config: dict, stop, target, hold) -> dict:
    trades = config["trades"]
    held = sum(t.bars_held for t in trades)
    row = {"stop": stop, "target": target, "hold": hold, "n_trades": len(trades),
           "exposure_pct": round(100.0 * held / max(config["bars"], 1), 2)}
    for fname, fr in FRICTIONS.items():
        row[fname] = trade_stats(trades, fr)
    row["symbol_breakdown"] = symbol_breakdown(trades, FRICTIONS["realistic"])
    if config["equity"] is not None:
        row["portfolio"] = portfolio_metrics(config["equity"])
    return row


def folds():
    out = []
    for test_year in range(MIN_YEAR + 3, 2027):
        out.append((f"{test_year-3}-01-01", f"{test_year-1}-12-31",
                    f"{test_year}-01-01", "2026-11-25" if test_year == 2026 else f"{test_year}-12-31",
                    test_year))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="")
    ap.add_argument("--strategies", default="")
    ap.add_argument("--out", default=str(REPORT_DIR / "results.json"))
    ap.add_argument("--no-walkforward", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute strategies already in --out")
    args = ap.parse_args()

    symbols = sorted(p.stem for p in DATA_DIR.glob("*.csv"))
    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    cols_map = {}
    t0 = time.time()
    for s in symbols:
        c = rule_columns(s)
        if c is not None:
            cols_map[s] = c
    symbols = list(cols_map)
    print(f"universe: {len(symbols)} symbols, rules computed in {time.time()-t0:.1f}s", flush=True)

    strategies = STRATEGIES
    if args.strategies:
        wanted = {k.strip() for k in args.strategies.split(",")}
        strategies = {k: v for k, v in strategies.items() if k in wanted}

    results = {"meta": {"universe": len(symbols), "start": FULL_START, "end": FULL_END,
                       "frictions": {k: {"commission_pct": v.commission_pct,
                                         "slippage_pct": v.slippage_pct,
                                         "fixed_fee": v.fixed_fee} for k, v in FRICTIONS.items()},
                       "generated": pd.Timestamp.now().isoformat()}}
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        try:
            done = json.loads(out_path.read_text())
            already = [k for k in done if k != "meta"]
            results.update({k: done[k] for k in already})
            print(f"resuming: {len(already)} strategies already computed", flush=True)
        except Exception:
            pass

    def save() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as fh:
            json.dump(results, fh, indent=2, default=str)

    for name, (maker, kind) in strategies.items():
        is_short = kind.endswith("_short")
        if name in results:
            print(f"{name}: already computed, skipping", flush=True)
            continue
        t1 = time.time()
        combos = []
        if kind in ("grid", "grid_short"):
            combos = [(s, t, h) for s in STOP_GRID for t in TARGET_GRID for h in HOLD_GRID]
        else:
            combos = SIGNAL_OVERLAYS

        sweep = []
        for (sp, tp, hd) in combos:
            cfg = run_config(maker, symbols, cols_map, FULL_START, FULL_END, sp, tp, hd, cache_key=name, short=is_short)
            if not cfg["trades"]:
                continue
            sweep.append(combo_row(cfg, sp, tp, hd))
        results[name] = {"kind": kind, "sweep": sweep, "runtime_s": round(time.time() - t1, 1)}

        # --- yearly robustness of the DSA-style default config (5% stop / 10% target / 10d hold)
        default = (0.05, 0.10, 10) if kind in ("grid", "grid_short") else (None, None, 0)
        cfg = run_config(maker, symbols, cols_map, FULL_START, FULL_END, *default, cache_key=name, short=is_short)
        by_year = defaultdict(list)
        for t in cfg["trades"]:
            by_year[t.exit_date.year].append(t)
        results[name]["yearly"] = {str(y): trade_stats(v, FRICTIONS["realistic"])
                                   for y, v in sorted(by_year.items())}
        results[name]["default_config"] = combo_row(cfg, *default)

        # --- statistical control: random entries with the same entry frequency
        entry_rate = float(np.mean([maker(slice_bars(cols_map[s], FULL_START, FULL_END))[0].mean()
                                    for s in symbols]))
        n_expected = len(cfg["trades"])
        best = max((r for r in sweep if r["realistic"].get("n_trades", 0) >= 30),
                   key=lambda r: r["realistic"]["expectancy_pct"], default=None)
        results[name]["best_config"] = best
        results[name]["control"] = None
        if entry_rate > 0:
            ctrl = run_config(strat_random(maker, entry_rate), symbols, cols_map, FULL_START, FULL_END, *default, cache_key=name+"_rand", short=is_short)
            results[name]["control"] = combo_row(ctrl, *default)
            results[name]["control_entry_rate"] = entry_rate

        if not args.no_walkforward and kind in ("grid", "grid_short"):
            wf = []
            for (tr_s, tr_e, te_s, te_e, yr) in folds():
                best_wf, best_stat = None, None
                for (sp, tp, hd) in WF_GRID:
                    c = run_config(maker, symbols, cols_map, tr_s, tr_e, sp, tp, hd, cache_key=name, short=is_short)
                    st = trade_stats(c["trades"], FRICTIONS["realistic"])
                    if st.get("n_trades", 0) < 30:
                        continue
                    if best_stat is None or st["expectancy_pct"] > best_stat["expectancy_pct"]:
                        best_wf, best_stat = (sp, tp, hd), st
                if best_wf is None:
                    wf.append({"test_year": yr, "skipped": "not enough trades in training window"})
                    continue
                oos = run_config(maker, symbols, cols_map, te_s, te_e, *best_wf, cache_key=name, short=is_short)
                wf.append({"test_year": yr, "config": best_wf,
                           "is": best_stat,
                           "oos_realistic": trade_stats(oos["trades"], FRICTIONS["realistic"]),
                           "oos_pessimistic": trade_stats(oos["trades"], FRICTIONS["pessimistic"])})
            results[name]["walk_forward"] = wf
        elif not args.no_walkforward and kind == "signal_only":
            # S1/S2 have no stop/target to tune: the only free parameters are the
            # score thresholds themselves, so walk-forward over those.
            wf = []
            for (tr_s, tr_e, te_s, te_e, yr) in folds():
                best_wf, best_stat = None, None
                for (en, ex) in THRESH_GRID:
                    c = run_config(strat_score_follow(en, ex), symbols, cols_map, tr_s, tr_e,
                                   None, None, 0, cache_key=f"{name}_th{en}_{ex}", short=is_short)
                    st = trade_stats(c["trades"], FRICTIONS["realistic"])
                    if st.get("n_trades", 0) < 30:
                        continue
                    if best_stat is None or st["expectancy_pct"] > best_stat["expectancy_pct"]:
                        best_wf, best_stat = (en, ex), st
                if best_wf is None:
                    wf.append({"test_year": yr, "skipped": "not enough trades in training window"})
                    continue
                oos = run_config(strat_score_follow(*best_wf), symbols, cols_map, te_s, te_e,
                                 None, None, 0, cache_key=f"{name}_th{best_wf[0]}_{best_wf[1]}", short=is_short)
                wf.append({"test_year": yr, "config": best_wf,
                           "is": best_stat,
                           "oos_realistic": trade_stats(oos["trades"], FRICTIONS["realistic"]),
                           "oos_pessimistic": trade_stats(oos["trades"], FRICTIONS["pessimistic"])})
            results[name]["walk_forward"] = wf
        print(f"{name}: {len(sweep)} combos, {len(cfg['trades'])} trades at default, "
              f"best exp {best['realistic']['expectancy_pct']:.2f}% [{best['stop']}/{best['target']}/{best['hold']}], "
              f"runtime {time.time()-t1:.1f}s", flush=True)
        save()


    # --- forward-return by decision band: does the printed band predict anything?
    fwd = {}
    for horizon in (1, 3, 5, 10):
        acc = defaultdict(list)
        for s in symbols:
            sub = cols_map[s]
            band = sub["band"].to_numpy(dtype=str)
            o = sub["open"].to_numpy(dtype="float64")
            n = len(sub)
            for i in range(n - horizon - 1):
                if not np.isfinite(o[i + 1]) or not np.isfinite(o[i + 1 + horizon]):
                    continue
                entry = o[i + 1] * (1 + 0.001)
                exit_ = o[i + 1 + horizon] * (1 - 0.001)
                acc[band[i]].append((exit_ - entry - 0.0005 * (entry + exit_)) / entry)
        fwd[horizon] = {b: {"n": len(v), "mean_pct": float(np.mean(v) * 100),
                            "median_pct": float(np.median(v) * 100),
                            "win_rate_pct": float((np.array(v) > 0).mean() * 100)}
                        for b, v in acc.items()}
    results["band_forward_returns"] = fwd
    # --- equal-weight buy & hold benchmark + vbt cross check for the default configs
    bars_all = {s: load_symbol(s) for s in symbols}
    bh_trades = []
    eqs = []
    for s in symbols:
        b = bars_all[s]
        bh_trades.append(GrossTrade(s, b.index[0], b.index[0], b.index[-1],
                                    float(b["open"].iloc[0]), float(b["close"].iloc[-1]),
                                    len(b) - 1, "buy_and_hold", np.nan, np.nan))
        eqs.append(pd.Series(b["close"] / b["open"].iloc[0], index=b.index))
    results["benchmark_buy_and_hold"] = {
        "stats_realistic": trade_stats(bh_trades, FRICTIONS["realistic"]),
        "portfolio": portfolio_metrics(aggregate_equity(eqs)),
    }

    for name, data in strategies.items():
        maker = STRATEGIES[name][0]
        kind = STRATEGIES[name][1]
        if kind.endswith("_short"):
            continue
        d = (0.05, 0.10, 10) if kind == "grid" else (None, None, 0)
        per_symbol = []
        for s in symbols:
            sub = slice_bars(cols_map[s], FULL_START, FULL_END)
            entry, exit_sig, _, _, _ = maker(sub)
            trs = simulate(sub, s, entry, exit_sig, stop_pct=d[0], target_pct=d[1], max_hold=d[2])
            if trs:
                per_symbol.append((s, sub, trs))
        if not per_symbol:
            continue
        vbt_stats = {}
        for fname, fr in FRICTIONS.items():
            comm, slip, fixed = fr.commission_pct, fr.slippage_pct, fr.fixed_fee
            eqs_v = []
            ntr = 0
            for s, sub, trs in per_symbol:
                ntr += len(trs)
                ent = np.zeros(len(sub), dtype=bool)
                exi = np.zeros(len(sub), dtype=bool)
                pos = {d: i for i, d in enumerate(sub.index)}
                for t in trs:
                    ent[pos[t.entry_date]] = True
                    exi[pos[t.exit_date]] = True
                # execute at the open of the entry/exit bar: feed open prices as 'close'
                pf = vbt.Portfolio.from_signals(sub["open"].to_numpy(), ent, exi, fees=comm,
                                               fixed_fees=fixed, slippage=slip,
                                               init_cash=1.0, freq="1d")
                eqs_v.append(pf.value())
            total = aggregate_equity(eqs_v)
            vbt_stats[fname] = {"n_trades": ntr, **portfolio_metrics(total)}
        results[name]["vbt_crosscheck"] = vbt_stats

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()