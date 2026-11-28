"""Add walk-forward OOS results for the two signal-only strategies (S1, S2).

The parallel runs skipped the threshold sweep for them, so reports/results.json
had no walk_forward block for S1/S2. This recomputes exactly the same folds as
run_backtest.py does for signal_only strategies and merges the result back in.

Run:  python backtest_lab/add_walkforward.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from run_backtest import (STRATEGIES, rule_columns, get_slice, run_config,
                         strat_score_follow, trade_stats, FRICTIONS, folds, THRESH_GRID)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "reports" / "results.json"

TARGETS = ["S1_score60_follow", "S2_score70_follow"]


def main() -> None:
    data = json.loads(RESULTS.read_text())
    symbols = sorted(p.stem for p in (HERE / "data").glob("*.csv"))
    cols_map = {}
    for s in symbols:
        c = rule_columns(s)
        if c is not None:
            cols_map[s] = c
    symbols = list(cols_map)
    print(f"universe: {len(symbols)}", flush=True)

    for name in TARGETS:
        kind = STRATEGIES[name][1]
        is_short = "short" in kind
        maker_factory = strat_score_follow  # S1/S2 are both score-threshold rules
        assert kind == "signal_only", f"{name} is {kind}"
        t0 = time.time()
        wf = []
        for (tr_s, tr_e, te_s, te_e, yr) in folds():
            best_wf, best_stat = None, None
            for (en, ex) in THRESH_GRID:
                c = run_config(maker_factory(en, ex), symbols, cols_map, tr_s, tr_e,
                               None, None, 0, cache_key=f"{name}_th{en}_{ex}", short=is_short)
                st = trade_stats(c["trades"], FRICTIONS["realistic"])
                if st.get("n_trades", 0) < 30:
                    continue
                if best_stat is None or st["expectancy_pct"] > best_stat["expectancy_pct"]:
                    best_wf, best_stat = (en, ex), st
            if best_wf is None:
                wf.append({"test_year": yr, "skipped": "not enough trades in training window"})
                continue
            oos = run_config(maker_factory(*best_wf), symbols, cols_map, te_s, te_e,
                             None, None, 0, cache_key=f"{name}_th{best_wf[0]}_{best_wf[1]}", short=is_short)
            wf.append({"test_year": yr, "config": best_wf,
                       "is": best_stat,
                       "oos_realistic": trade_stats(oos["trades"], FRICTIONS["realistic"]),
                       "oos_pessimistic": trade_stats(oos["trades"], FRICTIONS["pessimistic"])})
            print(f"  {name} {yr}: cfg {best_wf} IS {best_stat['expectancy_pct']:.2f}% "
                  f"OOS {wf[-1]['oos_realistic']['expectancy_pct']:.2f}% "
                  f"(n={wf[-1]['oos_realistic']['n_trades']})", flush=True)
        data[name]["walk_forward"] = wf
        RESULTS.write_text(json.dumps(data))
        print(f"{name}: walk-forward done in {time.time()-t0:.1f}s", flush=True)

    print("merged into", RESULTS, flush=True)


if __name__ == "__main__":
    main()
