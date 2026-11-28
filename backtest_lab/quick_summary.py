"""Print a compact summary of whatever has been computed so far in results.json."""
import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/results.json")
if not path.exists():
    print("no results yet")
    raise SystemExit
d = json.loads(path.read_text())
for k, v in d.items():
    if k == "meta" or not isinstance(v, dict):
        continue
    if k == "benchmark_buy_and_hold":
        p = v["portfolio"]
        print(f"[benchmark B&H] CAGR {p['cagr_pct']:.1f}% sharpe {p['sharpe']:.2f} maxDD {p['max_drawdown_pct']:.1f}%")
        continue
    if k == "band_forward_returns":
        for h, bands in v.items():
            parts = ", ".join(f"{b}: n={x['n']} mean={x['mean_pct']:.2f}% win={x['win_rate_pct']:.1f}%"
                              for b, x in sorted(bands.items()))
            print(f"[band fwd {h}d] {parts}")
        continue
    dc = v.get("default_config")
    if not dc:
        print(f"{k}: no trades ({len(v.get('sweep', []))} combos)")
        continue
    r = dc["realistic"]
    sb = dc.get("symbol_breakdown", {})
    ctrl = (v.get("control") or {}).get("realistic", {})
    print(f"{k:24s} n={r['n_trades']:6d} win={r['win_rate_pct']:.1f}% exp={r['expectancy_pct']:5.2f}% "
          f"pf={r['profit_factor'] if r['profit_factor'] is None else round(r['profit_factor'],2)} "
          f"t={r['t_stat']:.1f} expo={dc['exposure_pct']:.1f}% sym_pos={sb.get('symbols_profitable_pct',0):.0f}% "
          f"ctrl_exp={ctrl.get('expectancy_pct', 0):.2f}% best={v['best_config']['stop']}/{v['best_config']['target']}/{v['best_config']['hold']}"
          f" best_exp={v['best_config']['realistic']['expectancy_pct']:.2f}%")
    yrs = v.get("yearly", {})
    pos = sum(1 for y in yrs.values() if y.get("expectancy_pct", 0) > 0)
    print(f"    yearly pos {pos}/{len(yrs)}: " + " ".join(f"{y}:{yrs[y]['expectancy_pct']:.2f}" for y in sorted(yrs)))
    wf = v.get("walk_forward", [])
    if wf:
        ok = [w for w in wf if "config" in w]
        if ok:
            oos = [w["oos_realistic"]["expectancy_pct"] for w in ok]
            iso = [w["is"]["expectancy_pct"] for w in ok]
            print(f"    walk-forward: IS avg {sum(iso)/len(iso):.2f}% OOS avg {sum(oos)/len(oos):.2f}%, "
                  f"{sum(1 for x in oos if x > 0)}/{len(oos)} positive years")
