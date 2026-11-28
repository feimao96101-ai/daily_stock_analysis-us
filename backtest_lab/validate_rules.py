"""Cross-check dsa_rules.py against the real production analyzer.

For a random sample of (symbol, as-of bar) windows we call
`src.stock_analyzer.analyze_stock(df[:i+1], symbol)` — the exact code the DSA
report uses — and compare its signal_score / trend_status / buy_signal with the
vectorised columns the backtest replays. Any mismatch means the backtest is
testing a different rule than the one DSA actually prints.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from src.stock_analyzer import analyze_stock  # noqa: E402
from dsa_rules import build_rule_columns  # noqa: E402

DATA = ROOT / "data"
WINDOWS = 1200
random.seed(20261127)


def main() -> None:
    symbols = sorted(p.stem for p in DATA.glob("*.csv"))
    random.shuffle(symbols)
    tested: list[dict] = []
    mismatches: list[dict] = []

    for sym in symbols:
        raw = pd.read_csv(DATA / f"{sym}.csv")
        date_col = "Date" if "Date" in raw.columns else "date"
        raw[date_col] = pd.to_datetime(raw[date_col])
        df = raw.rename(columns={date_col: "date"})  # keep as a column: analyze_stock() expects it
        if len(df) < 260:
            continue
        cols = build_rule_columns(df.set_index("date").sort_index())
        n = len(df)
        for _ in range(2):
            i = random.randrange(200, n - 1)
            res = analyze_stock(df.iloc[: i + 1].copy(), sym)
            ours = {"score": int(cols["score"].iloc[i]),
                    "band": str(cols["band"].iloc[i]),
                    "signal": str(cols["buy_signal"].iloc[i])}
            sig = getattr(res.buy_signal, "name", str(res.buy_signal))
            real = {"score": int(res.signal_score),
                    "trend": getattr(res.trend_status, "name", str(res.trend_status)),
                    "signal": sig}
            rec = {"symbol": sym, "bar": i, "ours": ours,
                   "real_score": real["score"], "real_signal": real["signal"],
                   "real_trend": real["trend"]}
            tested.append(rec)
            if ours["score"] != real["score"] or ours["signal"] != real["signal"]:
                mismatches.append(rec)
            if len(tested) >= WINDOWS:
                break
        if len(tested) >= WINDOWS:
            break

    out = {"windows": len(tested),
           "score_exact_matches": sum(1 for t in tested if t["ours"]["score"] == t["real_score"]),
           "signal_exact_matches": sum(1 for t in tested if t["ours"]["signal"] == t["real_signal"]),
           "mismatches": mismatches[:60]}
    path = ROOT / "reports/rule_validation.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"windows tested: {out['windows']}")
    print(f"score exact match: {out['score_exact_matches']}/{out['windows']}")
    print(f"buy_signal exact match: {out['signal_exact_matches']}/{out['windows']}")
    for m in mismatches[:10]:
        print("  mismatch:", m)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
