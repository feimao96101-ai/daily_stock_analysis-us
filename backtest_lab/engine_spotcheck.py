"""Hand-checked unit tests for the execution assumptions in trade_engine.simulate.

Rules being tested (the ones the report claims):
  1. signal at bar t close  -> filled at bar t+1 open
  2. stop/target checked intraday with that day's high/low
  3. if BOTH stop and target are touched in the same bar -> stop wins (worst case)
  4. a gap through the stop/target fills at the open, not at the level
  5. max_hold expiry exits at the open of the expiry bar
  6. a busy position blocks a new entry until it closes (no pyramiding)
"""
from __future__ import annotations

import math
import pandas as pd
import numpy as np

from trade_engine import simulate, Friction, FRICTIONS


def bars(rows):
    """rows: list of (open, high, low, close)"""
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="D")
    return pd.DataFrame({"open": [r[0] for r in rows], "high": [r[1] for r in rows],
                         "low": [r[2] for r in rows], "close": [r[3] for r in rows],
                         "volume": [1e6] * len(rows), "atr14": [2.0] * len(rows)}, index=idx)


def run(rows, entries, exit_sig, stop, target, hold, short=False):
    return simulate(bars(rows), "TEST", np.array(entries, dtype=bool),
                    np.array(exit_sig, dtype=bool), stop_pct=stop, target_pct=target,
                    max_hold=hold, short=short)


def net(t, f):
    return t.net_return(f)


def main():
    real = FRICTIONS["realistic"]  # 0.05% commission, 0.10% slippage per side
    results = []

    # 1. entry price = open of bar t+1
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 100, 100, 100), (100, 100, 100, 100)]
    t = run(rows, [1, 0, 0, 0], [0, 0, 0, 0], 0.05, 0.10, 10)[0]
    assert t.entry_raw == 100.0 and t.exit_raw == 100.0
    exp = ((100 * 0.999 - 100 * 1.001) - 0.0005 * (100 * 1.001 + 100 * 0.999)) / (100 * 1.001)
    assert abs(net(t, real) - exp) < 1e-9, (net(t, real), exp)
    results.append(f"entry+costs: filled at t+1 open, net {net(t, real)*100:.4f}% (hand-computed {exp*100:.4f}%)")

    # 2. stop hit intraday, level fill
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (98, 99, 94, 96)]
    t = run(rows, [1, 0, 0], [0, 0, 0], 0.05, 0.10, 10)[0]
    assert t.reason == "stop" and t.exit_raw == 95.0
    results.append("stop level fill: low 94 crosses 95 -> filled at 95.0")

    # 3. gap down through the stop -> filled at the open
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (90, 92, 88, 91)]
    t = run(rows, [1, 0, 0], [0, 0, 0], 0.05, 0.10, 10)[0]
    assert t.reason == "stop" and t.exit_raw == 90.0
    results.append("gap through stop: open 90 < stop 95 -> filled at 90.0 (not 95)")

    # 4. both stop and target touched in the same bar -> stop wins
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (97, 111, 94, 105)]
    t = run(rows, [1, 0, 0], [0, 0, 0], 0.05, 0.10, 10)[0]
    assert t.reason == "stop" and t.exit_raw == 95.0
    results.append("same-bar ambiguity: high 111 & low 94 -> pessimistic stop first")

    # 5. max_hold expiry
    rows = [(100, 100, 100, 100)] * 15
    t = run(rows, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0] * 12, 0.05, 0.10, 5)[0]
    assert t.reason == "time" and t.bars_held == 5
    results.append("time exit: max_hold 5 -> exit at open of bar t+1+5")

    # 6. no pyramiding: two signals while a position is open produce one trade
    rows = [(100, 100, 100, 100)] * 12
    trs = run(rows, [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0] * 12, 0.05, 0.10, 4)
    assert len(trs) == 1
    results.append("no pyramiding: second signal while holding is ignored")

    # 7. signal exit (no stop/target)
    rows = [(100, 100, 100, 100)] * 8
    t = run(rows, [1] + [0] * 7, [0, 0, 0, 1, 0, 0, 0, 0], None, None, 0)[0]
    assert t.reason == "signal_exit" and t.bars_held == 2
    results.append("signal exit: first exit bar after entry -> exit at its open")

    # 8. short side mirrors the long side
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 106, 104, 105)]
    t = run(rows, [1, 0, 0], [0, 0, 0], 0.05, 0.10, 10, short=True)[0]
    assert t.direction == -1 and t.reason == "stop" and t.exit_raw == 105.0
    results.append("short stop: high 106 crosses stop 105 -> filled at 105.0")

    print("engine spot check — all 8 assumptions verified")
    for r in results:
        print("  " + r)


if __name__ == "__main__":
    main()
