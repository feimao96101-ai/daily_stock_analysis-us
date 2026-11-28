# -*- coding: utf-8 -*-
"""Alpha158 因子引擎自检：与 qlib 的算子实现逐条对比。"""
import sys
sys.path.insert(0, "/Users/feimao/daily_stock_analysis")

import numpy as np
import pandas as pd
from qlib.data import ops

from src.quant.alpha158 import compute_alpha158, FEATURE_NAMES, forward_return_label

df = pd.read_csv("/Users/feimao/daily_stock_analysis/backtest_lab/data/AAPL.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.set_index("Date")
c = df["close"].values
v = df["volume"].values

import time

t = time.time()
f = compute_alpha158(df)
print("shape", f.shape, "time %.2fs" % (time.time() - t))
print("features:", len(FEATURE_NAMES))
print("total NaN:", int(f.isna().sum().sum()), "NaN in last row:", int(f.iloc[-1].isna().sum()))

n = len(c)
sum_pos = sum(max(c[i] - c[i - 1], 0.0) for i in range(n - 5, n))
sum_abs = sum(abs(c[i] - c[i - 1]) for i in range(n - 5, n))
sum_neg = sum(max(c[i - 1] - c[i], 0.0) for i in range(n - 5, n))

checks = {
    "KMID": (c[-1] - df["open"].values[-1]) / df["open"].values[-1],
    "ROC20": c[-21] / c[-1],
    "MA5": c[-5:].mean() / c[-1],
    "STD20": pd.Series(c).rolling(20).std().iloc[-1] / c[-1],
    "RANK5": pd.Series(c).rolling(5).rank(pct=True).iloc[-1],
    "MAX10": df["high"].values[-10:].max() / c[-1],
    "MIN10": df["low"].values[-10:].min() / c[-1],
    "QTLU5": np.percentile(c[-5:], 80) / c[-1],
    "QTLD5": np.percentile(c[-5:], 20) / c[-1],
    "RSV5": (c[-1] - df["low"].values[-5:].min()) / (df["high"].values[-5:].max() - df["low"].values[-5:].min() + 1e-12),
    "BETA5": ops.rolling_slope(c, 5)[-1] / c[-1],
    "BETA60": ops.rolling_slope(c, 60)[-1] / c[-1],
    "RSQR20": ops.rolling_rsquare(c, 20)[-1],
    "RESI20": ops.rolling_resi(c, 20)[-1] / c[-1],
    "RESI60": ops.rolling_resi(c, 60)[-1] / c[-1],
    "IMAX10": (int(np.argmax(df["high"].values[-10:]) + 1)) / 10,
    "IMIN10": (int(np.argmax(-df["low"].values[-10:]) + 1)) / 10,
    "SUMP5": sum_pos / (sum_abs + 1e-12),
    "SUMN5": sum_neg / (sum_abs + 1e-12),
    "SUMD5": (sum_pos - sum_neg) / (sum_abs + 1e-12),
    "CNTP5": np.mean(c[-5:] > c[-6:-1]),
    "VMA5": v[-5:].mean() / (v[-1] + 1e-12),
    "VSTD20": pd.Series(v).rolling(20).std().iloc[-1] / (v[-1] + 1e-12),
    "CORR5": np.corrcoef(c[-5:], np.log(v[-5:] + 1))[0, 1],
}

bad = []
for name, expect in checks.items():
    got = float(f[name].iloc[-1])
    rel = abs(got - expect) / max(1e-9, abs(expect))
    status = "OK" if rel < 1e-6 else "MISMATCH"
    if status == "MISMATCH":
        bad.append((name, got, expect, rel))
    print(f"{name:8s} got={got:>12.6f} expect={expect:>12.6f}  {status}")

print("\nMISMATCHES:", len(bad))
for b in bad:
    print(b)

# 边界：前几行的因子应当存在（min_periods=1）而不是全 NaN
print("\nrow 3 sample:", f.iloc[3][["MA5", "ROC5", "STD5", "SUMP5"]].tolist())
print("row 0 sample:", f.iloc[0][["MA5", "ROC5", "STD5", "SUMP5", "RANK5"]].tolist())
print("label tail:", forward_return_label(df)[-3:].tolist())
