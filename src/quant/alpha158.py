# -*- coding: utf-8 -*-
"""
Alpha158 因子引擎（与 Qlib `qlib.contrib.data.handler.Alpha158` 同口径）。

为什么要手写而不是直接调 qlib 的数据管线：
1. qlib 的 Alpha158 需要 dump_bin 数据集（.qlib 目录）才能用 `qlib.data.D.features()`，
   而 DSA 的数据来源是 data_provider/yfinance，没有 qlib 数据集。
2. 因子的定义本身是纯表达式（Ref/Mean/Std/Corr/Slope/...），可以直接用 numpy 复现，
   这样运行时不依赖 qlib 的存储/缓存层，也方便单元测试。

表达式与默认窗口取自 qlib 0.9.7 的 `Alpha158DL.get_feature_config()`，
共 158 个因子：9 个 K 线 + 4 个价格 + 29 个滚动算子 x 5 个窗口(5/10/20/30/60)。

口径说明（写进前端 tooltip，也写进 README）：
- 所有滚动算子 min_periods=1，即前 59 个交易日仍有值（窗口不满时按实际长度计算），
  与 qlib 一致；因此最新一根 K 线一定有完整因子向量，只要历史 >= 60 根。
- VWAP：qlib 用 $amount/$volume。美股 yfinance 没有成交额字段，这里用
  20 日 volume-weighted close 作为 VWAP，字段名仍叫 VWAP0。
- Std 用样本标准差(ddof=1)，与 pandas/qlib 一致。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROLLING_WINDOWS = (5, 10, 20, 30, 60)
VWAP_WINDOW = 20

EPS = 1e-12


# ---------------------------------------------------------------------------
# 表达式定义（与 qlib Alpha158DL.get_feature_config 逐条对应）
# ---------------------------------------------------------------------------

def _kbar_exprs() -> Tuple[List[str], List[str]]:
    fields = [
        "($close-$open)/$open",
        "($high-$low)/$open",
        "($close-$open)/($high-$low+1e-12)",
        "($high-Greater($open, $close))/$open",
        "($high-Greater($open, $close))/($high-$low+1e-12)",
        "(Less($open, $close)-$low)/$open",
        "(Less($open, $close)-$low)/($high-$low+1e-12)",
        "(2*$close-$high-$low)/$open",
        "(2*$close-$high-$low)/($high-$low+1e-12)",
    ]
    names = ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"]
    return fields, names


def _price_exprs() -> Tuple[List[str], List[str]]:
    fields, names = [], []
    for field in ("open", "high", "low", "vwap"):
        fields.append(f"${field}/$close")
        names.append(f"{field.upper()}0")
    return fields, names


def _rolling_exprs() -> Tuple[List[str], List[str]]:
    fields: List[str] = []
    names: List[str] = []
    for d in ROLLING_WINDOWS:
        fields += [f"Ref($close, {d})/$close", f"Mean($close, {d})/$close", f"Std($close, {d})/$close"]
        names += [f"ROC{d}", f"MA{d}", f"STD{d}"]
        fields += [f"Slope($close, {d})/$close", f"Rsquare($close, {d})", f"Resi($close, {d})/$close"]
        names += [f"BETA{d}", f"RSQR{d}", f"RESI{d}"]
        fields += [f"Max($high, {d})/$close", f"Min($low, {d})/$close"]
        names += [f"MAX{d}", f"MIN{d}"]
        fields += [f"Quantile($close, {d}, 0.8)/$close", f"Quantile($close, {d}, 0.2)/$close", f"Rank($close, {d})"]
        names += [f"QTLU{d}", f"QTLD{d}", f"RANK{d}"]
        fields += [f"($close-Min($low, {d}))/(Max($high, {d})-Min($low, {d})+1e-12)"]
        names += [f"RSV{d}"]
        fields += [f"IdxMax($high, {d})/{d}", f"IdxMin($low, {d})/{d}", f"(IdxMax($high, {d})-IdxMin($low, {d}))/{d}"]
        names += [f"IMAX{d}", f"IMIN{d}", f"IMXD{d}"]
        fields += [f"Corr($close, Log($volume+1), {d})", f"Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), {d})"]
        names += [f"CORR{d}", f"CORD{d}"]
        fields += [f"Mean($close>Ref($close, 1), {d})", f"Mean($close<Ref($close, 1), {d})"]
        names += [f"CNTP{d}", f"CNTN{d}"]
        fields += [f"Mean($close>Ref($close, 1), {d})-Mean($close<Ref($close, 1), {d})"]
        names += [f"CNTD{d}"]
        fields += [
            f"Sum(Greater($close-Ref($close, 1), 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)",
            f"Sum(Greater(Ref($close, 1)-$close, 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)",
            f"(Sum(Greater($close-Ref($close, 1), 0), {d})-Sum(Greater(Ref($close, 1)-$close, 0), {d}))"
            f"/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)",
        ]
        names += [f"SUMP{d}", f"SUMN{d}", f"SUMD{d}"]
        fields += [f"Mean($volume, {d})/($volume+1e-12)", f"Std($volume, {d})/($volume+1e-12)"]
        names += [f"VMA{d}", f"VSTD{d}"]
        fields += [
            f"Std(Abs($close/Ref($close, 1)-1)*$volume, {d})/(Mean(Abs($close/Ref($close, 1)-1)*$volume, {d})+1e-12)"
        ]
        names += [f"WVMA{d}"]
        fields += [
            f"Sum(Greater($volume-Ref($volume, 1), 0), {d})/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)",
            f"Sum(Greater(Ref($volume, 1)-$volume, 0), {d})/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)",
            f"(Sum(Greater($volume-Ref($volume, 1), 0), {d})-Sum(Greater(Ref($volume, 1)-$volume, 0), {d}))"
            f"/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)",
        ]
        names += [f"VSUMP{d}", f"VSUMN{d}", f"VSUMD{d}"]
    return fields, names


def alpha158_feature_config() -> Tuple[List[str], List[str]]:
    """Return (expressions, names) of the 158 Alpha158 factors."""
    fields: List[str] = []
    names: List[str] = []
    for part in (_kbar_exprs(), _price_exprs(), _rolling_exprs()):
        fields += part[0]
        names += part[1]
    return fields, names


FEATURE_EXPRS, FEATURE_NAMES = alpha158_feature_config()

# 因子分类（用于前端分组展示 + 可解释的子分数）
CATEGORY_OF = {}
for _name in FEATURE_NAMES:
    key = _name
    if key.startswith("KMID") or key.startswith("KLEN") or key.startswith("KUP") or key.startswith("KLOW") or key.startswith("KSFT"):
        cat = "kbar"
    elif key in ("OPEN0", "HIGH0", "LOW0", "VWAP0"):
        cat = "price"
    elif key.startswith(("ROC", "MA", "BETA", "RSQR", "RESI", "RANK", "RSV", "IMAX", "IMIN", "IMXD", "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD", "QTLU", "QTLD", "MAX", "MIN")):
        cat = "trend"
    elif key.startswith(("STD", "VSTD", "WVMA")):
        cat = "volatility"
    elif key.startswith(("VMA", "VSUMP", "VSUMN", "VSUMD", "CORR", "CORD")):
        cat = "volume"
    else:
        cat = "other"
    CATEGORY_OF[key] = cat

CATEGORY_LABELS = {
    "kbar": "K线形态",
    "price": "价格位置",
    "trend": "趋势/动量",
    "volume": "量能",
    "volatility": "波动率",
    "other": "其他",
}


# ---------------------------------------------------------------------------
# 算子实现（min_periods=1，与 qlib Rolling 一致）
# ---------------------------------------------------------------------------

def _ref(x: np.ndarray, d: int) -> np.ndarray:
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if d > 0:
        if d < n:
            out[d:] = x[: n - d]
    elif d < 0:
        if -d < n:
            out[: n + d] = x[-d:]
    else:
        out[:] = x
    return out


def _win_len(n: int, w: int) -> np.ndarray:
    i = np.arange(n)
    return np.minimum(i + 1, w)


def _valid_count(x: np.ndarray, w: int) -> np.ndarray:
    """Number of non-NaN values inside the trailing window (pandas rolling semantics)."""
    ok = (~np.isnan(x)).astype(np.float64)
    cs = np.cumsum(ok)
    out = cs.copy()
    out[w:] -= cs[:-w]
    return out


def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    """Rolling sum, NaN 被跳过（等价于 pandas rolling().sum()）。"""
    cs = np.cumsum(np.nan_to_num(x, nan=0.0))
    out = cs.copy()
    out[w:] -= cs[:-w]
    return out


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    k = _valid_count(x, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = _roll_sum(x, w) / k
    out[k == 0] = np.nan
    return out


def _roll_var(x: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    k = _valid_count(x, w)
    s = _roll_sum(x, w)
    s2 = _roll_sum(x * x, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (s2 - s * s / k) / (k - 1.0)
    var[k < 2] = np.nan
    return np.maximum(var, 0.0)


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    return np.sqrt(_roll_var(x, w))


def _roll_max(x: np.ndarray, w: int) -> np.ndarray:
    if np.isnan(x).any():
        return pd.Series(x).rolling(w, min_periods=1).max().to_numpy()
    n = x.shape[0]
    out = np.empty(n)
    # full windows via sliding view
    from numpy.lib.stride_tricks import sliding_window_view

    if n >= w:
        out[w - 1:] = sliding_window_view(x, w).max(axis=1)
    # partial windows
    run = -np.inf
    for i in range(min(n, w - 1)):
        run = max(run, x[i])
        out[i] = run
    return out


def _roll_min(x: np.ndarray, w: int) -> np.ndarray:
    if np.isnan(x).any():
        return pd.Series(x).rolling(w, min_periods=1).min().to_numpy()
    return -_roll_max(-x, w)


def _roll_quantile(x: np.ndarray, w: int, q: float) -> np.ndarray:
    if np.isnan(x).any():
        return pd.Series(x).rolling(w, min_periods=1).quantile(q).to_numpy()
    from numpy.lib.stride_tricks import sliding_window_view

    n = x.shape[0]
    out = np.empty(n)
    if n >= w:
        out[w - 1:] = np.percentile(sliding_window_view(x, w), q * 100.0, axis=1)
    for i in range(min(n, w - 1)):
        out[i] = np.percentile(x[: i + 1], q * 100.0)
    return out


def _roll_rank(x: np.ndarray, w: int) -> np.ndarray:
    """pct rank of the last value inside the trailing window (ties averaged)."""
    if np.isnan(x).any():
        return pd.Series(x).rolling(w, min_periods=1).rank(pct=True).to_numpy()
    from numpy.lib.stride_tricks import sliding_window_view

    n = x.shape[0]
    out = np.empty(n)
    if n >= w:
        win = sliding_window_view(x, w)
        last = win[:, -1][:, None]
        less = (win < last).sum(axis=1)
        equal = (win == last).sum(axis=1)
        out[w - 1:] = (less + (equal + 1.0) / 2.0) / w   # pandas rank(pct=True): 并列取平均名次
    for i in range(min(n, w - 1)):
        win = x[: i + 1]
        last = x[i]
        less = int(np.sum(win < last))
        equal = int(np.sum(win == last))
        out[i] = (less + (equal + 1.0) / 2.0) / (i + 1)
    return out


def _roll_idxmax(x: np.ndarray, w: int) -> np.ndarray:
    """1-based position of the window maximum, counted from the window start
    (qlib: rolling(...).apply(lambda v: v.argmax() + 1)). Larger = more recent high."""
    if np.isnan(x).any():
        return pd.Series(x).rolling(w, min_periods=1).apply(lambda v: int(np.argmax(v) + 1)).to_numpy()
    from numpy.lib.stride_tricks import sliding_window_view

    n = x.shape[0]
    out = np.empty(n)
    if n >= w:
        out[w - 1:] = sliding_window_view(x, w).argmax(axis=1) + 1
    run_max = -np.inf
    run_pos = 1
    for i in range(min(n, w - 1)):
        if x[i] > run_max:
            run_max = x[i]
            run_pos = i + 1
        out[i] = run_pos
    return out


def _roll_idxmin(x: np.ndarray, w: int) -> np.ndarray:
    return _roll_idxmax(-x, w)


def _roll_slope(y: np.ndarray, w: int) -> np.ndarray:
    """Slope of y vs position 1..k inside the trailing window (NaN 跳过)."""
    n = y.shape[0]
    idx = np.arange(1, n + 1, dtype=np.float64)
    m = (~np.isnan(y)).astype(np.float64)
    yc = np.nan_to_num(y, nan=0.0)
    N = _roll_sum(m, w)
    sp = _roll_sum(idx * m, w)
    sp2 = _roll_sum(idx * idx * m, w)
    sy = _roll_sum(yc, w)
    spy = _roll_sum(idx * yc, w)
    den = N * sp2 - sp * sp
    out = np.full(n, np.nan)
    good = (N >= 2) & (den > 0)
    out[good] = (N[good] * spy[good] - sp[good] * sy[good]) / den[good]
    return out


def _roll_rsquare(y: np.ndarray, w: int) -> np.ndarray:
    n = y.shape[0]
    idx = np.arange(1, n + 1, dtype=np.float64)
    m = (~np.isnan(y)).astype(np.float64)
    yc = np.nan_to_num(y, nan=0.0)
    N = _roll_sum(m, w)
    sp = _roll_sum(idx * m, w)
    sp2 = _roll_sum(idx * idx * m, w)
    sy = _roll_sum(yc, w)
    s2y = _roll_sum(yc * yc, w)
    spy = _roll_sum(idx * yc, w)
    num = N * spy - sp * sy
    denx = N * sp2 - sp * sp
    deny = N * s2y - sy * sy
    out = np.full(n, np.nan)
    good = (N >= 2) & (denx > 0) & (deny > 0)
    out[good] = (num[good] * num[good]) / (denx[good] * deny[good])
    out[np.isclose(deny, 0.0, atol=2e-5)] = np.nan  # qlib: 窗口内价格几乎不变时置 NaN
    return out


def _roll_resi(y: np.ndarray, w: int) -> np.ndarray:
    """Residual of the last bar against the fitted line at the end of the window."""
    n = y.shape[0]
    k = _valid_count(y, w)
    slope = _roll_slope(y, w)
    mean_y = _roll_mean(y, w)
    out = y - mean_y - slope * (k - 1.0) / 2.0
    out[k < 2] = np.nan
    return out


def _roll_corr(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    m = (~(np.isnan(x) | np.isnan(y))).astype(np.float64)
    xc = np.nan_to_num(x, nan=0.0)
    yc = np.nan_to_num(y, nan=0.0)
    N = _roll_sum(m, w)
    sx = _roll_sum(xc, w)
    sy = _roll_sum(yc, w)
    sxy = _roll_sum(xc * yc, w)
    sxx = _roll_sum(xc * xc, w)
    syy = _roll_sum(yc * yc, w)
    num = N * sxy - sx * sy
    denx = N * sxx - sx * sx
    deny = N * syy - sy * sy
    out = np.full(n, np.nan)
    good = (N >= 2) & (denx > 0) & (deny > 0)
    out[good] = num[good] / np.sqrt(denx[good] * deny[good])
    return out


def _greater(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(a, b)


def _less(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.minimum(a, b)


# ---------------------------------------------------------------------------
# 表达式求值
# ---------------------------------------------------------------------------

_OPS = {
    "Ref": _ref,
    "Mean": _roll_mean,
    "Std": _roll_std,
    "Sum": _roll_sum,
    "Max": _roll_max,
    "Min": _roll_min,
    "Quantile": _roll_quantile,
    "Rank": _roll_rank,
    "IdxMax": _roll_idxmax,
    "IdxMin": _roll_idxmin,
    "Corr": _roll_corr,
    "Slope": _roll_slope,
    "Rsquare": _roll_rsquare,
    "Resi": _roll_resi,
    "Greater": _greater,
    "Less": _less,
    "Abs": np.abs,
    "Log": np.log,
}


def _to_python_expr(expr: str) -> str:
    out = expr
    for field in ("close", "open", "high", "low", "volume", "vwap"):
        out = out.replace(f"${field}", f"__{field}")
    return out


def eval_expr(expr: str, series: Dict[str, np.ndarray]) -> np.ndarray:
    ns = dict(_OPS)
    ns.update({f"__{k}": v for k, v in series.items()})
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.asarray(eval(_to_python_expr(expr), {"__builtins__": {}}, ns), dtype=np.float64)
    # 除零产生的 inf 一律变成 NaN，后面按缺失处理
    out[np.isinf(out)] = np.nan
    return out


def bars_to_series(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Normalise a DataFrame of OHLCV into the arrays Alpha158 needs."""
    df = df.copy()
    cols = {c.lower(): c for c in df.columns}
    need = ("open", "high", "low", "close", "volume")
    for col in need:
        if col not in cols:
            raise ValueError(f"缺少字段 {col}（列: {list(df.columns)}）")

    def arr(col: str) -> np.ndarray:
        return np.asarray(df[cols[col]].values, dtype=np.float64)

    close = arr("close")
    volume = arr("volume")
    # qlib 的 VWAP = amount/volume；美股无 amount，用 20 日成交量加权收盘价代替
    vwap = _roll_mean(close * volume, VWAP_WINDOW) / np.maximum(_roll_mean(volume, VWAP_WINDOW), EPS)
    return {
        "open": arr("open"),
        "high": arr("high"),
        "low": arr("low"),
        "close": close,
        "volume": volume,
        "vwap": vwap,
    }


def compute_alpha158(df: pd.DataFrame, min_bars: int = 61) -> pd.DataFrame:
    """
    计算 Alpha158 因子矩阵。

    Args:
        df: 按日期升序的 OHLCV DataFrame（列名大小写不敏感）。
        min_bars: 至少需要多少根 K 线；不足则返回空 DataFrame。

    Returns:
        DataFrame(index = 与输入一致的日期/索引, columns = 158 个因子名)。
    """
    if df is None or len(df) < min_bars:
        return pd.DataFrame()
    series = bars_to_series(df)
    data = {name: eval_expr(expr, series) for name, expr in zip(FEATURE_NAMES, FEATURE_EXPRS)}
    return pd.DataFrame(data, index=df.index)


def latest_row(df: pd.DataFrame) -> Dict[str, float]:
    feats = compute_alpha158(df)
    if feats.empty:
        return {}
    row = feats.iloc[-1]
    return {k: (None if np.isnan(v) else float(v)) for k, v in row.items()}


def forward_return_label(df: pd.DataFrame, horizon: int = 2) -> np.ndarray:
    """qlib 默认标签: Ref($close, -2)/Ref($close, -1) - 1。

    即在 t 日收盘算因子，t+1 开盘执行，标签是 t+1 收盘到 t+2 收盘的收益。
    """
    close = np.asarray(df["close" if "close" in df.columns else "Close"].values, dtype=np.float64)
    nxt = _ref(close, -(horizon - 1))
    base = _ref(close, -horizon)
    with np.errstate(divide="ignore", invalid="ignore"):
        return base / nxt - 1.0


__all__ = [
    "FEATURE_EXPRS",
    "FEATURE_NAMES",
    "CATEGORY_OF",
    "CATEGORY_LABELS",
    "ROLLING_WINDOWS",
    "compute_alpha158",
    "latest_row",
    "forward_return_label",
    "eval_expr",
    "bars_to_series",
]
