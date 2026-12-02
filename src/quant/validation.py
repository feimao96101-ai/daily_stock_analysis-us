# -*- coding: utf-8 -*-
"""量化验证方法核心库（第 1 期）。

覆盖 4 类防过拟合与统计验证方法（纯 numpy + pandas + 标准库，无 scipy 依赖）：
1. Walk-Forward 样本外滚窗验证（支持 rolling / expanding + embargo 隔离期）
2. Monte Carlo 随机对照检验（Vibe-Trading 风格：固定种子、p 值与百分位）
3. Circular Block Bootstrap 分块自助法（保留序列自相关，输出夏普与收益置信区间）
4. Alphalens 风格因子验证（截面 Pearson IC / Spearman RankIC、ICIR、Newey-West t 值、
   分层收益、单调性、Top 分位换手率）
5. ML for Trading 统计防过拟合（PSR / DSR / PBO，Bailey & López de Prado 2014/2017）

治理原则：
- VectorBT 降级为 `screening_only`（仅用于初筛），不得单独作为策略放行门禁。
- 1 日验证默认采用 `position_only`（仅持仓口径），避免观望/空仓样本虚增方向准确率。
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field
from statistics import NormalDist
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_NORM = NormalDist()
EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------------------
# 方法论元信息（供 API / 前端 / 治理检查引用）
# ---------------------------------------------------------------------------

VALIDATION_METHODOLOGY: Dict[str, Any] = {
    "version": "1.1.0",
    "phase": "phase_1_validation_methodology",
    "aligned_with": "26 项借鉴 vs 我们现有：逐项比对（第 1 期：验证方法）",
    "one_day_validation_default_view": "position_only",
    "one_day_validation_note": (
        "1 日验证默认采用「仅持仓」口径（只统计实际开仓信号），"
        "观望/空仓不再计入主胜率口径，全量口径仅保留对照。"
    ),
    "vectorbt_policy": {
        "engine": "vectorbt",
        "role": "screening_only",
        "can_pass_validation_gate_alone": False,
        "note": "VectorBT 保留用于快速初筛，进入模拟盘前必须通过 Walk-Forward + 统计门禁 + QuantDinger 二道关 + Nautilus 事件驱动复核。",
    },
    "required_gates": [
        {
            "id": "alphalens_tearsheet",
            "name": "Alphalens 因子验证与多期 Tearsheet",
            "source": "Alphalens",
            "default_thresholds": {
                "min_abs_rank_ic": 0.02,
                "min_abs_tstat": 2.0,
                "min_abs_monotonicity": 0.6,
            },
        },
        {
            "id": "qlib_pit_and_no_lookahead",
            "name": "Qlib Point-in-Time 时点成分股与防前视检验",
            "source": "Qlib / Vibe-Trading",
            "default_thresholds": {
                "require_pit_universe": True,
                "require_zero_lookahead_diff": True,
            },
        },
        {
            "id": "walk_forward",
            "name": "Walk-Forward 样本外滚窗验证",
            "source": "Vibe-Trading / ML for Trading",
            "default_thresholds": {
                "min_folds": 2,
                "min_oos_sharpe": 0.0,
                "min_oos_positive_fold_ratio": 0.5,
            },
        },
        {
            "id": "monte_carlo",
            "name": "Monte Carlo 随机对照检验",
            "source": "Vibe-Trading",
            "default_thresholds": {
                "min_trials": 200,
                "max_p_value": 0.05,
                "min_percentile_rank": 95.0,
            },
        },
        {
            "id": "block_bootstrap",
            "name": "Circular Block Bootstrap 分块自助法",
            "source": "Vibe-Trading",
            "default_thresholds": {
                "min_boot": 200,
                "ci_level": 0.95,
                "require_sharpe_ci_lower_gt": 0.0,
            },
        },
        {
            "id": "deflated_sharpe_and_evidence_boundary",
            "name": "PSR / DSR / PBO 与 MinTRL 证据边界检验",
            "source": "ML for Trading (Bailey & López de Prado)",
            "default_thresholds": {
                "min_dsr": 0.95,
                "max_pbo": 0.50,
                "min_effective_samples": 30,
            },
        },
        {
            "id": "quantdinger_secondary_crosscheck",
            "name": "QuantDinger 风格第二回测台对照校验",
            "source": "QuantDinger",
            "default_thresholds": {
                "max_total_return_diff": 0.05,
                "max_sharpe_diff": 0.35,
            },
        },
        {
            "id": "nautilus_event_driven_verification",
            "name": "Nautilus 风格事件驱动撮合复核",
            "source": "NautilusTrader",
            "default_thresholds": {
                "execution_timing": "t+1_open_with_intraday_sl_tp",
                "max_total_return_diff_vs_secondary": 0.05,
            },
        },
    ],
}


# ---------------------------------------------------------------------------
# 1. ML for Trading 统计防过拟合：Sharpe / PSR / DSR / PBO
# ---------------------------------------------------------------------------

def _as_clean_returns(returns: Sequence[float]) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1:
        raise ValueError("returns 必须是一维序列")
    if arr.size < 3 or not np.all(np.isfinite(arr)):
        raise ValueError("收益序列太短（至少 3 期）或包含 NaN/无穷")
    return arr


def sharpe(
    returns: Sequence[float],
    rf: float = 0.0,
    annualize_periods: Optional[int] = None,
) -> float:
    """计算夏普比（默认逐期不年化；指定 annualize_periods 时乘以 sqrt(N)）。"""
    r = _as_clean_returns(returns)
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        raise ValueError("收益标准差为 0，无法计算夏普比")
    sr = float((r.mean() - rf) / sd)
    if annualize_periods is not None:
        if annualize_periods <= 0:
            raise ValueError("annualize_periods 必须为正整数")
        sr *= math.sqrt(annualize_periods)
    return sr


def _moments(r: np.ndarray) -> Tuple[float, float]:
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        return 0.0, 3.0
    z = (r - r.mean()) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # 正态分布为 3
    return skew, kurt


def psr(returns: Sequence[float], benchmark_sr: float = 0.0) -> float:
    """概率夏普比 PSR：真实夏普比 > benchmark_sr 的概率（0~1）。"""
    r = _as_clean_returns(returns)
    sr = sharpe(r)
    skew, kurt = _moments(r)
    n = r.size
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)
    if denom <= 0.0:
        return float("nan")
    z = (sr - benchmark_sr) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(_NORM.cdf(z))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """n_trials 次独立试验在真实夏普=0 的原假设下，最大夏普比的期望值。"""
    if n_trials < 1:
        raise ValueError("n_trials 至少为 1")
    if n_trials == 1:
        return 0.0
    if var_sr < 0.0:
        raise ValueError("var_sr 不能为负")
    return float(
        math.sqrt(var_sr)
        * (
            (1.0 - EULER_GAMMA) * _NORM.inv_cdf(1.0 - 1.0 / n_trials)
            + EULER_GAMMA * _NORM.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
        )
    )


def dsr(
    returns: Sequence[float],
    n_trials: int = 1,
    var_sr: Optional[float] = None,
) -> float:
    """缩水夏普比 DSR：扣除多次试错挑选最优的运气后，真实夏普 > 0 的概率（0~1）。"""
    if n_trials < 1:
        raise ValueError("n_trials 至少为 1")
    if n_trials > 1 and var_sr is None:
        raise ValueError("n_trials > 1 时必须提供 var_sr（各次试验夏普比的方差）")
    bench = expected_max_sharpe(n_trials, var_sr or 0.0)
    return psr(returns, benchmark_sr=bench)


def pbo(
    returns_matrix: Any,
    n_splits: int = 10,
    max_combos: Optional[int] = None,
    seed: int = 0,
) -> Tuple[float, int]:
    """回测过拟合概率 PBO（CSCV 方法）。

    returns_matrix: shape (T, N)，T 期 × N 个候选策略（N >= 2）。
    返回 (pbo_value, evaluated_combos)。
    """
    m = np.asarray(returns_matrix, dtype=float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("PBO 至少需要 2 个候选策略（T×N，N≥2）")
    if not np.all(np.isfinite(m)):
        raise ValueError("收益矩阵含 NaN/无穷")
    if n_splits < 2 or n_splits % 2 != 0:
        raise ValueError("n_splits 必须是不小于 2 的偶数")
    t, n = m.shape
    if t < n_splits * 2:
        raise ValueError("期数太少，每段至少需要 2 期")

    seg = t // n_splits
    parts = [m[i * seg : (i + 1) * seg] for i in range(n_splits)]

    def _sr_cols(arr: np.ndarray) -> np.ndarray:
        sd = arr.std(axis=0, ddof=1)
        sd = np.where(sd == 0.0, np.nan, sd)
        return arr.mean(axis=0) / sd

    combos = list(itertools.combinations(range(n_splits), n_splits // 2))
    if max_combos is not None and len(combos) > max_combos:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(combos), max_combos, replace=False)
        combos = [combos[int(i)] for i in sorted(idx)]

    overfit = 0
    counted = 0
    for c in combos:
        rest = [i for i in range(n_splits) if i not in c]
        is_sr = _sr_cols(np.vstack([parts[i] for i in c]))
        oos_sr = _sr_cols(np.vstack([parts[i] for i in rest]))
        if np.isnan(is_sr).any() or np.isnan(oos_sr).any():
            continue
        best = int(np.argmax(is_sr))
        rank = float(
            (oos_sr < oos_sr[best]).sum()
            + 0.5 * ((oos_sr == oos_sr[best]).sum() - 1)
        )
        omega = (rank + 1.0) / (n + 1.0)
        if omega <= 0.5:
            overfit += 1
        counted += 1

    if counted == 0:
        raise ValueError("没有可用的 CSCV 组合（候选策略方差可能为 0）")
    return float(overfit / counted), counted


def min_track_record_length(
    returns: Sequence[float],
    *,
    benchmark_sr: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """最小回测长度 MinTRL（Bailey & López de Prado 2012）。

    返回在给定置信度下证明真实夏普 > benchmark_sr 所需的最少观测期数。
    若观测夏普 <= benchmark_sr，返回 float('inf')（任意长度均无法证真）。
    """
    if not (0.5 < confidence < 1.0):
        raise ValueError("confidence 必须在 (0.5, 1.0) 之间")
    r = _as_clean_returns(returns)
    sr = sharpe(r)
    if sr <= benchmark_sr:
        return float("inf")
    skew, kurt = _moments(r)
    z_alpha = _NORM.inv_cdf(confidence)
    denom_factor = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)
    if denom_factor <= 0.0:
        return float("inf")
    return float(1.0 + denom_factor * ((z_alpha / (sr - benchmark_sr)) ** 2))


def evaluate_evidence_boundary(
    returns: Sequence[float],
    *,
    benchmark_sr: float = 0.0,
    confidence: float = 0.95,
    min_effective_samples: int = 30,
) -> Dict[str, Any]:
    """ML for Trading 证据边界检查：样本量、自相关有效独立样本数、MinTRL。"""
    r = _as_clean_returns(returns)
    n = int(r.size)
    if n >= 4 and float(r[:-1].std(ddof=0)) > 0 and float(r[1:].std(ddof=0)) > 0:
        lag1_ac = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    else:
        lag1_ac = 0.0
    lag1_ac_clamped = max(-0.95, min(0.95, lag1_ac))
    # 一阶自相关调整有效独立样本数（正自相关会缩小有效样本量，负自相关不放大超过 n）
    n_eff = float(n * (1.0 - lag1_ac_clamped) / (1.0 + lag1_ac_clamped)) if lag1_ac_clamped > 0 else float(n)
    mintrl = min_track_record_length(r, benchmark_sr=benchmark_sr, confidence=confidence)
    mintrl_satisfied = bool(math.isfinite(mintrl) and n >= mintrl)
    sample_satisfied = bool(n_eff >= min_effective_samples)
    return {
        "samples": n,
        "lag1_autocorr": lag1_ac,
        "effective_independent_samples": n_eff,
        "min_effective_samples_required": int(min_effective_samples),
        "min_trl_periods": None if not math.isfinite(mintrl) else float(mintrl),
        "mintrl_satisfied": mintrl_satisfied,
        "sample_size_satisfied": sample_satisfied,
        "passed": bool(mintrl_satisfied and sample_satisfied),
    }


# ---------------------------------------------------------------------------
# 2. Walk-Forward 样本外滚窗验证
# ---------------------------------------------------------------------------

@dataclass
class WalkForwardFold:
    fold: int
    is_start: int
    is_end: int
    oos_start: int
    oos_end: int
    embargo_days: int
    is_samples: int
    oos_samples: int
    is_sharpe_ann: float
    oos_sharpe_ann: float
    is_total_return: float
    oos_total_return: float


def _safe_sharpe_ann(r: np.ndarray, periods_per_year: int) -> float:
    if r.size < 2:
        return 0.0
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        return 0.0
    return float((r.mean() / sd) * math.sqrt(periods_per_year))


def _total_return(r: np.ndarray) -> float:
    return float(np.prod(1.0 + r) - 1.0)


def walk_forward_validate(
    returns: Sequence[float],
    is_window: int = 126,
    oos_window: int = 42,
    step: Optional[int] = None,
    mode: Literal["rolling", "expanding"] = "rolling",
    embargo_days: int = 0,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """Walk-Forward 样本外滚窗验证。

    严格遵守时间顺序：每折 IS 为 [is_start, is_end)，隔离期为 embargo_days，
    OOS 为 [is_end + embargo_days, is_end + embargo_days + oos_window)。
    """
    r = _as_clean_returns(returns)
    if is_window < 5 or oos_window < 3:
        raise ValueError("is_window 至少 5 期，oos_window 至少 3 期")
    if embargo_days < 0:
        raise ValueError("embargo_days 不能为负")
    if mode not in ("rolling", "expanding"):
        raise ValueError("mode 必须为 'rolling' 或 'expanding'")
    step_size = oos_window if step is None else int(step)
    if step_size < 1:
        raise ValueError("step 必须为正整数")

    n = r.size
    folds: List[WalkForwardFold] = []
    oos_segments: List[np.ndarray] = []

    fold_idx = 0
    cursor = 0
    while True:
        is_start = 0 if mode == "expanding" else cursor
        is_end = cursor + is_window
        oos_start = is_end + embargo_days
        oos_end = oos_start + oos_window
        if oos_end > n:
            break

        is_slice = r[is_start:is_end]
        oos_slice = r[oos_start:oos_end]
        fold_idx += 1
        folds.append(
            WalkForwardFold(
                fold=fold_idx,
                is_start=is_start,
                is_end=is_end,
                oos_start=oos_start,
                oos_end=oos_end,
                embargo_days=embargo_days,
                is_samples=int(is_slice.size),
                oos_samples=int(oos_slice.size),
                is_sharpe_ann=_safe_sharpe_ann(is_slice, periods_per_year),
                oos_sharpe_ann=_safe_sharpe_ann(oos_slice, periods_per_year),
                is_total_return=_total_return(is_slice),
                oos_total_return=_total_return(oos_slice),
            )
        )
        oos_segments.append(oos_slice)
        cursor += step_size

    if not folds:
        raise ValueError(
            f"样本长度 {n} 不足以构成至少 1 折 Walk-Forward"
            f"（需要 >= {is_window + embargo_days + oos_window}）"
        )

    overlapping = step_size < oos_window
    raw_fold_samples = int(sum(seg.size for seg in oos_segments))
    unique_oos_indices = sorted({idx for f in folds for idx in range(f.oos_start, f.oos_end)})

    # 严禁将重叠验证窗口直接拼接成一条复利曲线（否则同一交易日会被重复计入多次并放大收益）：
    # - 默认不重叠（step >= oos_window）时，unique_oos_indices 与逐折拼接完全一致；
    # - 自定义重叠步长（step < oos_window）时，保留各折独立统计，汇总曲线按唯一交易日去重各计一次日收益。
    if overlapping:
        dedup_oos = r[unique_oos_indices]
        stitched_oos = dedup_oos
        stitch_policy = "deduplicated_unique_days"
    else:
        stitched_oos = np.concatenate(oos_segments)
        stitch_policy = "non_overlapping_stitched"

    is_sharpes = [f.is_sharpe_ann for f in folds]
    oos_sharpes = [f.oos_sharpe_ann for f in folds]
    is_mean = float(np.mean(is_sharpes))
    oos_mean = float(np.mean(oos_sharpes))
    retention = float(oos_mean / is_mean) if abs(is_mean) > 1e-9 else None
    positive_ratio = float(np.mean([1.0 if s > 0.0 else 0.0 for s in oos_sharpes]))

    return {
        "mode": mode,
        "is_window": is_window,
        "oos_window": oos_window,
        "step": step_size,
        "embargo_days": embargo_days,
        "n_folds": len(folds),
        "oos_windows_overlap": overlapping,
        "oos_stitch_policy": stitch_policy,
        "oos_total_samples": int(stitched_oos.size),
        "oos_unique_samples": int(len(unique_oos_indices)),
        "oos_raw_fold_samples": raw_fold_samples,
        "is_sharpe_mean_ann": is_mean,
        "oos_sharpe_mean_ann": oos_mean,
        "oos_stitched_sharpe_ann": _safe_sharpe_ann(stitched_oos, periods_per_year),
        "oos_stitched_total_return": _total_return(stitched_oos),
        "oos_retention_ratio": retention,
        "oos_positive_fold_ratio": positive_ratio,
        "folds": [asdict(f) for f in folds],
    }


# ---------------------------------------------------------------------------
# 3. Monte Carlo 随机对照检验（Vibe-Trading 风格）
# ---------------------------------------------------------------------------

def monte_carlo_test(
    returns: Sequence[float],
    n_trials: int = 200,
    method: Literal["sign_flip", "block_permute"] = "sign_flip",
    block_size: int = 5,
    seed: int = 42,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """Monte Carlo 随机对照检验。

    - sign_flip: 以 0.5 概率随机翻转每期收益正负号（检验策略方向性是否优于随机抛硬币）。
    - block_permute: 按 block_size 切块并随机打乱同时随机翻转块符号（保留局部波动聚类）。
    """
    r = _as_clean_returns(returns)
    if n_trials < 20:
        raise ValueError("n_trials 至少为 20")
    if method not in ("sign_flip", "block_permute"):
        raise ValueError("method 必须为 'sign_flip' 或 'block_permute'")

    rng = np.random.default_rng(seed)
    obs_sharpe = _safe_sharpe_ann(r, periods_per_year)
    obs_mean = float(r.mean())
    obs_total_ret = _total_return(r)

    n = r.size
    null_sharpes = np.empty(n_trials, dtype=float)
    null_means = np.empty(n_trials, dtype=float)

    if method == "sign_flip":
        for i in range(n_trials):
            signs = rng.choice([-1.0, 1.0], size=n)
            sim = r * signs
            null_sharpes[i] = _safe_sharpe_ann(sim, periods_per_year)
            null_means[i] = float(sim.mean())
    else:
        b = max(1, min(int(block_size), n))
        blocks = [r[i : i + b] for i in range(0, n, b)]
        k = len(blocks)
        for i in range(n_trials):
            order = rng.permutation(k)
            signs = rng.choice([-1.0, 1.0], size=k)
            sim = np.concatenate([blocks[int(j)] * signs[idx] for idx, j in enumerate(order)])
            null_sharpes[i] = _safe_sharpe_ann(sim, periods_per_year)
            null_means[i] = float(sim.mean())

    # 经验单侧 p-value（加 1 平滑，避免 0.0）
    ge_count = int(np.sum(null_sharpes >= obs_sharpe))
    p_value = float((ge_count + 1) / (n_trials + 1))
    percentile_rank = float(np.mean(null_sharpes < obs_sharpe) * 100.0)

    return {
        "method": method,
        "n_trials": int(n_trials),
        "seed": int(seed),
        "observed_sharpe_ann": obs_sharpe,
        "observed_mean_return": obs_mean,
        "observed_total_return": obs_total_ret,
        "null_sharpe_p05": float(np.percentile(null_sharpes, 5)),
        "null_sharpe_p50": float(np.percentile(null_sharpes, 50)),
        "null_sharpe_p95": float(np.percentile(null_sharpes, 95)),
        "null_mean_p50": float(np.percentile(null_means, 50)),
        "p_value": p_value,
        "percentile_rank": percentile_rank,
    }


# ---------------------------------------------------------------------------
# 4. Circular Block Bootstrap 分块自助法（Vibe-Trading 风格）
# ---------------------------------------------------------------------------

def block_bootstrap_ci(
    returns: Sequence[float],
    n_boot: int = 500,
    block_size: int = 10,
    ci: float = 0.95,
    seed: int = 42,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """循环分块自助法（Circular Block Bootstrap），保留序列自相关与波动率聚集。"""
    r = _as_clean_returns(returns)
    if n_boot < 50:
        raise ValueError("n_boot 至少为 50")
    if not (0.5 < ci < 1.0):
        raise ValueError("ci 必须在 (0.5, 1.0) 之间")

    n = r.size
    b = max(1, min(int(block_size), n))
    n_blocks = math.ceil(n / b)
    rng = np.random.default_rng(seed)

    boot_sharpes = np.empty(n_boot, dtype=float)
    boot_means = np.empty(n_boot, dtype=float)
    offsets = np.arange(b)

    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n] % n
        sample = r[idx]
        boot_sharpes[i] = _safe_sharpe_ann(sample, periods_per_year)
        boot_means[i] = float(sample.mean())

    alpha = (1.0 - ci) / 2.0
    lo_q = alpha * 100.0
    hi_q = (1.0 - alpha) * 100.0
    sr_lo = float(np.percentile(boot_sharpes, lo_q))
    sr_hi = float(np.percentile(boot_sharpes, hi_q))
    mean_lo = float(np.percentile(boot_means, lo_q))
    mean_hi = float(np.percentile(boot_means, hi_q))

    return {
        "n_boot": int(n_boot),
        "block_size": int(b),
        "ci_level": float(ci),
        "seed": int(seed),
        "observed_sharpe_ann": _safe_sharpe_ann(r, periods_per_year),
        "sharpe_ci_lower": sr_lo,
        "sharpe_ci_median": float(np.percentile(boot_sharpes, 50.0)),
        "sharpe_ci_upper": sr_hi,
        "mean_return_ci_lower": mean_lo,
        "mean_return_ci_upper": mean_hi,
        "sharpe_ci_strictly_positive": bool(sr_lo > 0.0),
    }


# ---------------------------------------------------------------------------
# 5. Alphalens 风格因子验证（IC / RankIC / Newey-West t / 分层 / 换手率）
# ---------------------------------------------------------------------------

def _newey_west_tstat(series: np.ndarray, max_lag: Optional[int] = None) -> float:
    """对一维时间序列计算 Newey-West 异方差自相关稳健 t 统计量。"""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return 0.0
    mean = float(x.mean())
    e = x - mean
    if max_lag is None:
        max_lag = min(5, max(1, int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))))
    lag = min(max_lag, n - 2)

    gamma0 = float(np.dot(e, e) / n)
    nw_var = gamma0
    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1.0)
        gamma_k = float(np.dot(e[k:], e[:-k]) / n)
        nw_var += 2.0 * weight * gamma_k

    if nw_var <= 0.0:
        sd = float(x.std(ddof=1))
        return float(mean / (sd / math.sqrt(n))) if sd > 0.0 else 0.0
    se = math.sqrt(nw_var / n)
    return float(mean / se) if se > 0.0 else 0.0


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    sx = float(x.std(ddof=0))
    sy = float(y.std(ddof=0))
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    return _pearson_corr(rx, ry)


def evaluate_factor_alphalens(
    factor_df: pd.DataFrame,
    forward_returns_df: pd.DataFrame,
    n_quantiles: int = 5,
    min_cross_section: int = 10,
) -> Dict[str, Any]:
    """Alphalens 风格截面因子验证。

    factor_df: 行=日期, 列=股票代码 的因子值矩阵（t 日收盘可得值）
    forward_returns_df: 行=日期, 列=股票代码 的远期收益矩阵（严格对应 t 之后收益）
    """
    if n_quantiles < 2:
        raise ValueError("n_quantiles 至少为 2")
    common_dates = factor_df.index.intersection(forward_returns_df.index)
    common_cols = factor_df.columns.intersection(forward_returns_df.columns)
    if len(common_dates) < 5 or len(common_cols) < min_cross_section:
        raise ValueError(
            f"有效对齐数据不足：日期 {len(common_dates)}（需≥5），标的 {len(common_cols)}（需≥{min_cross_section}）"
        )

    f_aligned = factor_df.loc[common_dates, common_cols].sort_index()
    r_aligned = forward_returns_df.loc[common_dates, common_cols].sort_index()

    pearson_ics: List[float] = []
    rank_ics: List[float] = []
    quantile_daily_returns: Dict[int, List[float]] = {q: [] for q in range(1, n_quantiles + 1)}
    spread_daily: List[float] = []
    top_turnovers: List[float] = []
    prev_top_set: Optional[set] = None

    for dt in f_aligned.index:
        f_row = f_aligned.loc[dt]
        r_row = r_aligned.loc[dt]
        valid = f_row.notna() & r_row.notna() & np.isfinite(f_row) & np.isfinite(r_row)
        if int(valid.sum()) < min_cross_section:
            continue

        fv = f_row[valid].to_numpy(dtype=float)
        rv = r_row[valid].to_numpy(dtype=float)
        tickers = f_row.index[valid]

        pic = _pearson_corr(fv, rv)
        ric = _spearman_corr(fv, rv)
        if math.isfinite(pic):
            pearson_ics.append(pic)
        if math.isfinite(ric):
            rank_ics.append(ric)

        # 使用 rank + qcut 防止重复因子值导致分位切分报错
        ranks = pd.Series(fv, index=tickers).rank(method="first")
        try:
            buckets = pd.qcut(ranks, q=n_quantiles, labels=range(1, n_quantiles + 1))
        except ValueError:
            continue

        ret_series = pd.Series(rv, index=tickers)
        q_means: Dict[int, float] = {}
        for q in range(1, n_quantiles + 1):
            members = buckets[buckets == q].index
            if len(members) > 0:
                q_mean = float(ret_series.loc[members].mean())
                quantile_daily_returns[q].append(q_mean)
                q_means[q] = q_mean

        if 1 in q_means and n_quantiles in q_means:
            spread_daily.append(q_means[n_quantiles] - q_means[1])

        top_set = set(buckets[buckets == n_quantiles].index)
        if prev_top_set is not None and len(top_set) > 0:
            overlap = len(top_set.intersection(prev_top_set))
            turnover = 1.0 - (overlap / max(len(top_set), len(prev_top_set)))
            top_turnovers.append(float(turnover))
        prev_top_set = top_set

    if len(rank_ics) < 5:
        raise ValueError(f"有效截面天数不足：{len(rank_ics)}（至少需要 5 天）")

    pic_arr = np.asarray(pearson_ics, dtype=float)
    ric_arr = np.asarray(rank_ics, dtype=float)
    ric_mean = float(ric_arr.mean())
    ric_std = float(ric_arr.std(ddof=1))
    icir = float(ric_mean / ric_std) if ric_std > 0.0 else 0.0
    ric_tstat = _newey_west_tstat(ric_arr)

    quantile_means: Dict[str, float] = {}
    q_values_ordered: List[float] = []
    for q in range(1, n_quantiles + 1):
        vals = quantile_daily_returns[q]
        mean_val = float(np.mean(vals)) if vals else float("nan")
        quantile_means[f"Q{q}"] = mean_val
        q_values_ordered.append(mean_val)

    monotonicity = _spearman_corr(
        np.arange(1, n_quantiles + 1, dtype=float),
        np.asarray(q_values_ordered, dtype=float),
    )
    spread_arr = np.asarray(spread_daily, dtype=float)
    spread_mean = float(spread_arr.mean()) if spread_arr.size else 0.0
    spread_tstat = _newey_west_tstat(spread_arr) if spread_arr.size >= 4 else 0.0
    turnover_mean = float(np.mean(top_turnovers)) if top_turnovers else None

    return {
        "n_periods": int(ric_arr.size),
        "n_quantiles": int(n_quantiles),
        "pearson_ic_mean": float(pic_arr.mean()) if pic_arr.size else 0.0,
        "rank_ic_mean": ric_mean,
        "rank_ic_std": ric_std,
        "rank_icir": icir,
        "rank_ic_nw_tstat": ric_tstat,
        "rank_ic_positive_ratio": float(np.mean(ric_arr > 0.0)),
        "quantile_mean_returns": quantile_means,
        "top_minus_bottom_mean": spread_mean,
        "top_minus_bottom_nw_tstat": spread_tstat,
        "quantile_monotonicity": monotonicity,
        "top_quantile_turnover_mean": turnover_mean,
    }


def build_alphalens_tearsheet(
    factor_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    *,
    periods: Sequence[int] = (1, 5, 10, 20),
    n_quantiles: int = 5,
    min_cross_section: int = 10,
) -> Dict[str, Any]:
    """构建 Alphalens 风格多持有期 Tearsheet（IC 衰减 + 分组累计净值 + 换手率摘要）。

    严格防前视：对每个持有期 p，t 日因子值匹配的是 prices[t+p] / prices[t] - 1。
    """
    valid_periods = sorted({int(p) for p in periods if int(p) >= 1})
    if not valid_periods:
        raise ValueError("periods 至少需要包含一个正整数持有期")

    prices = prices_df.sort_index()
    factors = factor_df.sort_index()
    ic_decay: List[Dict[str, Any]] = []
    period_reports: Dict[str, Dict[str, Any]] = {}

    for p in valid_periods:
        fwd = prices.shift(-p) / prices - 1.0
        try:
            rep = evaluate_factor_alphalens(
                factors,
                fwd,
                n_quantiles=n_quantiles,
                min_cross_section=min_cross_section,
            )
        except ValueError:
            continue
        key = f"{p}D"
        period_reports[key] = rep
        ic_decay.append(
            {
                "period_days": p,
                "label": key,
                "n_periods": rep["n_periods"],
                "pearson_ic_mean": rep["pearson_ic_mean"],
                "rank_ic_mean": rep["rank_ic_mean"],
                "rank_icir": rep["rank_icir"],
                "rank_ic_nw_tstat": rep["rank_ic_nw_tstat"],
                "top_minus_bottom_mean": rep["top_minus_bottom_mean"],
                "quantile_monotonicity": rep["quantile_monotonicity"],
                "top_quantile_turnover_mean": rep["top_quantile_turnover_mean"],
            }
        )

    if not ic_decay:
        raise ValueError("所有持有期的有效对齐数据均不足，无法生成 Alphalens Tearsheet")

    # 用最短有效持有期生成各分位累计收益曲线（1 期复利，避免多期重叠虚增）
    base_p = ic_decay[0]["period_days"]
    fwd_base = prices.shift(-base_p) / prices - 1.0
    common_dates = factors.index.intersection(fwd_base.index)
    common_cols = factors.columns.intersection(fwd_base.columns)
    f_al = factors.loc[common_dates, common_cols].sort_index()
    r_al = fwd_base.loc[common_dates, common_cols].sort_index()

    curve_dates: List[str] = []
    q_cum: Dict[str, List[float]] = {f"Q{q}": [] for q in range(1, n_quantiles + 1)}
    q_nav: Dict[int, float] = {q: 1.0 for q in range(1, n_quantiles + 1)}
    ls_cum: List[float] = []
    ls_nav = 1.0

    for dt in f_al.index:
        f_row = f_al.loc[dt]
        r_row = r_al.loc[dt]
        valid = f_row.notna() & r_row.notna() & np.isfinite(f_row) & np.isfinite(r_row)
        if int(valid.sum()) < min_cross_section:
            continue
        tickers = f_row.index[valid]
        ranks = pd.Series(f_row[valid].to_numpy(dtype=float), index=tickers).rank(method="first")
        try:
            buckets = pd.qcut(ranks, q=n_quantiles, labels=range(1, n_quantiles + 1))
        except ValueError:
            continue
        ret_s = pd.Series(r_row[valid].to_numpy(dtype=float), index=tickers)
        q_step: Dict[int, float] = {}
        for q in range(1, n_quantiles + 1):
            members = buckets[buckets == q].index
            step_r = float(ret_s.loc[members].mean()) if len(members) > 0 else 0.0
            q_step[q] = step_r
            q_nav[q] *= 1.0 + step_r
            q_cum[f"Q{q}"].append(round(q_nav[q] - 1.0, 6))
        ls_step = q_step[n_quantiles] - q_step[1]
        ls_nav *= 1.0 + ls_step
        ls_cum.append(round(ls_nav - 1.0, 6))
        curve_dates.append(str(dt)[:10])

    # 选 |RankIC| 最高的持有期作为主摘要
    best_row = max(ic_decay, key=lambda x: abs(x["rank_ic_mean"]))
    return {
        "n_quantiles": int(n_quantiles),
        "periods_evaluated": [row["period_days"] for row in ic_decay],
        "best_period_label": best_row["label"],
        "ic_decay": ic_decay,
        "period_reports": period_reports,
        "cumulative_quantile_curves": {
            "base_period_days": base_p,
            "dates": curve_dates,
            "quantiles": q_cum,
            "long_short": ls_cum,
        },
    }


# ---------------------------------------------------------------------------
# 6. 统一验证门禁（强制 VectorBT 仅初筛）
# ---------------------------------------------------------------------------

@dataclass
class GateCheckItem:
    gate: str
    passed: bool
    detail: str
    observed: Optional[float] = None
    threshold: Optional[float] = None


PROJECT_STRATEGY_DISCIPLINE_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("preregistered", "预先登记假设"),
    ("two_period_t_ge_2", "两段时期 t >= 2"),
    ("beats_equal_weight_and_random", "跑赢等权基准与随机对照 200 次"),
    ("style_adjusted", "风格调整后显著"),
    ("net_positive_after_cost", "扣除 0.10% 单边交易成本后收益为正"),
)


def evaluate_validation_gate(
    *,
    engine: str = "quant_validation_v1",
    validation_scope: Literal["auto", "strategy", "factor", "crosscheck", "no_lookahead"] = "auto",
    walk_forward: Optional[Dict[str, Any]] = None,
    monte_carlo: Optional[Dict[str, Any]] = None,
    block_bootstrap: Optional[Dict[str, Any]] = None,
    dsr_value: Optional[float] = None,
    pbo_value: Optional[float] = None,
    evidence_boundary: Optional[Dict[str, Any]] = None,
    no_lookahead_report: Optional[Dict[str, Any]] = None,
    crosscheck_report: Optional[Dict[str, Any]] = None,
    factor_report: Optional[Dict[str, Any]] = None,
    strategy_discipline: Optional[Dict[str, bool]] = None,
    require_project_discipline: bool = False,
    min_oos_sharpe: float = 0.0,
    min_oos_positive_fold_ratio: float = 0.5,
    max_mc_p_value: float = 0.05,
    min_dsr: float = 0.95,
    max_pbo: float = 0.50,
    min_abs_rank_ic: float = 0.02,
    min_abs_ic_tstat: float = 2.0,
) -> Dict[str, Any]:
    """统一验证门禁判定（按验证类型分别列明必需证据，严禁单项指标触发整体验证通过）。

    硬约束：
    - 若 engine == "vectorbt"（或任何仅初筛引擎），强制返回 screening_only，不得 passed=True。
    - 区分四类不同验证结果，互不冒充：
      1) factor（因子相关性验证）：必需 alphalens_factor_ic -> verdict="factor_correlation_passed"
      2) crosscheck（双回测引擎复核）：必需 quantdinger_and_nautilus_crosscheck -> verdict="engines_consistent"
      3) no_lookahead（无前视检验）：必需 no_lookahead_perturbation -> verdict="no_lookahead_passed"
      4) strategy（整套策略/收益序列验证）：必需 walk_forward + monte_carlo + block_bootstrap +
         deflated_sharpe_ratio（若 require_project_discipline=True 还须满足预登记/两段时期/
         等权与随机对照/风格调整/扣 0.10% 成本后为正五项）；缺任一必需项均返回
         stage="incomplete"、verdict="insufficient_evidence"、passed=False，并列出缺项。
    """
    checks: List[GateCheckItem] = []

    if engine.strip().lower() == "vectorbt":
        checks.append(
            GateCheckItem(
                gate="vectorbt_screening_only",
                passed=False,
                detail="VectorBT 已降级为初筛工具（screening_only），不可单独作为放行门禁。",
            )
        )
        return {
            "engine": engine,
            "validation_scope": "screening_only",
            "stage": "screening_only",
            "verdict": "screening_only_not_validated",
            "verdict_label": "仅初筛（未通过验证）",
            "passed": False,
            "required_evidence": [],
            "missing_required_evidence": [],
            "checks": [asdict(c) for c in checks],
        }

    # 判定本次验证类别
    has_strategy_inputs = any(
        x is not None
        for x in (walk_forward, monte_carlo, block_bootstrap, dsr_value, pbo_value, evidence_boundary, strategy_discipline)
    )
    if validation_scope == "auto":
        if has_strategy_inputs or require_project_discipline:
            scope = "strategy"
        elif factor_report is not None and crosscheck_report is None and no_lookahead_report is None:
            scope = "factor"
        elif crosscheck_report is not None and factor_report is None and no_lookahead_report is None:
            scope = "crosscheck"
        elif no_lookahead_report is not None and factor_report is None and crosscheck_report is None:
            scope = "no_lookahead"
        else:
            scope = "strategy"
    else:
        scope = validation_scope

    if walk_forward is not None:
        oos_sr = float(walk_forward.get("oos_stitched_sharpe_ann", 0.0))
        pos_ratio = float(walk_forward.get("oos_positive_fold_ratio", 0.0))
        n_folds = int(walk_forward.get("n_folds", 0))
        wf_ok = n_folds >= 2 and oos_sr > min_oos_sharpe and pos_ratio >= min_oos_positive_fold_ratio
        checks.append(
            GateCheckItem(
                gate="walk_forward",
                passed=wf_ok,
                detail=f"折数={n_folds}, OOS年化夏普={oos_sr:.3f}, 正收益折占比={pos_ratio:.2%}",
                observed=oos_sr,
                threshold=min_oos_sharpe,
            )
        )

    if monte_carlo is not None:
        p_val = float(monte_carlo.get("p_value", 1.0))
        n_trials = int(monte_carlo.get("n_trials", 0))
        mc_ok = n_trials >= 200 and p_val <= max_mc_p_value
        checks.append(
            GateCheckItem(
                gate="monte_carlo",
                passed=mc_ok,
                detail=f"试验次数={n_trials}, p_value={p_val:.4f} (门槛<={max_mc_p_value})",
                observed=p_val,
                threshold=max_mc_p_value,
            )
        )

    if block_bootstrap is not None:
        ci_lo = float(block_bootstrap.get("sharpe_ci_lower", -999.0))
        bb_ok = ci_lo > 0.0
        checks.append(
            GateCheckItem(
                gate="block_bootstrap",
                passed=bb_ok,
                detail=f"Bootstrap 夏普置信区间下界={ci_lo:.3f} (门槛>0)",
                observed=ci_lo,
                threshold=0.0,
            )
        )

    if dsr_value is not None:
        dsr_ok = math.isfinite(dsr_value) and dsr_value >= min_dsr
        checks.append(
            GateCheckItem(
                gate="deflated_sharpe_ratio",
                passed=dsr_ok,
                detail=f"DSR={dsr_value:.4f} (门槛>={min_dsr})",
                observed=float(dsr_value),
                threshold=min_dsr,
            )
        )

    if pbo_value is not None:
        pbo_ok = math.isfinite(pbo_value) and pbo_value < max_pbo
        checks.append(
            GateCheckItem(
                gate="pbo_cscv",
                passed=pbo_ok,
                detail=f"PBO={pbo_value:.4f} (门槛<{max_pbo})",
                observed=float(pbo_value),
                threshold=max_pbo,
            )
        )

    if evidence_boundary is not None:
        eb_ok = bool(evidence_boundary.get("passed", False))
        n_eff = float(evidence_boundary.get("effective_independent_samples", 0.0))
        min_req = float(evidence_boundary.get("min_effective_samples_required", 30))
        checks.append(
            GateCheckItem(
                gate="evidence_boundary_mintrl",
                passed=eb_ok,
                detail=(
                    f"有效独立样本={n_eff:.1f} (门槛>={min_req:.0f}), "
                    f"MinTRL满足={evidence_boundary.get('mintrl_satisfied')}"
                ),
                observed=n_eff,
                threshold=min_req,
            )
        )

    if no_lookahead_report is not None:
        nl_ok = bool(no_lookahead_report.get("passed", False))
        checks.append(
            GateCheckItem(
                gate="no_lookahead_perturbation",
                passed=nl_ok,
                detail=str(no_lookahead_report.get("detail", "")),
                observed=float(no_lookahead_report.get("mismatched_cells", 0)),
                threshold=0.0,
            )
        )

    if crosscheck_report is not None:
        cc_ok = bool(crosscheck_report.get("passed", False))
        diff_info = crosscheck_report.get("secondary_vs_nautilus", {})
        ret_diff = float(diff_info.get("total_return_diff", 0.0))
        checks.append(
            GateCheckItem(
                gate="quantdinger_and_nautilus_crosscheck",
                passed=cc_ok,
                detail=(
                    f"二道关 vs 事件驱动收益差={ret_diff:.4f}, "
                    f"结论={crosscheck_report.get('verdict')}"
                ),
                observed=ret_diff,
                threshold=0.05,
            )
        )

    if factor_report is not None:
        ric = abs(float(factor_report.get("rank_ic_mean", 0.0)))
        tstat = abs(float(factor_report.get("rank_ic_nw_tstat", 0.0)))
        fac_ok = ric >= min_abs_rank_ic and tstat >= min_abs_ic_tstat
        checks.append(
            GateCheckItem(
                gate="alphalens_factor_ic",
                passed=fac_ok,
                detail=f"|RankIC|={ric:.4f} (门槛>={min_abs_rank_ic}), |NW-t|={tstat:.2f} (门槛>={min_abs_ic_tstat})",
                observed=ric,
                threshold=min_abs_rank_ic,
            )
        )

    if strategy_discipline is not None:
        for key, label in PROJECT_STRATEGY_DISCIPLINE_ITEMS:
            if key in strategy_discipline:
                ok = bool(strategy_discipline[key])
                checks.append(
                    GateCheckItem(
                        gate=f"discipline_{key}",
                        passed=ok,
                        detail=f"项目策略纪律·{label}：{'满足' if ok else '未满足'}",
                    )
                )

    # 每类验证明确列出必需证据，缺任一必需项均返回“证据不足”
    if scope == "factor":
        required_evidence = ["alphalens_factor_ic"]
        passed_stage = "factor_validated"
        passed_verdict = "factor_correlation_passed"
        passed_label = "因子相关性通过（非整套策略通过）"
        failed_label = "因子相关性未通过"
    elif scope == "crosscheck":
        required_evidence = ["quantdinger_and_nautilus_crosscheck"]
        passed_stage = "crosscheck_validated"
        passed_verdict = "engines_consistent"
        passed_label = "两个回测引擎结果一致（非整套策略通过）"
        failed_label = "两个回测引擎结果不一致"
    elif scope == "no_lookahead":
        required_evidence = ["no_lookahead_perturbation"]
        passed_stage = "no_lookahead_validated"
        passed_verdict = "no_lookahead_passed"
        passed_label = "无前视校验通过（非整套策略通过）"
        failed_label = "检测到前视偏差"
    else:
        required_evidence = [
            "walk_forward",
            "monte_carlo",
            "block_bootstrap",
            "deflated_sharpe_ratio",
        ]
        if require_project_discipline:
            required_evidence.extend(f"discipline_{k}" for k, _ in PROJECT_STRATEGY_DISCIPLINE_ITEMS)
        passed_stage = "validated"
        passed_verdict = "strategy_passed"
        passed_label = "整套策略验证通过"
        failed_label = "策略验证未通过"

    provided_gates = {c.gate for c in checks}
    missing_required = [req for req in required_evidence if req not in provided_gates]

    if not checks or missing_required:
        submitted_all_passed = bool(checks) and all(c.passed for c in checks)
        if submitted_all_passed and scope == "strategy":
            verdict_label = "该项通过，策略证据不足"
        elif submitted_all_passed:
            verdict_label = "已提交项通过，证据不足"
        else:
            verdict_label = "证据不足"
        return {
            "engine": engine,
            "validation_scope": scope,
            "stage": "incomplete",
            "verdict": "insufficient_evidence",
            "verdict_label": verdict_label,
            "passed": False,
            "required_evidence": required_evidence,
            "missing_required_evidence": missing_required,
            "checks": [asdict(c) for c in checks],
        }

    all_passed = all(c.passed for c in checks)
    return {
        "engine": engine,
        "validation_scope": scope,
        "stage": passed_stage if all_passed else "rejected",
        "verdict": passed_verdict if all_passed else "failed",
        "verdict_label": passed_label if all_passed else failed_label,
        "passed": all_passed,
        "required_evidence": required_evidence,
        "missing_required_evidence": [],
        "checks": [asdict(c) for c in checks],
    }


def run_return_series_validation(
    returns: Sequence[float],
    *,
    is_window: int = 126,
    oos_window: int = 42,
    embargo_days: int = 0,
    wf_mode: Literal["rolling", "expanding"] = "rolling",
    mc_trials: int = 200,
    mc_method: Literal["sign_flip", "block_permute"] = "sign_flip",
    bootstrap_n: int = 500,
    bootstrap_block_size: int = 10,
    n_trials: int = 1,
    var_sr: Optional[float] = None,
    candidate_returns_matrix: Optional[Any] = None,
    seed: int = 42,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """一键运行完整收益序列验证套件（WF + MC + Block Bootstrap + PSR/DSR + 可选 PBO + 门禁结论）。"""
    r = _as_clean_returns(returns)
    wf = walk_forward_validate(
        r,
        is_window=is_window,
        oos_window=oos_window,
        mode=wf_mode,
        embargo_days=embargo_days,
        periods_per_year=periods_per_year,
    )
    mc = monte_carlo_test(
        r,
        n_trials=mc_trials,
        method=mc_method,
        seed=seed,
        periods_per_year=periods_per_year,
    )
    bb = block_bootstrap_ci(
        r,
        n_boot=bootstrap_n,
        block_size=bootstrap_block_size,
        seed=seed,
        periods_per_year=periods_per_year,
    )
    psr_val = psr(r, benchmark_sr=0.0)
    dsr_val = dsr(r, n_trials=n_trials, var_sr=var_sr)
    eb = evaluate_evidence_boundary(r, benchmark_sr=0.0)

    pbo_result: Optional[Dict[str, Any]] = None
    pbo_val: Optional[float] = None
    if candidate_returns_matrix is not None:
        pbo_val, combos = pbo(candidate_returns_matrix, seed=seed)
        pbo_result = {"pbo": pbo_val, "evaluated_combos": combos}

    gate = evaluate_validation_gate(
        engine="quant_validation_v1",
        validation_scope="strategy",
        walk_forward=wf,
        monte_carlo=mc,
        block_bootstrap=bb,
        dsr_value=dsr_val,
        pbo_value=pbo_val,
        evidence_boundary=eb,
    )

    return {
        "samples": int(r.size),
        "sharpe_period": sharpe(r),
        "sharpe_annualized": sharpe(r, annualize_periods=periods_per_year),
        "psr": psr_val,
        "dsr": dsr_val,
        "n_trials": int(n_trials),
        "pbo": pbo_result,
        "evidence_boundary": eb,
        "walk_forward": wf,
        "monte_carlo": mc,
        "block_bootstrap": bb,
        "gate": gate,
    }
