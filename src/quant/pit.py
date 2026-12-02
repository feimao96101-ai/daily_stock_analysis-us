# -*- coding: utf-8 -*-
"""Qlib 风格 Point-in-Time (PIT) 时点数据处理与 Vibe-Trading 防前视检验。

核心能力：
1. PointInTimeUniverse：按真实历史成分股区间 [start_date, end_date] 在任意 as_of_date
   构造当日有效标的池，根治幸存者偏差。
2. PointInTimePanelLoader：严格截断 date <= as_of_date，自动清洗全 NaN 脏交易日
   （如已知 sp500_daily_3y.parquet 中的 2026-11-30 脏数据），并按 PIT 成分股掩码过滤。
3. check_no_lookahead：切点后扰动检验（在 cutoff 之后注入极端随机扰动，验证 cutoff
   及之前生成的信号/因子逐元素零差异），从代码层拦截未来函数。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MembershipInterval:
    ticker: str
    start_date: pd.Timestamp
    end_date: Optional[pd.Timestamp] = None  # None 表示截至目前仍在池中


class PointInTimeUniverse:
    """时点成分股管理器（根治幸存者偏差）。"""

    def __init__(self, intervals: Sequence[MembershipInterval]) -> None:
        self._intervals: List[MembershipInterval] = list(intervals)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        ticker_col: str = "ticker",
        start_col: str = "start_date",
        end_col: str = "end_date",
    ) -> "PointInTimeUniverse":
        """从区间表构造 PIT 成分股管理器。

        表格式：ticker, start_date, end_date（end_date 为空/NaT 表示仍在池内）。
        """
        missing = [c for c in (ticker_col, start_col) if c not in df.columns]
        if missing:
            raise ValueError(f"成分股区间表缺少必需列: {missing}")

        intervals: List[MembershipInterval] = []
        has_end = end_col in df.columns
        for _, row in df.iterrows():
            tk = str(row[ticker_col]).strip().upper()
            if not tk:
                continue
            start_ts = pd.Timestamp(row[start_col])
            end_raw = row[end_col] if has_end else None
            end_ts = None if pd.isna(end_raw) or str(end_raw).strip() == "" else pd.Timestamp(end_raw)
            if end_ts is not None and end_ts < start_ts:
                raise ValueError(f"{tk} 的 end_date({end_ts}) 早于 start_date({start_ts})")
            intervals.append(MembershipInterval(ticker=tk, start_date=start_ts, end_date=end_ts))
        return cls(intervals)

    @classmethod
    def from_snapshot_dict(cls, snapshots: Dict[Any, Iterable[str]]) -> "PointInTimeUniverse":
        """从 {快照日期: [股票列表]}（类似 fja05680/sp500 时点快照）构造 PIT 管理器。"""
        if not snapshots:
            return cls([])
        ordered_dates = sorted(pd.Timestamp(d) for d in snapshots.keys())
        norm_snaps: Dict[pd.Timestamp, Set[str]] = {
            pd.Timestamp(d): {str(t).strip().upper() for t in tickers if str(t).strip()}
            for d, tickers in snapshots.items()
        }

        active_since: Dict[str, pd.Timestamp] = {}
        intervals: List[MembershipInterval] = []

        for idx, dt in enumerate(ordered_dates):
            cur = norm_snaps[dt]
            # 新增入池
            for tk in cur - set(active_since.keys()):
                active_since[tk] = dt
            # 剔除出池（在本次快照日之前一天结束）
            removed = set(active_since.keys()) - cur
            for tk in removed:
                start_dt = active_since.pop(tk)
                end_dt = dt - pd.Timedelta(days=1)
                if end_dt < start_dt:
                    end_dt = start_dt
                intervals.append(MembershipInterval(ticker=tk, start_date=start_dt, end_date=end_dt))

        for tk, start_dt in active_since.items():
            intervals.append(MembershipInterval(ticker=tk, start_date=start_dt, end_date=None))

        return cls(intervals)

    def members_as_of(self, as_of_date: Any) -> Set[str]:
        """返回在 as_of_date 当日真实在池的股票集合。"""
        dt = pd.Timestamp(as_of_date)
        return {
            iv.ticker
            for iv in self._intervals
            if iv.start_date <= dt and (iv.end_date is None or dt <= iv.end_date)
        }

    def build_mask(self, dates: pd.Index, tickers: pd.Index) -> pd.DataFrame:
        """生成 (dates × tickers) 布尔掩码矩阵，True 表示当日该标的真实在池。"""
        ts_dates = pd.DatetimeIndex(dates)
        norm_cols = [str(c).strip().upper() for c in tickers]
        mask = pd.DataFrame(False, index=ts_dates, columns=tickers)
        col_map: Dict[str, List[Any]] = {}
        for orig, norm in zip(tickers, norm_cols):
            col_map.setdefault(norm, []).append(orig)

        for iv in self._intervals:
            matched_cols = col_map.get(iv.ticker)
            if not matched_cols:
                continue
            cond = ts_dates >= iv.start_date
            if iv.end_date is not None:
                cond &= ts_dates <= iv.end_date
            if cond.any():
                for col in matched_cols:
                    mask.loc[cond, col] = True
        return mask


class PointInTimePanelLoader:
    """严格 PIT 面板加载器：截断未来日期、清洗全 NaN 脏日、可选应用 PIT 成分股掩码。"""

    def __init__(
        self,
        panel_df: pd.DataFrame,
        *,
        universe: Optional[PointInTimeUniverse] = None,
        drop_all_nan_dates: bool = True,
    ) -> None:
        if not isinstance(panel_df, pd.DataFrame) or panel_df.empty:
            raise ValueError("panel_df 必须是非空 DataFrame")
        df = panel_df.copy()
        df.index = pd.DatetimeIndex(df.index)
        df = df.sort_index()
        self._dropped_dirty_dates: List[str] = []
        if drop_all_nan_dates:
            all_nan_mask = df.isna().all(axis=1)
            if all_nan_mask.any():
                self._dropped_dirty_dates = [
                    d.strftime("%Y-%m-%d") for d in df.index[all_nan_mask]
                ]
                df = df.loc[~all_nan_mask]
        self._panel = df
        self._universe = universe

    @property
    def dropped_dirty_dates(self) -> List[str]:
        """自动清洗掉的全 NaN 脏交易日列表（例如已知的 2026-11-30）。"""
        return list(self._dropped_dirty_dates)

    def load_as_of(
        self,
        as_of_date: Any,
        *,
        lookback_days: Optional[int] = None,
        apply_pit_mask: bool = True,
    ) -> pd.DataFrame:
        """严格按 as_of_date 加载历史切片（绝不包含 as_of_date 之后的任何数据）。"""
        cutoff = pd.Timestamp(as_of_date)
        sliced = self._panel.loc[self._panel.index <= cutoff]
        if lookback_days is not None:
            if lookback_days < 1:
                raise ValueError("lookback_days 必须 >= 1")
            sliced = sliced.tail(int(lookback_days))
        sliced = sliced.copy()

        if apply_pit_mask and self._universe is not None and not sliced.empty:
            mask = self._universe.build_mask(sliced.index, sliced.columns)
            sliced = sliced.where(mask)

        return sliced


def check_no_lookahead(
    signal_fn: Callable[[pd.DataFrame], pd.DataFrame],
    prices_df: pd.DataFrame,
    *,
    cutoff_index: Optional[int] = None,
    seed: int = 42,
    atol: float = 1e-12,
) -> Dict[str, Any]:
    """Vibe-Trading 风格防前视（切点后扰动）自测。

    原理：对 prices_df 在 cutoff 之后的所有行注入大幅随机扰动，重新运行 signal_fn；
    若 signal_fn 不含未来函数，则 cutoff 及之前的所有信号必须与原输出逐元素完全一致。
    """
    if not isinstance(prices_df, pd.DataFrame) or len(prices_df) < 10:
        raise ValueError("prices_df 至少需要 10 行才能执行防前视检验")

    n = len(prices_df)
    cut = int(n * 0.6) if cutoff_index is None else int(cutoff_index)
    if cut < 3 or cut >= n - 2:
        raise ValueError(f"cutoff_index={cut} 超出合理范围 [3, {n - 3}]")

    prices = prices_df.astype(float)
    future = prices.iloc[cut:].to_numpy()
    if not np.any(np.isfinite(future) & (future != 0.0)):
        return {
            "passed": False,
            "cutoff_index": cut,
            "max_abs_diff": 0.0,
            "mismatched_cells": 0,
            "detail": "切点后没有可扰动的有效价格，证据不足。",
        }

    base_out = signal_fn(prices.copy())
    perturbed = prices.copy()
    rng = np.random.default_rng(seed)
    multipliers = rng.uniform(0.5, 1.8, size=future.shape)
    perturbed.iloc[cut:] = future * multipliers
    pert_out = signal_fn(perturbed)

    base_pre = base_out.iloc[:cut]
    pert_pre = pert_out.iloc[:cut]

    if not base_pre.index.equals(pert_pre.index) or not base_pre.columns.equals(pert_pre.columns):
        return {
            "passed": False,
            "cutoff_index": cut,
            "max_abs_diff": float("inf"),
            "mismatched_cells": -1,
            "detail": "切点前输出的交易日或标的标签发生变化。",
        }

    b_arr = base_pre.to_numpy(dtype=float)
    p_arr = pert_pre.to_numpy(dtype=float)
    both_nan = np.isnan(b_arr) & np.isnan(p_arr)
    equal_or_close = both_nan | (
        np.isfinite(b_arr) & np.isfinite(p_arr) & (np.abs(b_arr - p_arr) <= atol)
    )
    mismatched = int(np.sum(~equal_or_close))

    valid_diff = np.where(both_nan, 0.0, np.abs(b_arr - p_arr))
    finite_diff = valid_diff[np.isfinite(valid_diff)]
    max_diff = float(finite_diff.max()) if finite_diff.size else (0.0 if mismatched == 0 else float("inf"))

    comparable_cells = int(np.sum(np.isfinite(b_arr) & np.isfinite(p_arr)))
    passed = mismatched == 0 and comparable_cells > 0
    if comparable_cells == 0 and mismatched == 0:
        detail = "切点前没有可比较的有效信号，证据不足。"
    elif passed:
        detail = "通过：切点后极端扰动对切点前信号零影响（无前视泄露）。"
    else:
        detail = f"失败：检测到 {mismatched} 个切点前单元格受未来数据影响（最大偏差 {max_diff:.6g}）。"
    return {
        "passed": passed,
        "cutoff_index": cut,
        "cutoff_date": str(prices_df.index[cut - 1]),
        "max_abs_diff": max_diff,
        "mismatched_cells": mismatched,
        "detail": detail,
    }
