# -*- coding: utf-8 -*-
"""美股 1 分钟 OHLCV Parquet 适配器（第 2 期）。

特点：
- 使用 pyarrow.dataset 谓词下推（predicate pushdown），按 ticker 与时间窗口读取，
  避免将 3,438 万行全量读入内存。
- 自动对 (ticker, timestamp) 去重（已知 2026-03 样本含 424 行重复）并按时间升序排列。
- 支持 1min / 5min / 15min / 30min / 60min / 1D 重采样聚合。
- 提供数据集清单摘要，直接登记到 data/quant.db 的 data_manifest 表。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq


DEFAULT_MINUTE_PARQUET_DIR = Path(
    os.environ.get(
        "DSA_MINUTE_PARQUET_DIR",
        "/Users/feimao/quant-trading-platform/research/external/us_1m_ohlcv",
    )
)

SUPPORTED_RESAMPLE_RULES: Dict[str, str] = {
    "1m": "1min",
    "1min": "1min",
    "5m": "5min",
    "5min": "5min",
    "15m": "15min",
    "15min": "15min",
    "30m": "30min",
    "30min": "30min",
    "60m": "60min",
    "1h": "60min",
    "1d": "1D",
    "1D": "1D",
}


class MinuteParquetAdapter:
    """美股 1 分钟 OHLCV Parquet 只读适配器。"""

    def __init__(self, data_dir: Optional[Path | str] = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_MINUTE_PARQUET_DIR

    def list_parquet_files(self) -> List[Path]:
        if not self.data_dir.exists():
            return []
        if self.data_dir.is_file() and self.data_dir.suffix == ".parquet":
            return [self.data_dir]
        return sorted(p for p in self.data_dir.glob("*.parquet") if p.is_file())

    def inspect_manifest(self) -> Dict[str, Any]:
        """不加载全量数据，仅通过 Parquet 元数据返回数据集清单信息。"""
        files = self.list_parquet_files()
        if not files:
            return {
                "available": False,
                "path": str(self.data_dir),
                "file_count": 0,
                "file_size_bytes": 0,
                "row_count": 0,
                "files": [],
            }

        total_size = 0
        total_rows = 0
        file_infos: List[Dict[str, Any]] = []
        min_ts: Optional[pd.Timestamp] = None
        max_ts: Optional[pd.Timestamp] = None

        for fp in files:
            sz = fp.stat().st_size
            pf = pq.ParquetFile(fp)
            n_rows = int(pf.metadata.num_rows)
            total_size += sz
            total_rows += n_rows

            # 从 row group statistics 读取时间范围（零全表扫描）
            ts_col_idx = pf.schema_arrow.get_field_index("timestamp")
            f_min = None
            f_max = None
            if ts_col_idx >= 0:
                for rg_i in range(pf.num_row_groups):
                    stats = pf.metadata.row_group(rg_i).column(ts_col_idx).statistics
                    if stats is not None and stats.has_min_max:
                        rg_min = pd.Timestamp(stats.min)
                        rg_max = pd.Timestamp(stats.max)
                        f_min = rg_min if f_min is None or rg_min < f_min else f_min
                        f_max = rg_max if f_max is None or rg_max > f_max else f_max
            if f_min is not None:
                min_ts = f_min if min_ts is None or f_min < min_ts else min_ts
            if f_max is not None:
                max_ts = f_max if max_ts is None or f_max > max_ts else max_ts

            file_infos.append(
                {
                    "name": fp.name,
                    "size_bytes": sz,
                    "row_count": n_rows,
                    "row_groups": pf.num_row_groups,
                    "date_start": f_min.isoformat() if f_min is not None else None,
                    "date_end": f_max.isoformat() if f_max is not None else None,
                }
            )

        return {
            "available": True,
            "path": str(self.data_dir),
            "file_count": len(files),
            "file_size_bytes": total_size,
            "row_count": total_rows,
            "date_start": min_ts.isoformat() if min_ts is not None else None,
            "date_end": max_ts.isoformat() if max_ts is not None else None,
            "files": file_infos,
        }

    def load_bars(
        self,
        tickers: str | Sequence[str],
        *,
        start: Optional[str | pd.Timestamp] = None,
        end: Optional[str | pd.Timestamp] = None,
        resample: str = "1min",
        deduplicate: bool = True,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """按标的与可选时间窗口加载 1 分钟（或重采样）OHLCV DataFrame。

        返回列：['timestamp', 'ticker', 'open', 'high', 'low', 'close', 'volume']。
        """
        files = self.list_parquet_files()
        if not files:
            raise FileNotFoundError(f"未在 {self.data_dir} 找到 1 分钟 parquet 文件")

        rule = SUPPORTED_RESAMPLE_RULES.get(resample)
        if rule is None:
            raise ValueError(
                f"不支持的 resample='{resample}'，可选：{sorted(SUPPORTED_RESAMPLE_RULES.keys())}"
            )

        if isinstance(tickers, str):
            norm_tickers = [tickers.strip().upper()]
        else:
            norm_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
        if not norm_tickers:
            raise ValueError("tickers 不能为空")

        dataset = ds.dataset([str(p) for p in files], format="parquet")
        expr = pc.field("ticker").isin(norm_tickers)

        if start is not None:
            start_ts = pd.Timestamp(start)
            if start_ts.tzinfo is None:
                start_ts = start_ts.tz_localize("UTC")
            else:
                start_ts = start_ts.tz_convert("UTC")
            expr = expr & (pc.field("timestamp") >= start_ts)

        if end is not None:
            end_ts = pd.Timestamp(end)
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
            else:
                end_ts = end_ts.tz_convert("UTC")
            expr = expr & (pc.field("timestamp") <= end_ts)

        cols = ["timestamp", "ticker", "open", "high", "low", "close", "volume"]
        table = dataset.to_table(columns=cols, filter=expr)
        df = table.to_pandas()
        if df.empty:
            return pd.DataFrame(columns=cols)

        df = df.sort_values(["ticker", "timestamp"], kind="mergesort")
        if deduplicate:
            df = df.drop_duplicates(subset=["ticker", "timestamp"], keep="last")

        if rule != "1min":
            resampled_parts: List[pd.DataFrame] = []
            for tk, grp in df.groupby("ticker", sort=False):
                g = grp.set_index("timestamp")[["open", "high", "low", "close", "volume"]]
                agg = (
                    g.resample(rule)
                    .agg(
                        {
                            "open": "first",
                            "high": "max",
                            "low": "min",
                            "close": "last",
                            "volume": "sum",
                        }
                    )
                    .dropna(subset=["open", "close"])
                    .reset_index()
                )
                agg.insert(1, "ticker", tk)
                resampled_parts.append(agg)
            df = pd.concat(resampled_parts, ignore_index=True) if resampled_parts else pd.DataFrame(columns=cols)

        df = df.reset_index(drop=True)
        if limit is not None and limit > 0 and len(df) > limit:
            df = df.tail(int(limit)).reset_index(drop=True)
        return df[cols]
