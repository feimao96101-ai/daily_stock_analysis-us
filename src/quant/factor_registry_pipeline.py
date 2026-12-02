# -*- coding: utf-8 -*-
"""第 2 期：287 个 Vibe-Trading 因子 + 158 个 DSA Alpha158 全量注册与逐个验 IC 流水线。

核心原则（按 HANDOFF.md 与用户指示）：
1. 全量进 `data/quant.db` 的 `factor_registry` 表（绝不碰 `data/stock_analysis.db`）。
2. IC 门禁（默认 |RankIC| >= 0.02 且 |Newey-West t| >= 2.0）只拦截选股资格（`screening_eligible`），
   未通过或缺基本面列的因子同样完整留档。
3. DSA Alpha158 强制 `role='profile_only'` 且 `screening_eligible=0`（仅作画像，不进选股）。
4. 日线加载严格剔除全 NaN 脏交易日（如已知的 `2026-11-30`），远期收益严格滞后防前视。
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import sys
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.quant.alpha158 import FEATURE_NAMES as ALPHA158_FEATURE_NAMES, compute_alpha158
from src.quant.minute_adapter import DEFAULT_MINUTE_PARQUET_DIR, MinuteParquetAdapter
from src.quant.pit import PointInTimePanelLoader
from src.quant.quant_db import DEFAULT_QUANT_DB_PATH, QuantDatabase
from src.quant.validation import evaluate_factor_alphalens, evaluate_validation_gate


DEFAULT_SP500_PARQUET = Path(__file__).resolve().parents[2] / "data" / "us_daily" / "sp500_daily_3y.parquet"
DEFAULT_VIBE_ALPHAS_DIR = Path(
    os.environ.get(
        "DSA_VIBE_ALPHAS_DIR",
        "/Users/feimao/quant-trading-platform/research/external/vibe_trading_alphas",
    )
)
VIBE_US_FAMILIES: Tuple[str, ...] = ("academic", "alpha101", "fundamental", "qlib158")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mount_vibe_factors_namespace(vibe_root: Path) -> Path:
    """将外部 vibe_trading_alphas/factors 动态挂载为 `src.factors` 命名空间。"""
    factors_dir = vibe_root / "factors"
    if not factors_dir.is_dir():
        raise FileNotFoundError(f"未找到 Vibe-Trading 因子目录: {factors_dir}")

    if "src.factors" not in sys.modules:
        pkg = types.ModuleType("src.factors")
        pkg.__path__ = [str(factors_dir)]  # type: ignore[attr-defined]
        sys.modules["src.factors"] = pkg

    # 为 src.factors._backend 提供无外部配置依赖的轻量兼容模块（避免冲突 DSA 的 src/config.py）
    if "src.factors._backend" not in sys.modules:
        from numpy.lib.stride_tricks import sliding_window_view

        backend_mod = types.ModuleType("src.factors._backend")
        try:
            import bottleneck as _bn  # type: ignore[import-not-found]

            backend_mod.HAS_BOTTLENECK = True  # type: ignore[attr-defined]
            backend_mod.bn = _bn  # type: ignore[attr-defined]
        except ImportError:
            backend_mod.HAS_BOTTLENECK = False  # type: ignore[attr-defined]
            backend_mod.bn = None  # type: ignore[attr-defined]
        backend_mod.sliding_window_view = sliding_window_view  # type: ignore[attr-defined]
        sys.modules["src.factors._backend"] = backend_mod

    # 加载 base，供各 zoo 因子 `from src.factors.base import ...`
    full_name = "src.factors.base"
    if full_name not in sys.modules:
        mod_path = factors_dir / "base.py"
        spec = importlib.util.spec_from_file_location(full_name, str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载 {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)

    return factors_dir


def load_sp500_daily_panel(
    parquet_path: Optional[Path | str] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, List[str]]:
    """加载 sp500_daily_3y.parquet，严格区分普通收盘价与连续复权收盘价口径。

    口径原则（严禁混用价格口径）：
    - 因子研究、收益率与均线计算必须使用连续复权序列（adj_close），不得将缺失的 adj_close
      直接填充为普通 close，否则遇到分红或拆股会破坏序列连续性；
    - 增量源（Massive grouped daily）暂缺 adj_close 时，保留普通收盘价在 panel["close_raw"]
      与 panel["freshness"] 中，并将这些日期标记为 pending_adj_close_dates（待回补）；
    - 仅当某交易日 close 与 adj_close 同时全为 NaN 时，才记为 all_nan_dirty_dates（真正脏日）。
    """
    path = Path(parquet_path) if parquet_path is not None else DEFAULT_SP500_PARQUET
    if not path.is_file():
        raise FileNotFoundError(f"未找到日线 parquet 文件: {path}")

    raw = pd.read_parquet(path)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw["code"] = raw["code"].astype(str).str.strip().str.upper()

    has_adj = "adj_close" in raw.columns
    close_raw_all = raw.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close_valid_dates = close_raw_all.dropna(how="all").index
    close_raw_all = close_raw_all.loc[close_valid_dates]

    if has_adj:
        both_nan_by_date = raw.groupby("date").apply(
            lambda g: bool(g["close"].isna().all() and g["adj_close"].isna().all()),
            include_groups=False,
        )
        pending_mask = raw["close"].notna() & raw["adj_close"].isna()
        pending_adj_dates = sorted(
            pd.Timestamp(d).strftime("%Y-%m-%d") for d in raw.loc[pending_mask, "date"].dropna().unique()
        )
        adj_close_wide = raw.pivot_table(
            index="date", columns="code", values="adj_close", aggfunc="last", dropna=False
        )
    else:
        both_nan_by_date = raw.groupby("date")["close"].apply(lambda s: bool(s.isna().all()))
        pending_adj_dates = sorted(
            pd.Timestamp(d).strftime("%Y-%m-%d") for d in raw.loc[raw["close"].notna(), "date"].dropna().unique()
        )
        # 整个 adj_close 列缺失时，严禁把普通 close 混入复权价面板
        adj_close_wide = pd.DataFrame(
            index=pd.DatetimeIndex([], name="date"),
            columns=close_raw_all.columns,
            dtype=np.float64,
        )

    all_nan_dirty_dates = sorted(
        pd.Timestamp(d).strftime("%Y-%m-%d") for d, is_nan in both_nan_by_date.items() if is_nan
    )

    if adj_close_wide.empty or adj_close_wide.dropna(how="all").empty:
        valid_adj_dates = pd.DatetimeIndex([], name="date")
    else:
        # 连续复权面板仅保留 adj_close 有效的交易日（严禁把缺失 adj_close 填成普通 close）
        pit_loader = PointInTimePanelLoader(adj_close_wide, drop_all_nan_dates=True)
        valid_adj_dates = pit_loader.load_as_of(adj_close_wide.index.max()).index

    raw_adj_clean = raw[raw["date"].isin(valid_adj_dates)].copy()

    if len(valid_adj_dates) == 0:
        empty_wide = pd.DataFrame(
            index=pd.DatetimeIndex([], name="date"),
            columns=close_raw_all.columns,
            dtype=np.float64,
        )
        adj_close = empty_wide.copy()
        open_w = empty_wide.copy()
        high_w = empty_wide.copy()
        low_w = empty_wide.copy()
        vol_w = empty_wide.copy()
        vwap_w = empty_wide.copy()
        ret_w = empty_wide.copy()
        amt_w = empty_wide.copy()
    else:
        close_raw_aligned = raw_adj_clean.pivot_table(
            index="date", columns="code", values="close", aggfunc="last"
        ).loc[valid_adj_dates]
        adj_close = adj_close_wide.loc[valid_adj_dates]
        # 按 adj_close / close 复权因子同步复权 OHLC，保持拆股分红口径严格一致
        adj_ratio = (adj_close / close_raw_aligned.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)

        open_w = raw_adj_clean.pivot_table(index="date", columns="code", values="open", aggfunc="last").loc[valid_adj_dates] * adj_ratio
        high_w = raw_adj_clean.pivot_table(index="date", columns="code", values="high", aggfunc="last").loc[valid_adj_dates] * adj_ratio
        low_w = raw_adj_clean.pivot_table(index="date", columns="code", values="low", aggfunc="last").loc[valid_adj_dates] * adj_ratio
        vol_w = raw_adj_clean.pivot_table(index="date", columns="code", values="volume", aggfunc="last").loc[valid_adj_dates]
        vwap_w = (high_w + low_w + adj_close) / 3.0
        ret_w = adj_close.pct_change(fill_method=None)
        amt_w = adj_close * vol_w

    sector_source = raw_adj_clean if not raw_adj_clean.empty else raw
    sector_map = (
        sector_source.dropna(subset=["sector"])
        .groupby("code")["sector"]
        .last()
        .to_dict()
        if "sector" in sector_source.columns
        else {}
    )
    sector_series = pd.Series({c: sector_map.get(c, "Unknown") for c in close_raw_all.columns})

    adj_available = not adj_close.empty
    insufficient_reason: Optional[str] = None
    if not has_adj:
        insufficient_reason = "缺少 adj_close 复权收盘价列，严禁将普通收盘价混作复权价进入因子验证"
    elif not adj_available:
        insufficient_reason = "adj_close 复权收盘价全部为空，复权因子数据不足"

    freshness = {
        "close_date_start": str(close_raw_all.index.min())[:10] if not close_raw_all.empty else None,
        "close_date_end": str(close_raw_all.index.max())[:10] if not close_raw_all.empty else None,
        "adj_close_column_present": has_adj,
        "adj_close_available": adj_available,
        "adj_close_date_start": str(adj_close.index.min())[:10] if adj_available else None,
        "adj_close_date_end": str(adj_close.index.max())[:10] if adj_available else None,
        "pending_adj_close_dates": pending_adj_dates,
        "pending_backfill_fields": ["adj_close"] if pending_adj_dates else [],
        "all_nan_dirty_dates": all_nan_dirty_dates,
        "insufficient_adj_close_reason": insufficient_reason,
    }

    panel: Dict[str, Any] = {
        "open": open_w.astype(np.float64),
        "high": high_w.astype(np.float64),
        "low": low_w.astype(np.float64),
        "close": adj_close.astype(np.float64),
        "adj_close": adj_close.astype(np.float64),
        "close_raw": close_raw_all.astype(np.float64),
        "volume": vol_w.astype(np.float64),
        "vwap": vwap_w.astype(np.float64),
        "returns": ret_w.astype(np.float64),
        "amount": amt_w.astype(np.float64),
        "sector": sector_series,
        "freshness": freshness,
    }
    return panel, raw_adj_clean, all_nan_dirty_dates


def sync_sp500_manifest(
    db: QuantDatabase,
    parquet_path: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """轻量刷新 data_manifest 中的 sp500_daily_3y 元信息（分别记录普通收盘价与复权价有效日期）。"""
    path = Path(parquet_path) if parquet_path is not None else DEFAULT_SP500_PARQUET
    if not path.is_file():
        return None
    stat = path.stat()
    cols = ["date", "code", "close", "adj_close"]
    try:
        raw = pd.read_parquet(path, columns=cols)
    except Exception:
        raw = pd.read_parquet(path)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    has_adj = "adj_close" in raw.columns

    close_valid = raw[raw["close"].notna()]
    adj_valid = raw[raw["adj_close"].notna()] if has_adj else raw.iloc[0:0]

    if has_adj:
        pending_mask = raw["close"].notna() & raw["adj_close"].isna()
        pending_adj_dates = sorted(
            pd.Timestamp(d).strftime("%Y-%m-%d") for d in raw.loc[pending_mask, "date"].dropna().unique()
        )
        both_nan = raw.groupby("date").apply(
            lambda g: bool(g["close"].isna().all() and g["adj_close"].isna().all()),
            include_groups=False,
        )
    else:
        pending_adj_dates = sorted(
            pd.Timestamp(d).strftime("%Y-%m-%d") for d in close_valid["date"].dropna().unique()
        )
        both_nan = raw.groupby("date")["close"].apply(lambda s: bool(s.isna().all()))

    dirty_dates = sorted(pd.Timestamp(d).strftime("%Y-%m-%d") for d, is_nan in both_nan.items() if is_nan)
    valid = raw[~raw["date"].dt.strftime("%Y-%m-%d").isin(dirty_dates)]
    if valid.empty:
        return None

    close_start = str(close_valid["date"].min())[:10] if not close_valid.empty else None
    close_end = str(close_valid["date"].max())[:10] if not close_valid.empty else None
    adj_start = str(adj_valid["date"].min())[:10] if not adj_valid.empty else None
    adj_end = str(adj_valid["date"].max())[:10] if not adj_valid.empty else None

    record = {
        "dataset_id": "sp500_daily_3y",
        "name": "S&P 500 3年日线 OHLCV（分口径：普通收盘价 / 复权价）",
        "kind": "daily_ohlcv",
        "path": str(path),
        "file_size_bytes": int(stat.st_size),
        "row_count": int(len(valid)),
        "ticker_count": int(valid["code"].nunique()),
        "date_start": close_start,
        "date_end": close_end,
        "dirty_dates": dirty_dates,
        "meta": {
            "note": "普通收盘价与复权收盘价严格分口径记录，缺失复权价不直接用普通收盘价填充",
            "trading_days": int(valid["date"].nunique()),
            "close_date_start": close_start,
            "close_date_end": close_end,
            "adj_close_date_start": adj_start,
            "adj_close_date_end": adj_end,
            "pending_adj_close_dates": pending_adj_dates,
            "pending_backfill_fields": ["adj_close"] if pending_adj_dates else [],
            "all_nan_dirty_dates": dirty_dates,
        },
    }
    db.upsert_data_manifest(record)
    return record


def discover_vibe_trading_factors(vibe_root: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """发现并列出全部美股可用 Vibe-Trading 因子（academic 12 + alpha101 101 + fundamental 20 + qlib158 154 = 287）。"""
    root = Path(vibe_root) if vibe_root is not None else DEFAULT_VIBE_ALPHAS_DIR
    factors_dir = _mount_vibe_factors_namespace(root)
    zoo_dir = factors_dir / "zoo"

    specs: List[Dict[str, Any]] = []
    for fam in VIBE_US_FAMILIES:
        fam_dir = zoo_dir / fam
        if not fam_dir.is_dir():
            continue
        for py_file in sorted(fam_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            mod_name = f"src.factors.zoo.{fam}.{py_file.stem}"
            spec = importlib.util.spec_from_file_location(mod_name, str(py_file))
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            meta = dict(getattr(mod, "__alpha_meta__", {}) or {})
            factor_id = str(meta.get("id") or f"{fam}_{py_file.stem}")
            specs.append(
                {
                    "factor_id": factor_id,
                    "name": str(meta.get("nickname") or factor_id),
                    "source": f"vibe_{fam}",
                    "family": fam,
                    "module": mod,
                    "module_path": str(py_file),
                    "meta": meta,
                }
            )
    return specs


def _evaluate_and_store_single_factor(
    db: QuantDatabase,
    *,
    factor_id: str,
    name: str,
    source: str,
    family: str,
    role: str,
    factor_df: pd.DataFrame,
    forward_returns: pd.DataFrame,
    horizon_days: int,
    dataset_id: str,
    columns_required: Sequence[str],
    meta: Dict[str, Any],
    min_abs_rank_ic: float,
    min_abs_ic_tstat: float,
    min_cross_section: int,
) -> Dict[str, Any]:
    clean_df = factor_df.replace([np.inf, -np.inf], np.nan)
    report = evaluate_factor_alphalens(
        clean_df,
        forward_returns,
        n_quantiles=5,
        min_cross_section=min_cross_section,
    )
    gate = evaluate_validation_gate(
        engine="alphalens_validation_v1",
        validation_scope="factor",
        factor_report=report,
        min_abs_rank_ic=min_abs_rank_ic,
        min_abs_ic_tstat=min_abs_ic_tstat,
    )
    ic_passed = bool(gate["passed"])
    ic_status = "passed" if ic_passed else "failed"
    eligible = False if role == "profile_only" else ic_passed
    note = (
        "Alpha158 强制仅作画像（不进选股）"
        if role == "profile_only"
        else ("通过 Alphalens IC 门禁，可进入选股候选" if eligible else "未通过 IC 门禁，仅留档不进选股")
    )

    rec = {
        "factor_id": factor_id,
        "name": name,
        "source": source,
        "family": family,
        "role": role,
        "ic_status": ic_status,
        "screening_eligible": eligible,
        "eval_horizon_days": horizon_days,
        "n_periods": report["n_periods"],
        "pearson_ic_mean": report["pearson_ic_mean"],
        "rank_ic_mean": report["rank_ic_mean"],
        "rank_ic_std": report["rank_ic_std"],
        "rank_icir": report["rank_icir"],
        "rank_ic_nw_tstat": report["rank_ic_nw_tstat"],
        "top_minus_bottom_mean": report["top_minus_bottom_mean"],
        "quantile_monotonicity": report["quantile_monotonicity"],
        "top_quantile_turnover_mean": report["top_quantile_turnover_mean"],
        "columns_required": list(columns_required),
        "note": note,
        "meta": meta,
        "validated_at": _utc_now_iso(),
    }
    db.upsert_factor(rec)
    db.record_validation_run(
        target_type="factor",
        target_id=factor_id,
        engine="alphalens_validation_v1",
        stage=gate["stage"],
        verdict=gate["verdict"],
        passed=ic_passed,
        horizon_days=horizon_days,
        dataset_id=dataset_id,
        metrics=report,
        gate=gate,
    )
    return rec


def run_full_factor_registration_and_ic(
    *,
    db_path: Optional[Path | str] = None,
    sp500_parquet: Optional[Path | str] = None,
    vibe_alphas_dir: Optional[Path | str] = None,
    minute_parquet_dir: Optional[Path | str] = None,
    horizon_days: int = 5,
    min_abs_rank_ic: float = 0.02,
    min_abs_ic_tstat: float = 2.0,
    min_cross_section: int = 30,
    include_alpha158: bool = True,
    max_vibe_factors: Optional[int] = None,
) -> Dict[str, Any]:
    """执行第 2 期全量因子登记与逐个 IC 验证，并刷新 data_manifest。"""
    db = QuantDatabase(db_path or DEFAULT_QUANT_DB_PATH)
    daily_path = Path(sp500_parquet) if sp500_parquet is not None else DEFAULT_SP500_PARQUET
    vibe_root = Path(vibe_alphas_dir) if vibe_alphas_dir is not None else DEFAULT_VIBE_ALPHAS_DIR
    minute_dir = Path(minute_parquet_dir) if minute_parquet_dir is not None else DEFAULT_MINUTE_PARQUET_DIR

    panel, raw_clean, dirty_dates = load_sp500_daily_panel(daily_path)
    adj_close = panel["adj_close"]
    if adj_close.empty or not panel.get("freshness", {}).get("adj_close_available", False):
        reason = panel.get("freshness", {}).get("insufficient_adj_close_reason") or "复权收盘价（adj_close）数据不足"
        raise ValueError(reason)
    # 严格防前视：t 日因子匹配 prices[t+horizon] / prices[t] - 1
    forward_returns = adj_close.shift(-horizon_days) / adj_close - 1.0
    dataset_id = f"sp500_daily_3y_{horizon_days}d"

    # 1. 登记 data_manifest（日线、1 分钟、287 因子源）
    db.upsert_data_manifest(
        {
            "dataset_id": "sp500_daily_3y",
            "name": "S&P 500 3年日线 OHLCV（清洗脏日后）",
            "kind": "daily_ohlcv",
            "path": str(daily_path),
            "file_size_bytes": daily_path.stat().st_size,
            "row_count": int(len(raw_clean)),
            "ticker_count": int(adj_close.shape[1]),
            "date_start": str(adj_close.index.min())[:10],
            "date_end": str(adj_close.index.max())[:10],
            "dirty_dates": dirty_dates,
            "meta": {"note": "已自动排除全 NaN 脏日", "trading_days": int(adj_close.shape[0])},
        }
    )

    minute_adapter = MinuteParquetAdapter(minute_dir)
    min_manifest = minute_adapter.inspect_manifest()
    if min_manifest.get("available"):
        db.upsert_data_manifest(
            {
                "dataset_id": "us_1m_ohlcv",
                "name": "美股 1 分钟 OHLCV Parquet（FinRL 源）",
                "kind": "minute_ohlcv",
                "path": str(minute_dir),
                "file_size_bytes": min_manifest["file_size_bytes"],
                "row_count": min_manifest["row_count"],
                "ticker_count": 22057,  # 2026-03 实测已核实值
                "date_start": min_manifest["date_start"],
                "date_end": min_manifest["date_end"],
                "dirty_dates": [],
                "meta": {"files": min_manifest["files"], "dedup_note": "适配器查询时自动按(ticker,timestamp)去重"},
            }
        )

    vibe_specs = discover_vibe_trading_factors(vibe_root)
    db.upsert_data_manifest(
        {
            "dataset_id": "vibe_trading_alphas_us",
            "name": "Vibe-Trading 美股可用预建因子库（287 个）",
            "kind": "factor_zoo",
            "path": str(vibe_root),
            "file_size_bytes": sum(p.stat().st_size for p in vibe_root.rglob("*.py")),
            "row_count": len(vibe_specs),
            "ticker_count": None,
            "date_start": None,
            "date_end": None,
            "dirty_dates": [],
            "meta": {"families": list(VIBE_US_FAMILIES)},
        }
    )

    if max_vibe_factors is not None:
        vibe_specs = vibe_specs[: int(max_vibe_factors)]

    available_keys = set(panel.keys())
    counts = {"passed": 0, "failed": 0, "missing_required_columns": 0, "error": 0}

    # 2. 逐个登记并验证 287 个 Vibe-Trading 因子
    for spec in vibe_specs:
        fid = spec["factor_id"]
        meta = spec["meta"]
        cols_req = list(meta.get("columns_required", []) or [])
        missing_cols = [c for c in cols_req if c not in available_keys]
        if missing_cols:
            db.upsert_factor(
                {
                    "factor_id": fid,
                    "name": spec["name"],
                    "source": spec["source"],
                    "family": spec["family"],
                    "role": "candidate_signal",
                    "ic_status": "missing_required_columns",
                    "screening_eligible": False,
                    "eval_horizon_days": horizon_days,
                    "columns_required": cols_req,
                    "note": f"当前日线 OHLCV 面板缺少必需列: {missing_cols}，暂不进选股",
                    "meta": {"module_path": spec["module_path"], "theme": meta.get("theme", [])},
                    "validated_at": _utc_now_iso(),
                }
            )
            counts["missing_required_columns"] += 1
            continue

        try:
            compute_fn = getattr(spec["module"], "compute")
            f_df = compute_fn(panel)
            if not isinstance(f_df, pd.DataFrame):
                raise ValueError(f"compute() 返回类型非 DataFrame: {type(f_df)}")
            rec = _evaluate_and_store_single_factor(
                db,
                factor_id=fid,
                name=spec["name"],
                source=spec["source"],
                family=spec["family"],
                role="candidate_signal",
                factor_df=f_df,
                forward_returns=forward_returns,
                horizon_days=horizon_days,
                dataset_id=dataset_id,
                columns_required=cols_req,
                meta={"module_path": spec["module_path"], "theme": meta.get("theme", [])},
                min_abs_rank_ic=min_abs_rank_ic,
                min_abs_ic_tstat=min_abs_ic_tstat,
                min_cross_section=min_cross_section,
            )
            counts[rec["ic_status"]] += 1
        except Exception as exc:
            db.upsert_factor(
                {
                    "factor_id": fid,
                    "name": spec["name"],
                    "source": spec["source"],
                    "family": spec["family"],
                    "role": "candidate_signal",
                    "ic_status": "error",
                    "screening_eligible": False,
                    "eval_horizon_days": horizon_days,
                    "columns_required": cols_req,
                    "note": f"计算或验证失败: {type(exc).__name__}: {str(exc)[:180]}",
                    "meta": {"module_path": spec["module_path"]},
                    "validated_at": _utc_now_iso(),
                }
            )
            db.record_validation_run(
                target_type="factor",
                target_id=fid,
                engine="alphalens_validation_v1",
                stage="error",
                verdict="error",
                passed=False,
                horizon_days=horizon_days,
                dataset_id=dataset_id,
                metrics={"error": f"{type(exc).__name__}: {exc}"},
            )
            counts["error"] += 1

    # 3. 逐个登记并验证 158 个 DSA Alpha158 因子（强制 role='profile_only'，screening_eligible=0）
    alpha158_count = 0
    if include_alpha158:
        # 按股票计算 158 特征，再拼装成 158 张宽表
        per_feature: Dict[str, Dict[str, pd.Series]] = {fname: {} for fname in ALPHA158_FEATURE_NAMES}
        for code, grp in raw_clean.groupby("code", sort=False):
            g = grp.sort_values("date").set_index("date")
            if len(g) < 65:
                continue
            ohlcv = pd.DataFrame(
                {
                    "open": panel["open"][code].loc[g.index],
                    "high": panel["high"][code].loc[g.index],
                    "low": panel["low"][code].loc[g.index],
                    "close": panel["close"][code].loc[g.index],
                    "volume": panel["volume"][code].loc[g.index],
                },
                index=g.index,
            )
            feats = compute_alpha158(ohlcv)
            for fname in ALPHA158_FEATURE_NAMES:
                if fname in feats.columns:
                    per_feature[fname][code] = feats[fname]

        for fname in ALPHA158_FEATURE_NAMES:
            fid = f"dsa_alpha158_{fname.lower()}"
            series_map = per_feature.get(fname, {})
            if not series_map:
                continue
            f_wide = pd.DataFrame(series_map).reindex(index=adj_close.index, columns=adj_close.columns)
            try:
                rec = _evaluate_and_store_single_factor(
                    db,
                    factor_id=fid,
                    name=f"DSA Alpha158 {fname}",
                    source="dsa_alpha158",
                    family="alpha158",
                    role="profile_only",  # 硬规则：仅作画像，不进选股
                    factor_df=f_wide,
                    forward_returns=forward_returns,
                    horizon_days=horizon_days,
                    dataset_id=dataset_id,
                    columns_required=["open", "high", "low", "close", "volume"],
                    meta={"original_feature": fname, "policy": "profile_only_not_for_screening"},
                    min_abs_rank_ic=min_abs_rank_ic,
                    min_abs_ic_tstat=min_abs_ic_tstat,
                    min_cross_section=min_cross_section,
                )
                counts[rec["ic_status"]] += 1
                alpha158_count += 1
            except Exception as exc:
                db.upsert_factor(
                    {
                        "factor_id": fid,
                        "name": f"DSA Alpha158 {fname}",
                        "source": "dsa_alpha158",
                        "family": "alpha158",
                        "role": "profile_only",
                        "ic_status": "error",
                        "screening_eligible": False,
                        "eval_horizon_days": horizon_days,
                        "columns_required": ["open", "high", "low", "close", "volume"],
                        "note": f"Alpha158 画像验证失败: {type(exc).__name__}: {str(exc)[:180]}",
                        "meta": {"original_feature": fname},
                        "validated_at": _utc_now_iso(),
                    }
                )
                counts["error"] += 1
                alpha158_count += 1

    summary = db.get_registry_summary()
    return {
        "db_path": str(db.db_path),
        "tables": db.list_tables(),
        "dirty_dates_excluded": dirty_dates,
        "horizon_days": horizon_days,
        "vibe_factors_processed": len(vibe_specs),
        "alpha158_factors_processed": alpha158_count,
        "run_counts": counts,
        "registry_summary": summary,
    }


if __name__ == "__main__":
    import json

    result = run_full_factor_registration_and_ic()
    print(json.dumps(result, ensure_ascii=False, indent=2))
