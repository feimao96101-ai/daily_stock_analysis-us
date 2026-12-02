# -*- coding: utf-8 -*-
"""Alpha158 量化因子服务（与 LLM 报告并排展示的第二条腿）。

- 数据：复用项目现有 data_provider（美股走 yfinance），取最近 ~140 个交易日。
- 因子：src/quant/alpha158.py 的 158 个 Alpha158 因子，口径与 Qlib Alpha158DL 一致。
- 模型：scripts/train_alpha158.py 离线训练的 LightGBM（walk-forward 验证）。
- 若模型文件不存在，返回 available=False，前端只显示提示，不影响 LLM 报告。
"""

from __future__ import annotations

import json
import logging
import os
import time
from bisect import bisect_left
from threading import Lock
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from data_provider.us_index_mapping import is_us_stock_code
from src.quant.alpha158 import CATEGORY_LABELS, CATEGORY_OF, FEATURE_NAMES, compute_alpha158

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = os.path.join("data", "quant_models")
MODEL_FILE = "alpha158_lgbm.txt"
META_FILE = "alpha158_model_meta.json"
SNAPSHOT_FILE = "universe_snapshot.json"

# 前端展示用的"人类可读"因子（原始值，不是 z-score）
DISPLAY_FEATURES = [
    ("MA5", "MA5/MA20 位置", "trend"),
    ("ROC20", "20 日动量", "trend"),
    ("ROC60", "60 日动量", "trend"),
    ("RANK20", "价格在 20 日区间分位", "trend"),
    ("RSV20", "20 日价格位置(RSV)", "trend"),
    ("IMXD20", "Aroon 趋势(高-低)", "trend"),
    ("CNTP20", "20 日上涨天数占比", "trend"),
    ("SUMP20", "上涨能量占比", "trend"),
    ("VMA5", "量能 vs 当日成交", "volume"),
    ("CORR20", "价格-成交量相关性", "volume"),
    ("VSUMP20", "成交量动能", "volume"),
    ("STD20", "20 日波动率", "volatility"),
    ("WVMA20", "量能加权波动", "volatility"),
    ("KMID", "K 线实体", "kbar"),
    ("KSFT", "K 线上下影线", "kbar"),
    ("VWAP0", "20 日 VWAP / 现价", "price"),
]

CATEGORY_ORDER = ["trend", "volume", "volatility", "kbar", "price"]


class Alpha158QuantService:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR) -> None:
        self.model_dir = model_dir
        self._booster = None
        self._meta: Optional[Dict[str, Any]] = None
        self._median: Optional[np.ndarray] = None
        self._scale: Optional[np.ndarray] = None
        self._snapshot: Optional[Dict[str, Any]] = None
        self._snapshot_scores: Optional[List[float]] = None
        self._composite_scores: Optional[List[float]] = None
        self._loaded = False
        self._model_lock = Lock()
        self._cache: Dict[tuple[str, int], Dict[str, Any]] = {}
        self._cache_ttl = 6 * 3600.0

    # ------------------------------------------------------------------ model
    def _load_model(self) -> bool:
        with self._model_lock:
            if self._loaded:
                return self._booster is not None
            self._loaded = True
            model_path = os.path.join(self.model_dir, MODEL_FILE)
            meta_path = os.path.join(self.model_dir, META_FILE)
            if not os.path.exists(model_path):
                logger.warning(
                    "Alpha158 model not trained: missing %s, run scripts/train_alpha158.py --snapshot", model_path
                )
                return False
            try:
                import lightgbm as lgb

                self._booster = lgb.Booster(model_file=model_path)
                with open(meta_path, "r", encoding="utf-8") as fh:
                    self._meta = json.load(fh)
                norm = self._meta.get("normalization", {})
                self._median = np.asarray(norm.get("median", []), dtype=np.float64)
                self._scale = np.asarray(norm.get("scale", []), dtype=np.float64)
                snap_path = os.path.join(self.model_dir, SNAPSHOT_FILE)
                if os.path.exists(snap_path):
                    with open(snap_path, "r", encoding="utf-8") as fh:
                        self._snapshot = json.load(fh)
                    self._snapshot_scores = sorted(self._snapshot.get("scores", []))
                    self._composite_scores = sorted(self._snapshot.get("composite_scores", []))
                return True
            except Exception as exc:  # 保护前端：模型问题不应拖垮报告页
                logger.error("Failed to load Alpha158 model: %s", exc, exc_info=True)
                self._booster = None
                return False

    def _normalize(self, feats: np.ndarray) -> np.ndarray:
        if self._median is None or len(self._median) != len(FEATURE_NAMES):
            return np.nan_to_num(feats, nan=0.0)
        out = (feats - self._median) / self._scale
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=3.0, neginf=-3.0), -3.0, 3.0)

    # ------------------------------------------------------------------ data
    def fetch_bars(self, code: str, days: int = 140):
        from data_provider.base import DataFetcherManager

        manager = DataFetcherManager()
        df, source = manager.get_daily_data(code, days=days)
        if df is None or df.empty:
            return None, source
        if "date" not in df.columns:
            df = df.rename(columns={df.columns[0]: "date"})
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        return df, source

    # ------------------------------------------------------------------ panel
    def get_panel(self, codes: List[str], days: int = 140) -> Dict[str, Any]:
        codes = [c.strip().upper() for c in (codes or []) if c and c.strip()]
        base = {
            "available": False,
            "reason": "model_not_trained",
            "hint": "量化模型尚未训练：运行 `python scripts/train_alpha158.py --snapshot` 后此处会显示 Alpha158 因子分。",
            "items": [],
            "caveats": [],
            "walk_forward": [],
        }
        if not self._load_model():
            return base

        items: List[Dict[str, Any]] = []
        for code in codes:
            cache_key = (code, days)
            cached = self._cache.get(cache_key)
            if cached and time.time() - cached["_ts"] < self._cache_ttl:
                items.append(cached)
                continue
            if not is_us_stock_code(code):
                item = {
                    "code": code,
                    "available": False,
                    "reason": "unsupported_market",
                    "hint": "Alpha158 因子模型只在美股 universe（当前 S&P500 成分股）上训练，非美股代码不支持。",
                    "bars": 0,
                    "_ts": time.time(),
                }
                items.append(item)
                continue

            try:
                df, source = self.fetch_bars(code, days=days)
            except Exception as exc:
                logger.warning("Alpha158 data fetch failed for %s: %s", code, exc)
                df, source = None, "error"

            if df is None or len(df) < 61:
                item = {
                    "code": code,
                    "available": False,
                    "reason": "insufficient_history",
                    "bars": 0 if df is None else int(len(df)),
                    "_ts": time.time(),
                }
                items.append(item)
                continue

            feats_df = compute_alpha158(df)
            latest = feats_df.iloc[-1].to_numpy(dtype=np.float64)
            z = self._normalize(latest)
            pred = float(self._booster.predict(z.reshape(1, -1))[0])
            # 模型输出几乎是常数（walk-forward OOS IC≈0），因此 headline 用透明的
            # 因子合成 z（158 个因子 z-score 的均值）在 universe 中的分位。
            composite_z = float(np.mean(z))
            percentile = self._percentile(self._composite_scores, composite_z)
            model_percentile = self._percentile(self._snapshot_scores, pred)

            category_scores: Dict[str, Any] = {}
            for cat in CATEGORY_ORDER:
                idx = [i for i, name in enumerate(FEATURE_NAMES) if CATEGORY_OF[name] == cat]
                if idx:
                    mean_z = float(np.mean(z[idx]))
                    category_scores[cat] = {
                        "label": CATEGORY_LABELS.get(cat, cat),
                        "score": max(0.0, min(100.0, 50.0 + mean_z * 50.0 / 3.0)),
                        "mean_z": mean_z,
                    }

            top_features = sorted(
                ((name, float(z[i]), float(latest[i])) for i, name in enumerate(FEATURE_NAMES)),
                key=lambda t: -abs(t[1]),
            )[:8]

            item = {
                "code": code,
                "available": True,
                "as_of": str(df["date"].iloc[-1].date()),
                "bars": int(len(df)),
                "data_source": source,
                "model_score_pct": round(pred * 100.0, 3),
                "model_percentile": model_percentile,
                "composite_z": round(composite_z, 4),
                "universe_percentile": percentile,
                "signal": self._signal(percentile),
                "category_scores": category_scores,
                "display_features": [
                    {
                        "name": name,
                        "label": label,
                        "category": cat,
                        "value": round(float(latest[FEATURE_NAMES.index(name)]), 4)
                        if np.isfinite(latest[FEATURE_NAMES.index(name)])
                        else None,
                        "z": round(float(z[FEATURE_NAMES.index(name)]), 2),
                    }
                    for name, label, cat in DISPLAY_FEATURES
                ],
                "top_features": [
                    {"name": n, "z": round(zv, 2), "value": round(val, 4)} for n, zv, val in top_features
                ],
                "_ts": time.time(),
            }
            self._cache[cache_key] = item
            items.append(item)

        return {
            "available": True,
            "model": (self._meta or {}).get("model", "LightGBM (Alpha158)"),
            "model_trained_at": (self._meta or {}).get("trained_at"),
            "label_convention": (self._meta or {}).get("label", ""),
            "walk_forward": (self._meta or {}).get("walk_forward", []),
            "avg_pearson_ic": (self._meta or {}).get("avg_pearson_ic"),
            "avg_spearman_ic": (self._meta or {}).get("avg_spearman_ic"),
            "avg_long_net_pct_per_day": (self._meta or {}).get("avg_long_net_pct_per_day"),
            "alpha_verdict": (self._meta or {}).get("alpha_verdict", {}),
            "composite_ic_by_year": (self._meta or {}).get("composite_ic_by_year", []),
            "composite_note": (self._meta or {}).get("composite_note", ""),
            "universe_size": (self._snapshot or {}).get("universe_size"),
            "snapshot_as_of": (self._snapshot or {}).get("as_of"),
            "caveats": (self._meta or {}).get("caveats", []),
            "items": items,
        }

    @staticmethod
    def _percentile(values: Optional[List[float]], score: float) -> Optional[float]:
        if not values:
            return None
        n = len(values)
        if n == 0:
            return None
        return round(100.0 * bisect_left(values, score) / n, 1)

    @staticmethod
    def _signal(percentile: Optional[float]) -> str:
        """Descriptive universe-profile bucket, NOT a direction.

        [美股定制] The composite is an unsigned mean of 158 factor z-scores and the
        model's walk-forward OOS IC is ~0, so high/low says where the stock sits in
        the factor profile, not whether it will rise or fall.
        """
        if percentile is None:
            return "unknown"
        if percentile >= 70:
            return "profile_high"
        if percentile <= 30:
            return "profile_low"
        return "profile_mid"


_service: Optional[Alpha158QuantService] = None
_service_lock = Lock()


def get_quant_service() -> Alpha158QuantService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = Alpha158QuantService()
    return _service
