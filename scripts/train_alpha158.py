# -*- coding: utf-8 -*-
"""
Alpha158 + LightGBM 离线训练 / 验证脚本。

产出：
  data/quant_models/alpha158_lgbm.txt        LightGBM 模型
  data/quant_models/alpha158_model_meta.json 归一化参数 + walk-forward 验证结果
  data/quant_models/universe_snapshot.json    全 universe 最新因子值与模型分（供前端算百分位）

用法：
  cd /Users/feimao/daily_stock_analysis
  .venv/bin/python scripts/train_alpha158.py --symbols-dir ~/quant-trading-platform/research/dsa_backtest_lab/data --years 10
  （[美股定制] 10 年日线 CSV 原在 backtest_lab/data，已移出 DSA 仓库到量化仓库 research/ 下）

口径与纪律（写进 meta，前端 tooltip 也引用）：
  * 标签 = qlib Alpha158 默认标签 Ref($close,-2)/Ref($close,-1)-1，
    即 t 日收盘算因子 → t+1 开盘执行 → 收益衡量到 t+2 收盘。
  * 归一化 = RobustZScoreNorm(median/IQR, clip=3)，参数只在训练区间内计算（无未来信息）。
  * 验证 = 滚动 walk-forward：每个测试年用前 4 年训练，共 5 个 OOS 年。
  * 成本 = 单边 0.05% 佣金 + 0.10% 滑点，双边 0.30%。
  * universe = 当前 S&P500 成分（幸存者偏差），结论用截面分位数而非加总收益。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import lightgbm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.quant.alpha158 import FEATURE_NAMES, compute_alpha158, forward_return_label

ONEWAY_COST = 0.0005 + 0.0010  # 佣金 + 滑点，单边
ROUNDTRIP_COST = 2 * ONEWAY_COST

TRAIN_YEARS_BACK = 4
TEST_YEARS = [2022, 2023, 2024, 2025, 2026]


def load_bars(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = "Date" if "Date" in df.columns else "date"
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: "date"})
    df = df.set_index("date")
    df = df.sort_index()
    return df


def exec_return(df: pd.DataFrame) -> np.ndarray:
    """可执行收益：t 日信号 → t+1 开盘买入 → t+2 收盘卖出。"""
    close = df["close"].to_numpy(dtype=np.float64)
    open_ = df["open"].to_numpy(dtype=np.float64)
    out = np.full(len(close), np.nan)
    if len(close) >= 3:
        out[:-2] = close[2:] / open_[1:-1] - 1.0
    return out


def build_dataset(symbols_dir: str, symbols: List[str]) -> pd.DataFrame:
    """预分配、按 symbol 分块填充，避免 158 次全矩阵切片复制。"""
    blocks: List[np.ndarray] = []
    date_parts: List[np.ndarray] = []
    code_parts: List[np.ndarray] = []

    for sym in symbols:
        path = os.path.join(symbols_dir, f"{sym}.csv")
        if not os.path.exists(path):
            continue
        df = load_bars(path)
        if len(df) < 120:
            continue
        feats = compute_alpha158(df)
        if feats.empty:
            continue
        label = forward_return_label(df, horizon=2)
        er = exec_return(df)
        arr = feats.to_numpy(dtype=np.float32)
        valid = np.isfinite(label) & np.isfinite(er) & np.isfinite(arr).all(axis=1)
        if not valid.any():
            continue
        block = np.column_stack([arr[valid], label[valid], er[valid]]).astype(np.float32)
        blocks.append(block)
        date_parts.append(np.asarray(feats.index[valid], dtype="datetime64[ns]"))
        code_parts.append(np.full(len(date_parts[-1]), sym))

    if not blocks:
        raise RuntimeError("没有可用数据")

    all_blocks = np.vstack(blocks)
    del blocks
    dates = np.concatenate(date_parts)
    codes = np.concatenate(code_parts)
    order = np.argsort(dates, kind="stable")
    sorted_blocks = all_blocks[order]
    n = len(FEATURE_NAMES)
    return pd.DataFrame({
        "code": codes[order],
        "date": pd.DatetimeIndex(dates[order]),
        **{name: sorted_blocks[:, i] for i, name in enumerate(FEATURE_NAMES)},
        "label": sorted_blocks[:, n],
        "exec_ret": sorted_blocks[:, n + 1],
    })


class RobustZScoreNorm:
    """median / (IQR-based) 归一化，clip 到 [-3, 3]，只在训练集上拟合。"""

    def __init__(self, clip_out: float = 3.0):
        self.clip_out = clip_out
        self.median = None
        self.scale = None

    def fit(self, x: np.ndarray) -> None:
        self.median = np.median(x, axis=0)
        q1 = np.percentile(x, 25, axis=0)
        q3 = np.percentile(x, 75, axis=0)
        iqr = q3 - q1
        std = np.std(x, axis=0)
        scale = np.where(iqr > 1e-8, iqr, std)
        scale = np.where(scale > 1e-8, scale, 1.0)  # 常数列（如 VWAP0 恒为 1）不缩放
        self.scale = scale

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = (x - self.median) / self.scale
        out = np.clip(out, -self.clip_out, self.clip_out)
        return np.nan_to_num(out, nan=0.0, posinf=self.clip_out, neginf=-self.clip_out)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if len(x) < 3:
        return np.nan
    sx, sy = np.std(rx), np.std(ry)
    if sx == 0 or sy == 0:
        return np.nan
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))


def cross_sectional_metrics(pred: np.ndarray, label: np.ndarray, exec_ret: np.ndarray, codes: np.ndarray, dates: np.ndarray) -> Dict[str, float]:
    """按天做截面统计：IC、分位数 spread、净收益。"""
    df = pd.DataFrame({"code": codes, "date": dates, "pred": pred, "label": label, "exec_ret": exec_ret})
    ics_p, ics_s, top_ret, bot_ret, ls_net, long_net = [], [], [], [], [], []
    for _, g in df.groupby("date", sort=False):
        if len(g) < 30:
            continue
        ics_p.append(np.corrcoef(g["pred"], g["label"])[0, 1])
        ics_s.append(spearman(g["pred"].to_numpy(), g["label"].to_numpy()))
        order = np.argsort(g["pred"].to_numpy())
        n = len(g)
        k = max(5, n // 5)
        bot = g["exec_ret"].to_numpy()[order[:k]].mean()
        top = g["exec_ret"].to_numpy()[order[-k:]].mean()
        top_ret.append(top)
        bot_ret.append(bot)
        ls_net.append(top - bot - 2 * ROUNDTRIP_COST)
        long_net.append(top - ROUNDTRIP_COST)
    def _mean(v):
        v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")
    return {
        "days": len(ics_p),
        "pearson_ic": _mean(ics_p),
        "spearman_ic": _mean(ics_s),
        "top_quintile_exec_ret_pct": _mean(top_ret) * 100,
        "bottom_quintile_exec_ret_pct": _mean(bot_ret) * 100,
        "long_top_quintile_net_pct": _mean(long_net) * 100,
        "long_short_net_pct": _mean(ls_net) * 100,
    }


def train_one(x: np.ndarray, y: np.ndarray, num_iter: int) -> "lightgbm.Booster":
    import lightgbm as lgb

    # 按时间切最后 20% 做早停验证（不用测试年，避免泄漏）
    n = len(x)
    cut = int(n * 0.8)
    params = {
        "boosting": "gbdt",
        "num_leaves": 32,
        "max_depth": 8,
        "learning_rate": 0.05,
        "min_data_in_leaf": 100,
        "seed": 42,
        "verbose": -1,
    }
    booster = lgb.train(
        params,
        lgb.Dataset(x[:cut], label=y[:cut]),
        num_boost_round=num_iter,
        valid_sets=[lgb.Dataset(x[cut:], label=y[cut:])],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )
    return booster


def _alpha_verdict(folds: List[Dict[str, float]]) -> Dict[str, Any]:
    """把 walk-forward 结果压缩成一句可展示的判断，避免把弱信号当成 alpha。"""
    ics = [f["pearson_ic"] for f in folds if np.isfinite(f.get("pearson_ic", float("nan")))]
    nets = [f["long_top_quintile_net_pct"] for f in folds if np.isfinite(f.get("long_top_quintile_net_pct", float("nan")))]
    avg_ic = float(np.mean(ics)) if ics else float("nan")
    positive_years = sum(1 for v in ics if v > 0)
    if avg_ic >= 0.04 and positive_years >= 4 and all(v > 0 for v in nets):
        level, note = "usable", "OOS IC 稳定为正，可作辅助信号（仍需成本与容量检查）"
    elif avg_ic >= 0.02:
        level, note = "weak", "OOS IC 较小且逐年不稳，只适合作因子画像，不宜直接交易"
    else:
        level, note = "no_alpha", "OOS IC 接近 0 且有正有负，模型分只是描述性因子画像，不构成交易信号"
    return {
        "level": level,
        "note": note,
        "avg_oos_ic": avg_ic,
        "positive_ic_years": positive_years,
        "total_years": len(ics),
        "avg_net_long_pct_per_day": float(np.mean(nets)) if nets else float("nan"),
    }


def load_or_build_dataset(args):
    """构建（或读取缓存）训练数据集，返回 (X, y, er, codes, dates, year, n_symbols)。"""
    npz = os.path.join(args.out_dir, "alpha158_dataset.npz")
    symbols = sorted(f[:-4] for f in os.listdir(args.symbols_dir) if f.endswith(".csv"))
    if os.path.exists(npz) and not args.rebuild:
        d = np.load(npz, allow_pickle=True)
        X = d["X"]
        y = d["y"]
        er = d["er"]
        codes = d["codes"]
        dates = pd.DatetimeIndex(d["dates"])
        print(f"loaded cached dataset: {len(X)} rows, {len(symbols)} symbols")
        return X, y, er, codes, dates.to_numpy(), pd.DatetimeIndex(dates).year, int(d["n_symbols"])

    t0 = time.time()
    data = build_dataset(args.symbols_dir, symbols)
    print(f"dataset rows: {len(data)}  ({time.time()-t0:.1f}s)")
    os.makedirs(args.out_dir, exist_ok=True)
    X = data[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy(dtype=np.float32)
    er = data["exec_ret"].to_numpy(dtype=np.float32)
    codes = data["code"].to_numpy()
    dates = pd.DatetimeIndex(data["date"]).to_numpy()
    np.savez_compressed(npz, X=X, y=y, er=er, codes=codes, dates=dates, n_symbols=len(symbols))
    print("cached dataset ->", npz)
    return X, y, er, codes, dates, pd.DatetimeIndex(dates).year, len(symbols)


def run_folds(X, y, er, codes, dates, year, args) -> List[Dict[str, float]]:
    fold_path = os.path.join(args.out_dir, "alpha158_folds.json")
    folds = []
    if os.path.exists(fold_path):
        folds = json.load(open(fold_path, encoding="utf-8"))
    done_years = {f["test_year"] for f in folds}
    for test_year in TEST_YEARS:
        if test_year in done_years:
            print(f"OOS {test_year}: (cached)")
            continue
        train_mask = (year >= test_year - TRAIN_YEARS_BACK) & (year < test_year)
        test_mask = year == test_year
        if train_mask.sum() < 1000 or test_mask.sum() < 500:
            continue
        norm = RobustZScoreNorm()
        norm.fit(X[train_mask])
        xtr = norm.transform(X[train_mask])
        xte = norm.transform(X[test_mask])
        booster = train_one(xtr, y[train_mask], args.num_iter)
        pred = booster.predict(xte)
        m = cross_sectional_metrics(pred, y[test_mask], er[test_mask], codes[test_mask], dates[test_mask])
        # 透明合成因子（158 个 z-score 均值）作为可解释的对照
        cm = cross_sectional_metrics(xte.mean(axis=1), y[test_mask], er[test_mask], codes[test_mask], dates[test_mask])
        m["composite_pearson_ic"] = cm["pearson_ic"]
        m["composite_spearman_ic"] = cm["spearman_ic"]
        m["composite_long_net_pct"] = cm["long_top_quintile_net_pct"]
        m["train_rows"] = int(train_mask.sum())
        m["test_rows"] = int(test_mask.sum())
        m["test_year"] = int(test_year)
        folds.append(m)
        json.dump(folds, open(fold_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"OOS {test_year}: IC_p={m['pearson_ic']:.4f} IC_s={m['spearman_ic']:.4f} "
            f"top={m['top_quintile_exec_ret_pct']:.3f}% bot={m['bottom_quintile_exec_ret_pct']:.3f}% "
            f"net_long={m['long_top_quintile_net_pct']:.3f}% LS_net={m['long_short_net_pct']:.3f}%")
        del booster, xtr, xte
    return folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols-dir", required=True,
                    help="每只股票一个 {TICKER}.csv 的日线目录，例如 ~/quant-trading-platform/research/dsa_backtest_lab/data")
    ap.add_argument("--out-dir", default="data/quant_models")
    ap.add_argument("--num-iter", type=int, default=250)
    ap.add_argument("--min-bars", type=int, default=200)
    ap.add_argument("--rebuild", action="store_true", help="忽略缓存数据集，重新构建")
    ap.add_argument("--snapshot", action="store_true", help="生成 universe 快照（最新交易日因子+模型分）")
    ap.add_argument("--stage", default="all", choices=["dataset", "folds", "final", "all"])
    args = ap.parse_args()
    args.symbols_dir = os.path.expanduser(args.symbols_dir)
    if not os.path.isdir(args.symbols_dir):
        ap.error(f"--symbols-dir 不存在: {args.symbols_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    X, y, er, codes, dates, year, n_symbols = load_or_build_dataset(args)
    if args.stage == "dataset":
        return

    folds = run_folds(X, y, er, codes, dates, year, args)
    if args.stage == "folds":
        print("folds done:", len(folds))
        return

    # 全样本（截至最新）用于生产模型
    norm = RobustZScoreNorm()
    norm.fit(X)
    booster = train_one(norm.transform(X), y, args.num_iter)

    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "alpha158_lgbm.txt")
    booster.save_model(model_path)

    importance = sorted(
        zip(FEATURE_NAMES, booster.feature_importance(importance_type="gain")),
        key=lambda t: -t[1],
    )
    meta = {
        "model": "LightGBM (Alpha158)",
        "trained_at": datetime.now().isoformat(),
        "universe_size": n_symbols,
        "rows": int(len(X)),
        "date_range": [str(pd.DatetimeIndex(dates).min().date()), str(pd.DatetimeIndex(dates).max().date())],
        "label": "Ref($close,-2)/Ref($close,-1)-1  (t 收盘信号 → t+1 开盘执行 → t+2 收盘收益)",
        "cost_model": {"one_way_bps": 15, "round_trip_bps": 30},
        "normalization": {"type": "RobustZScoreNorm", "clip_out": 3.0, "median": norm.median.tolist(), "scale": norm.scale.tolist()},
        "num_features": len(FEATURE_NAMES),
        "num_iter": args.num_iter,
        "walk_forward": folds,
        "avg_pearson_ic": float(np.mean([f["pearson_ic"] for f in folds])),
        "avg_spearman_ic": float(np.mean([f["spearman_ic"] for f in folds])),
        "avg_long_net_pct_per_day": float(np.mean([f["long_top_quintile_net_pct"] for f in folds])),
        "avg_long_short_net_pct_per_day": float(np.mean([f["long_short_net_pct"] for f in folds])),
        "top_features": [{"name": n, "gain_share": float(g / (sum(v for _, v in importance) + 1e-12))} for n, g in importance[:20]],
        "alpha_verdict": _alpha_verdict(folds),
        "model_score_std": float(np.std(booster.predict(norm.transform(X[-5000:])))),
        "composite_ic_by_year": [
            {"year": f["test_year"], "ic": f.get("composite_pearson_ic"),
             "gross_spread_pct": f.get("top_quintile_exec_ret_pct"),
             "net_long_pct": f.get("composite_long_net_pct")}
            for f in folds
        ],
        "composite_note": "headline 因子分 = 158 个 Alpha158 因子 z-score 的均值在 universe 中的分位（透明、可复算）；LightGBM 模型分作为对照。",
        "caveats": [
            "universe 是当前 S&P500 成分股 → 幸存者偏差",
            "因子归一化参数来自训练区间，生产模型用全样本参数（上线后需按季度重训）",
            "预测是截面相对排序，不是单票绝对收益保证",
        ],
    }
    with open(os.path.join(args.out_dir, "alpha158_model_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print("saved", model_path)

    if args.snapshot:
        rows = []
        for sym in sorted(f[:-4] for f in os.listdir(args.symbols_dir) if f.endswith(".csv")):
            path = os.path.join(args.symbols_dir, f"{sym}.csv")
            df = load_bars(path)
            if len(df) < 120:
                continue
            feats = compute_alpha158(df).iloc[-1].to_numpy(dtype=np.float32)
            if not np.isfinite(feats).all():
                continue
            z = norm.transform(feats.reshape(1, -1))[0]
            score = float(booster.predict(z.reshape(1, -1))[0])
            rows.append(
                {
                    "code": sym,
                    "score": score,
                    "composite_z": float(np.mean(z)),
                    "date": str(df.index[-1].date()),
                }
            )
        rows.sort(key=lambda r: -r["score"])
        snap = {
            "as_of": max(r["date"] for r in rows) if rows else None,
            "universe_size": len(rows),
            "scores": [r["score"] for r in rows],
            "composite_scores": [r["composite_z"] for r in rows],
            "codes": [r["code"] for r in rows],
        }
        with open(os.path.join(args.out_dir, "universe_snapshot.json"), "w") as fh:
            json.dump(snap, fh, indent=2, ensure_ascii=False)
        print("snapshot saved:", os.path.join(args.out_dir, "universe_snapshot.json"))
        print("top 10:", [r["code"] for r in rows[:10]])
        print("bottom 10:", [r["code"] for r in rows[-10:]])


if __name__ == "__main__":
    main()
