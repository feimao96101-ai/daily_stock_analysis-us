# -*- coding: utf-8 -*-
"""第 3 期：强化学习（FinRL + FinRL-X）训练评估与盘前风控 Alpaca Paper Dry-Run 模块。

硬性边界（严格遵守 HANDOFF.md 与用户指令）：
1. 使用真实安装的 PyTorch + Gymnasium + Stable-Baselines3（PPO / A2C / DDPG / TD3）+
   FinRL 0.3.7 + FinRL-X（AI4Finance-Foundation/FinRL-Trading）架构。
2. 仅允许 Alpaca 模拟盘 `dry_run=True` 盘前风控推演，**硬禁止自动下单**（绝不调用任何
   broker 下单/撤单/改单 API，绝不读取或打印 `.env` / 密钥）。
3. 训练与评估结果登记进 `data/quant.db` 的 `rl_models` 与 `validation_runs` 表，
   绝不触碰 `data/stock_analysis.db`。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

from src.quant.factor_registry_pipeline import DEFAULT_SP500_PARQUET, load_sp500_daily_panel
from src.quant.governance import DEFAULT_KILL_SWITCH_PATH, QuantKillSwitch
from src.quant.quant_db import DEFAULT_QUANT_DB_PATH, QuantDatabase
from src.quant.validation import psr


DEFAULT_FINRL_X_DIR = Path(
    os.environ.get(
        "DSA_FINRL_X_DIR",
        "/Users/feimao/quant-trading-platform/research/external/FinRL-Trading",
    )
)
DEFAULT_RL_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "data" / "quant_models" / "rl"
DEFAULT_TUTORIAL_UNIVERSE: Tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "AMZN", "META")

SUPPORTED_ALGORITHMS = ("PPO", "A2C", "DDPG", "TD3")


def get_rl_runtime_info() -> Dict[str, Any]:
    """如实报告当前虚拟环境中真实安装的 RL 框架与安全红线状态。

    使用 importlib.metadata 读取真实已安装包版本，避免在同进程已加载 LightGBM
    （如 FastAPI 主进程同时服务 Alpha158 与 RL 状态接口）时触发 macOS 双 libomp 冲突。
    """
    import importlib.metadata

    def _pkg_ver(name: str) -> str:
        try:
            return str(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            return ""

    finrl_spec = importlib.util.find_spec("finrl")
    finrl_x_exists = (DEFAULT_FINRL_X_DIR / "src" / "trading" / "trade_executor.py").is_file()
    return {
        "torch_version": _pkg_ver("torch"),
        "gymnasium_version": str(gym.__version__),
        "stable_baselines3_version": _pkg_ver("stable-baselines3"),
        "finrl_installed": finrl_spec is not None,
        "finrl_x_repo_present": finrl_x_exists,
        "finrl_x_repo_path": str(DEFAULT_FINRL_X_DIR),
        "supported_algorithms": list(SUPPORTED_ALGORITHMS),
        "execution_policy": {
            "auto_trading_enabled": False,
            "paper_dry_run_only": True,
            "live_orders_blocked": True,
            "note": "仅允许 Alpaca 模拟盘盘前风控 + dry-run 推演；严禁自动交易或调用真实下单接口。",
        },
    }


# ---------------------------------------------------------------------------
# 1. FinRL 风格多标的组合强化学习环境（Gymnasium 1.4 + NumPy 2.x 兼容）
# ---------------------------------------------------------------------------

class USPortfolioRLEnv(gym.Env):
    """美股多标的仅做多组合配置环境（对齐 FinRL StockPortfolioEnv 口径）。

    - 状态空间（全因果特征，绝无未来函数）：
      当前持仓权重 (N+1, 含现金) + 各标的 1日/5日/20日收益与 20日波动率 (4*N)
    - 动作空间：连续向量 (N+1,) -> 经 softmax 映射为仅做多目标权重（和为 1，含现金权重）
    - 奖励函数：扣除单边交易成本（默认 10 bps）后的日对数收益率
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        close_df: pd.DataFrame,
        *,
        initial_cash: float = 100_000.0,
        transaction_cost_bps: float = 10.0,
        max_single_weight: float = 0.40,
    ) -> None:
        super().__init__()
        if close_df.shape[0] < 30 or close_df.shape[1] < 2:
            raise ValueError("close_df 至少需要 30 个交易日和 2 只标的")

        self.tickers = list(close_df.columns)
        self.dates = list(close_df.index)
        self.n_assets = len(self.tickers)
        self.initial_cash = float(initial_cash)
        self.cost_rate = float(transaction_cost_bps) / 10_000.0
        self.max_single_weight = float(max_single_weight)

        prices = close_df.to_numpy(dtype=np.float64)
        self._prices = prices
        self._ret1 = close_df.pct_change(1).fillna(0.0).to_numpy(dtype=np.float64)
        self._ret5 = close_df.pct_change(5).fillna(0.0).to_numpy(dtype=np.float64)
        self._ret20 = close_df.pct_change(20).fillna(0.0).to_numpy(dtype=np.float64)
        self._vol20 = close_df.pct_change(1).rolling(20).std().fillna(0.01).to_numpy(dtype=np.float64)

        self._start_idx = 20
        self._end_idx = len(self.dates) - 1
        self._step_idx = self._start_idx

        # 动作：[资产1..资产N, 现金] 的 logits
        self.action_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self.n_assets + 1,), dtype=np.float32
        )
        obs_dim = (self.n_assets + 1) + 4 * self.n_assets
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._weights = np.zeros(self.n_assets + 1, dtype=np.float64)
        self._weights[-1] = 1.0  # 初始全现金
        self._portfolio_value = self.initial_cash
        self.equity_history: List[float] = []
        self.weight_history: List[np.ndarray] = []

    def _project_weights(self, raw_action: np.ndarray) -> np.ndarray:
        a = np.asarray(raw_action, dtype=np.float64).ravel()
        a = np.clip(a, -10.0, 10.0)
        ex = np.exp(a - np.max(a))
        w = ex / np.sum(ex)
        # 强制单标的权重上限，超出部分归入现金，保证组合合法且不过度集中
        if self.max_single_weight < 1.0:
            excess = np.maximum(0.0, w[:-1] - self.max_single_weight)
            w[:-1] = np.minimum(w[:-1], self.max_single_weight)
            w[-1] += float(np.sum(excess))
            w = w / np.sum(w)
        return w

    def _get_obs(self) -> np.ndarray:
        i = self._step_idx
        feats = np.concatenate(
            [
                self._weights,
                np.clip(self._ret1[i], -0.5, 0.5),
                np.clip(self._ret5[i], -1.0, 1.0),
                np.clip(self._ret20[i], -1.0, 2.0),
                np.clip(self._vol20[i], 0.0, 0.5),
            ]
        )
        return feats.astype(np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._step_idx = self._start_idx
        self._weights = np.zeros(self.n_assets + 1, dtype=np.float64)
        self._weights[-1] = 1.0
        self._portfolio_value = self.initial_cash
        self.equity_history = [self.initial_cash]
        self.weight_history = [self._weights.copy()]
        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        target_w = self._project_weights(action)
        turnover = float(np.sum(np.abs(target_w[:-1] - self._weights[:-1])))
        cost = turnover * self.cost_rate

        # 严格因果：在 step_idx 收盘根据当日特征调仓，赚取 step_idx -> step_idx + 1 收益
        next_idx = self._step_idx + 1
        asset_rets = (self._prices[next_idx] / self._prices[self._step_idx]) - 1.0
        gross_ret = float(np.dot(target_w[:-1], asset_rets))
        net_ret = gross_ret - cost

        self._portfolio_value *= max(1e-6, 1.0 + net_ret)
        # 漂移后更新实际权重
        after_assets = target_w[:-1] * (1.0 + asset_rets)
        after_cash = target_w[-1]
        denom = float(np.sum(after_assets) + after_cash)
        if denom > 0:
            self._weights = np.concatenate([after_assets, [after_cash]]) / denom
        else:
            self._weights = target_w

        self._step_idx = next_idx
        self.equity_history.append(self._portfolio_value)
        self.weight_history.append(self._weights.copy())

        terminated = self._step_idx >= self._end_idx
        reward = float(math.log(max(1e-6, 1.0 + net_ret)))
        info = {
            "date": str(self.dates[self._step_idx])[:10],
            "portfolio_value": self._portfolio_value,
            "net_return": net_ret,
            "turnover": turnover,
        }
        return self._get_obs(), reward, terminated, False, info


# ---------------------------------------------------------------------------
# 2. FinRL-X 风格盘前风控 + Alpaca Paper Dry-Run 推演引擎（严禁自动下单）
# ---------------------------------------------------------------------------

@dataclass
class PreTradeRiskConfig:
    """对齐 FinRL-X ExecutionConfig + DSA 安全红线的盘前风控配置。"""

    max_order_notional: float = 5_000.0      # 与 DSA 实盘单笔上限对齐，paper dry-run 默认同样从严
    min_order_notional: float = 100.0        # 低于 $100 碎单过滤（FinRL-X ExecutionConfig）
    max_single_weight: float = 0.35          # 单标的权重上限 35%
    max_gross_exposure: float = 0.95         # 总多头敞口上限 95%（至少保留 5% 现金缓冲）
    max_portfolio_turnover: float = 0.50     # 单次调仓总换手率上限 50%（FinRL-X ExecutionConfig）
    require_dry_run: bool = True             # 硬锁死：必须 dry-run
    auto_trade_allowed: bool = False         # 硬锁死：永不自动交易


def run_alpaca_paper_dry_run(
    *,
    target_weights: Dict[str, float],
    latest_prices: Dict[str, float],
    current_positions: Optional[Dict[str, float]] = None,
    account_equity: float = 100_000.0,
    cash_available: Optional[float] = None,
    risk_config: Optional[PreTradeRiskConfig] = None,
    dry_run: bool = True,
    kill_switch_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """FinRL-X 盘前风控 + Alpaca Paper Dry-Run 推演（绝不发送真实/模拟下单请求）。

    若调用方试图传入 `dry_run=False`，直接抛 PermissionError 硬拦截。
    """
    cfg = risk_config or PreTradeRiskConfig()
    if (not dry_run) or (not cfg.require_dry_run) or cfg.auto_trade_allowed:
        raise PermissionError(
            "安全红线拦截：第 3 期 RL 模块严禁自动交易，仅允许 Alpaca Paper dry_run=True 推演。"
        )
    if account_equity <= 0:
        raise ValueError("account_equity 必须大于 0")

    pos = {k.strip().upper(): float(v) for k, v in (current_positions or {}).items()}
    prices = {k.strip().upper(): float(v) for k, v in latest_prices.items()}
    weights = {k.strip().upper(): float(v) for k, v in target_weights.items()}

    # 盘前组合级风控检查（含全局 Kill Switch 总开关联动）
    portfolio_checks: List[Dict[str, Any]] = []
    ks_status = QuantKillSwitch(state_path=kill_switch_path or DEFAULT_KILL_SWITCH_PATH).get_status()
    portfolio_checks.append(
        {
            "check": "global_kill_switch",
            "passed": not ks_status["engaged"],
            "detail": (
                "全局 Kill Switch 未开启"
                if not ks_status["engaged"]
                else f"全局 Kill Switch 已熔断：{ks_status['reason']}"
            ),
        }
    )
    negative_weights = {k: v for k, v in weights.items() if v < 0.0}
    portfolio_checks.append(
        {
            "check": "long_only_weights",
            "passed": len(negative_weights) == 0,
            "detail": "全部目标权重 >= 0（仅做多）" if not negative_weights else f"存在做空权重: {negative_weights}",
        }
    )

    gross_exposure = float(sum(max(0.0, v) for v in weights.values()))
    portfolio_checks.append(
        {
            "check": "max_gross_exposure",
            "passed": gross_exposure <= cfg.max_gross_exposure + 1e-9,
            "observed": round(gross_exposure, 6),
            "threshold": cfg.max_gross_exposure,
            "detail": f"目标总敞口 {gross_exposure:.2%} vs 上限 {cfg.max_gross_exposure:.2%}",
        }
    )

    over_concentrated = {k: v for k, v in weights.items() if v > cfg.max_single_weight + 1e-9}
    portfolio_checks.append(
        {
            "check": "max_single_weight",
            "passed": len(over_concentrated) == 0,
            "threshold": cfg.max_single_weight,
            "detail": "全部单标的权重合规" if not over_concentrated else f"单标的超限: {over_concentrated}",
        }
    )

    all_symbols = sorted(set(weights.keys()) | set(pos.keys()))
    proposed_orders: List[Dict[str, Any]] = []
    total_turnover_notional = 0.0
    estimated_buy_cash_needed = 0.0

    for sym in all_symbols:
        px = prices.get(sym)
        tgt_w = weights.get(sym, 0.0)
        cur_qty = pos.get(sym, 0.0)
        if px is None or not math.isfinite(px) or px <= 0:
            proposed_orders.append(
                {
                    "symbol": sym,
                    "side": "HOLD",
                    "qty": 0,
                    "est_price": px,
                    "est_notional": 0.0,
                    "status": "rejected_pretrade_risk",
                    "reasons": ["缺少有效最新价格"],
                }
            )
            continue

        cur_val = cur_qty * px
        tgt_val = account_equity * max(0.0, tgt_w)
        delta_val = tgt_val - cur_val
        abs_val = abs(delta_val)
        if abs_val < cfg.min_order_notional:
            continue

        side = "BUY" if delta_val > 0 else "SELL"
        qty = int(math.floor(abs_val / px))
        if qty < 1:
            continue
        order_notional = float(qty * px)
        reasons: List[str] = []

        if tgt_w < 0:
            reasons.append("仅做多策略禁止负目标权重")
        if tgt_w > cfg.max_single_weight + 1e-9:
            reasons.append(f"目标权重 {tgt_w:.2%} 超过单标的上限 {cfg.max_single_weight:.2%}")
        if order_notional > cfg.max_order_notional + 1e-9:
            reasons.append(f"单笔名义金额 ${order_notional:,.2f} 超过上限 ${cfg.max_order_notional:,.2f}")
        if side == "SELL" and qty > cur_qty:
            reasons.append(f"卖出股数 {qty} 大于当前持仓 {cur_qty}")

        total_turnover_notional += order_notional
        if side == "BUY" and not reasons:
            estimated_buy_cash_needed += order_notional

        proposed_orders.append(
            {
                "symbol": sym,
                "side": side,
                "order_type": "LIMIT_DRY_RUN",
                "qty": qty,
                "est_price": round(px, 4),
                "est_notional": round(order_notional, 2),
                "target_weight": round(tgt_w, 4),
                "status": "approved_dry_run_only" if not reasons else "rejected_pretrade_risk",
                "reasons": reasons,
            }
        )

    turnover_ratio = total_turnover_notional / account_equity
    portfolio_checks.append(
        {
            "check": "max_portfolio_turnover",
            "passed": turnover_ratio <= cfg.max_portfolio_turnover + 1e-9,
            "observed": round(turnover_ratio, 6),
            "threshold": cfg.max_portfolio_turnover,
            "detail": f"预计换手率 {turnover_ratio:.2%} vs 上限 {cfg.max_portfolio_turnover:.2%}",
        }
    )

    if cash_available is not None:
        cash_ok = estimated_buy_cash_needed <= float(cash_available) + 1e-6
        portfolio_checks.append(
            {
                "check": "cash_sufficiency",
                "passed": cash_ok,
                "observed": round(estimated_buy_cash_needed, 2),
                "threshold": round(float(cash_available), 2),
                "detail": f"预计买入需现金 ${estimated_buy_cash_needed:,.2f} vs 可用现金 ${float(cash_available):,.2f}",
            }
        )

    all_portfolio_ok = all(c["passed"] for c in portfolio_checks)
    approved_count = sum(1 for o in proposed_orders if o["status"] == "approved_dry_run_only")
    rejected_count = sum(1 for o in proposed_orders if o["status"] == "rejected_pretrade_risk")

    return {
        "mode": "alpaca_paper_dry_run",
        "broker_orders_submitted": 0,  # 恒为 0：绝不发真实/模拟单
        "auto_trading_enabled": False,
        "pretrade_risk_passed": bool(all_portfolio_ok and rejected_count == 0),
        "account_equity": float(account_equity),
        "gross_target_exposure": round(gross_exposure, 6),
        "estimated_turnover_ratio": round(turnover_ratio, 6),
        "approved_dry_run_orders": approved_count,
        "rejected_orders": rejected_count,
        "portfolio_checks": portfolio_checks,
        "orders": proposed_orders,
        "risk_config": asdict(cfg),
    }


# ---------------------------------------------------------------------------
# 3. 真实 FinRL + SB3 教程训练与样本外评估流水线
# ---------------------------------------------------------------------------

def _equity_stats(equity_curve: Sequence[float]) -> Dict[str, float]:
    eq = np.asarray(equity_curve, dtype=float)
    if eq.size < 3:
        return {"total_return": 0.0, "sharpe_ann": 0.0, "max_drawdown": 0.0, "psr": 0.5}
    rets = np.diff(eq) / np.where(eq[:-1] == 0.0, 1.0, eq[:-1])
    total_ret = float(eq[-1] / eq[0] - 1.0)
    sd = float(rets.std(ddof=1))
    sr_ann = float((rets.mean() / sd) * math.sqrt(252)) if sd > 0 else 0.0
    run_max = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / run_max - 1.0))
    psr_val = float(psr(rets, benchmark_sr=0.0)) if sd > 0 else 0.5
    return {
        "total_return": total_ret,
        "sharpe_ann": sr_ann,
        "max_drawdown": max_dd,
        "psr": psr_val,
    }


def run_finrl_tutorial_pipeline(
    *,
    tickers: Sequence[str] = DEFAULT_TUTORIAL_UNIVERSE,
    algorithm: str = "PPO",
    total_timesteps: int = 4_000,
    train_ratio: float = 0.70,
    seed: int = 42,
    sp500_parquet: Optional[Path | str] = None,
    db_path: Optional[Path | str] = None,
    artifacts_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """在真实美股日线（清洗脏日后）上跑通 FinRL + Stable-Baselines3 教程流水线，
    并执行 FinRL-X 盘前风控 + Alpaca Paper Dry-Run 推演，登记进 data/quant.db。
    """
    algo = algorithm.strip().upper()
    if algo not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"不支持的算法 {algo}，可选: {SUPPORTED_ALGORITHMS}")

    from stable_baselines3 import A2C, DDPG, PPO, TD3

    algo_map = {"PPO": PPO, "A2C": A2C, "DDPG": DDPG, "TD3": TD3}

    panel, _raw, dirty_dates = load_sp500_daily_panel(sp500_parquet or DEFAULT_SP500_PARQUET)
    adj_close = panel["adj_close"]
    norm_tickers = [t.strip().upper() for t in tickers if t.strip().upper() in adj_close.columns]
    if len(norm_tickers) < 2:
        raise ValueError(f"可用美股标的不足 2 只: {norm_tickers}")

    sub = adj_close[norm_tickers].dropna(how="any")
    if len(sub) < 120:
        raise ValueError(f"有效交易日不足 120 天: {len(sub)}")

    split_idx = int(len(sub) * train_ratio)
    train_df = sub.iloc[:split_idx]
    # OOS 前保留 20 日特征热身窗口（严格只用历史数据计算特征，收益从 split_idx 开始计）
    test_df = sub.iloc[max(0, split_idx - 20) :]

    train_env = USPortfolioRLEnv(train_df, transaction_cost_bps=10.0, max_single_weight=0.35)
    model_cls = algo_map[algo]
    model = model_cls("MlpPolicy", train_env, verbose=0, seed=seed)
    model.learn(total_timesteps=int(total_timesteps))

    # 样本外（OOS）确定性回测推演
    test_env = USPortfolioRLEnv(test_df, transaction_cost_bps=10.0, max_single_weight=0.35)
    obs, _ = test_env.reset(seed=seed)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, terminated, truncated, _info = test_env.step(action)
        done = bool(terminated or truncated)

    oos_stats = _equity_stats(test_env.equity_history)

    # 构造同区间等权买入持有基准用于诚实对照
    oos_prices = test_df.iloc[20:]
    eq_norm = oos_prices / oos_prices.iloc[0]
    bm_curve = (eq_norm.mean(axis=1) * 100_000.0).to_numpy(dtype=float)
    bm_stats = _equity_stats(bm_curve)

    # 保存真实 SB3 模型权重 .zip（在 data/quant_models/rl/，不进 git）
    out_dir = Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_RL_ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = f"finrl_sb3_{algo.lower()}_{len(norm_tickers)}stocks_seed{seed}"
    artifact_file = out_dir / f"{model_id}.zip"
    model.save(str(artifact_file))

    # 基于最新一日 OOS 权重执行 FinRL-X 盘前风控 + Alpaca Paper Dry-Run 推演
    latest_w_arr = test_env.weight_history[-1]
    latest_weights = {tk: float(latest_w_arr[i]) for i, tk in enumerate(norm_tickers)}
    latest_prices = {tk: float(oos_prices[tk].iloc[-1]) for tk in norm_tickers}
    dry_run_report = run_alpaca_paper_dry_run(
        target_weights=latest_weights,
        latest_prices=latest_prices,
        current_positions={},
        account_equity=100_000.0,
        cash_available=100_000.0,
        risk_config=PreTradeRiskConfig(
            max_order_notional=40_000.0,  # 教程初始建仓 dry-run 演示单笔上限
            max_portfolio_turnover=1.0,
            max_single_weight=0.35,
            max_gross_exposure=0.95,
        ),
        dry_run=True,
    )

    eval_metrics = {
        "oos_days": int(len(test_env.equity_history) - 1),
        "oos_total_return": oos_stats["total_return"],
        "oos_sharpe_ann": oos_stats["sharpe_ann"],
        "oos_max_drawdown": oos_stats["max_drawdown"],
        "oos_psr": oos_stats["psr"],
        "benchmark_equal_weight_return": bm_stats["total_return"],
        "benchmark_equal_weight_sharpe_ann": bm_stats["sharpe_ann"],
        "beats_equal_weight": bool(oos_stats["total_return"] > bm_stats["total_return"]),
        "total_timesteps": int(total_timesteps),
        "dirty_dates_excluded": dirty_dates,
        "latest_target_weights": {k: round(v, 4) for k, v in latest_weights.items()},
        "latest_cash_weight": round(float(latest_w_arr[-1]), 4),
    }

    db = QuantDatabase(db_path or DEFAULT_QUANT_DB_PATH)
    db.upsert_rl_model(
        {
            "model_id": model_id,
            "framework": "finrl_sb3_and_finrl_x",
            "algorithm": algo,
            "universe": ",".join(norm_tickers),
            "status": "paper_dry_run",
            "artifact_path": str(artifact_file),
            "train_start": str(train_df.index.min())[:10],
            "train_end": str(train_df.index.max())[:10],
            "eval_metrics": eval_metrics,
            "risk_config": dry_run_report["risk_config"],
        }
    )
    db.record_validation_run(
        target_type="rl_model",
        target_id=model_id,
        engine=f"stable_baselines3_{algo.lower()}",
        stage="paper_dry_run",
        verdict="tutorial_completed_dry_run_only",
        passed=bool(dry_run_report["pretrade_risk_passed"]),
        horizon_days=eval_metrics["oos_days"],
        dataset_id="sp500_daily_3y",
        metrics=eval_metrics,
        gate={"auto_trading_enabled": False, "broker_orders_submitted": 0},
    )

    return {
        "model_id": model_id,
        "algorithm": algo,
        "universe": norm_tickers,
        "train_period": [str(train_df.index.min())[:10], str(train_df.index.max())[:10]],
        "oos_period": [str(oos_prices.index.min())[:10], str(oos_prices.index.max())[:10]],
        "artifact_path": str(artifact_file),
        "artifact_size_bytes": artifact_file.stat().st_size,
        "eval_metrics": eval_metrics,
        "dry_run_report": dry_run_report,
        "runtime": get_rl_runtime_info(),
    }


if __name__ == "__main__":
    import json

    out = run_finrl_tutorial_pipeline()
    print(json.dumps(out, ensure_ascii=False, indent=2))
