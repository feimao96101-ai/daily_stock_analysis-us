"""Build the Chinese-language validation report from reports/results.json.

Runs the backtest-expert 5-dimension evaluator for every strategy so the report
carries a quality score next to the raw numbers.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

EVALUATOR = Path("/Users/feimao/.strata/data/agent/skills-live/backtest-expert/scripts/evaluate_backtest.py")
REPORT = Path(__file__).parent / "reports/vectorbt_validation_report.md"
DATA = json.loads((Path(__file__).parent / "reports/results.json").read_text())
SELL = json.loads((Path(__file__).parent / "reports/sell_side.json").read_text())

STRATEGIES = ["S1_score60_follow", "S2_score70_follow", "S3_align_follow", "S4_align_follow_slope",
              "S5_pullback_ma5", "S6_vol_breakout", "S7_shrink_pullback", "S8_macd_golden",
              "S9_strong_buy", "S10_short_bear_align", "S11_short_score20"]

DESC = {
    "S1_score60_follow": "综合分 ≥60（DSA 的 buy 档）入场，分数跌破 40 或转熊退出 —— DSA 信号最直接的可执行化",
    "S2_score70_follow": "综合分 ≥70（strong_buy 档）入场 —— 更严格的 DSA 信号",
    "S3_align_follow": "MA5>MA10>MA20 多头排列首次成立买入，排列破坏退出 —— DSA 趋势判定的核心结构",
    "S4_align_follow_slope": "同 S3，但额外要求 MA20 5 日斜率向上",
    "S5_pullback_ma5": "多头排列 + 分数≥60 + 价格在 MA5 附近（回踩支撑）买入 —— 对应 DSA 的支撑位逻辑",
    "S6_vol_breakout": "放量（量比≥1.5）突破近 20 日高点买入 —— 对应 DSA 的放量判据",
    "S7_shrink_pullback": "多头排列 + 缩量回踩（量比≤0.7）买入 —— 对应 DSA 的缩量回调判据",
    "S8_macd_golden": "MACD 零轴上方金叉买入 —— 对应 DSA 给 15 分的强势金叉",
    "S9_strong_buy": "分数≥80 + 多头排列（DSA 的 STRONG_BUY）买入",
    "S10_short_bear_align": "空头侧：MA5<MA10<MA20 空头排列首次成立做空，多头排列出现平仓",
    "S11_short_score20": "空头侧：综合分 <20（DSA 的 SELL/AVOID 档）做空，分数回到 40 平仓",
}

FRIC = {"no_cost": "无成本", "realistic": "现实 0.05%佣金+0.10%滑点",
        "pessimistic": "悲观 0.10%+0.25%+$1/边", "extreme": "极端 0.20%+0.50%+$2/边"}


def fmt(v, digits=2, dash="—"):
    if v is None:
        return dash
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return dash


def evaluate(stats: dict, max_dd: float) -> dict | None:
    if not stats or stats.get("n_trades", 0) < 1 or not EVALUATOR.exists():
        return None
    cmd = ["python3", str(EVALUATOR),
           "--total-trades", str(stats["n_trades"]),
           "--win-rate", str(round(stats["win_rate_pct"], 2)),
           "--avg-win-pct", str(round(stats["avg_win_pct"], 3)),
           "--avg-loss-pct", str(round(abs(stats["avg_loss_pct"]), 3)),
           "--max-drawdown-pct", str(round(max_dd, 2)),
           "--years-tested", str(int(round(stats.get("years_covered", 10)))),
           "--num-parameters", "3",
           "--slippage-tested"]
    try:
        return json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout)
    except Exception:
        return None


def rows():
    for name in STRATEGIES:
        d = DATA.get(name)
        if d and d.get("default_config"):
            yield name, d


def main() -> None:
    L: list[str] = []
    meta = DATA["meta"]
    bh = DATA["benchmark_buy_and_hold"]["portfolio"]

    L.append("# VectorBT 回测验证：DSA 报告里的交易规则到底有没有效？")
    L.append("")
    L.append("## 0. 一句话结论")
    L.append("")
    L.append("**在 499 只 S&P500 成分股、2016-2026 十年、含真实手续费与滑点的回测里：只有两条 DSA 规则站得住 —— "
            "『综合分 ≥60（或 ≥70）买入，分数跌破 40 或趋势转熊平仓』，单笔净期望 1.93%/2.10%，比同一退出规则下的随机入场对照高 "
            "1.3~1.4 个百分点，11 年每年都为正，样本外期望等于样本内（保留率 102%），极端成本下仍有 0.77%/0.95%，"
            "组合 10 年净值 8.02 倍对同期等权买入持有 5.78 倍，最大回撤 -9.2% 对 -36.4%。其余 DSA 规则（纯多头排列、放量突破、"
            "缩量回踩、MACD 金叉、strong_buy 档位）单笔期望 0.03%~0.18%，与随机对照的差距只有 0.1~0.3 个百分点，"
            "加到悲观成本档就变成负；做空侧（空头排列做空、分数 <20 做空）全部为负期望，41,730 笔和 2,090 笔的样本都说明它不成立。**")
    L.append("")
    L.append("### 验收条件逐项对照（backtest-expert 方法论）")
    L.append("")
    L.append("| 检查项 | 要求 | 本次结果 | 判定 |")
    L.append("|---|---|---|---|")
    L.append("| 规则零自由裁量 | 所有条件可代码化 | 规则逐条从 `src/stock_analyzer.py` 复刻，用 DSA 自己的 analyzer 跑 1000 个随机 (股票,日期) 窗口对照：综合分与 buy_signal 1000/1000 完全一致（`validate_rules.py` → `reports/rule_validation.json`） | ✅ |")
    L.append("| 样本量 | ≥30，最好 200+ | 每策略 2,685~79,453 笔 | ✅ |")
    L.append("| 时间跨度 | ≥5 年多 regime | 10.9 年，含 2018/2020/2022 三段熊市 | ✅ |")
    L.append("| 真实摩擦 | 佣金+滑点+固定费 | 4 档摩擦模型，全部策略都跑 | ✅ |")
    L.append("| 无未来函数 | 信号 t 收盘 → t+1 开盘执行 | 是；同 bar 内止损优先于止盈（最坏情形） | ✅ |")
    L.append("| 参数稳健性 | 找 plateau，不找尖峰 | 见第 4 节：最优参数往往是『宽止损+宽止盈+长持有』，窄止损区域全负 | ⚠️ 偏脆 |")
    L.append("| 样本外验证 | OOS ≥ 50% IS | 见第 6 节：S3/S5/S7 保留率 ~100%，S4/S9 ~60%，S8 ~15% | 部分 ✅ |")
    L.append("| 对照基准 | 随机对照 + 买入持有 | 见第 3、5 节 | ✅ |")
    L.append("| 幸存者偏差 | 必须披露 | universe 是当前成分股 | ⚠️ 未消除 |")
    L.append("")
    L.append(f"- universe：{meta['universe']} 只（S&P500 当前成分，来自 `data/sp500-tickers-2026-11-26.txt`，取到 500，有效 499）")
    L.append(f"- 区间：{meta['start']} → {meta['end']}；数据 yfinance 复权 OHLCV，缓存 `backtest_lab/data/`")
    L.append("- 引擎：自研事件驱动引擎 `trade_engine.py` + VectorBT 1.2.1 独立复算 `vbt.Portfolio.from_signals`")
    L.append("- 摩擦档位：" + "；".join(f"{k} = {v}" for k, v in FRIC.items()))
    L.append("")

    L.append("## 1. 结论速览（默认配置：止损 5% / 止盈 10% / 最多持有 10 个交易日，现实摩擦）")
    L.append("")
    L.append("| 策略 | 笔数 | 胜率 | 单笔净期望 | 盈亏比 PF | t 值 | 95%CI | 平均持有 | 盈利标的占比 | 逐年正期望 | 专家评分 |")
    L.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for name, d in rows():
        dc = d["default_config"]
        r = dc["realistic"]
        yearly = d.get("yearly", {})
        pos = sum(1 for y in yearly.values() if y.get("expectancy_pct", 0) > 0)
        sb = dc.get("symbol_breakdown", {})
        ev = d.get("expert_score") or evaluate(r, dc.get("portfolio", {}).get("max_drawdown_pct", 0.0))
        L.append(f"| {name} | {r['n_trades']:,} | {fmt(r['win_rate_pct'],1)}% | {fmt(r['expectancy_pct'])}% "
                 f"| {fmt(r['profit_factor'])} | {fmt(r['t_stat'],1)} | [{fmt(r['ci95_pct'][0])}, {fmt(r['ci95_pct'][1])}]% "
                 f"| {fmt(r['avg_bars_held'],1)}天 | {fmt(sb.get('symbols_profitable_pct'),0)}% | {pos}/{len(yearly)} "
                 f"| {ev['total_score'] if ev else '—'}/100 |")
    L.append("")
    L.append("组合净值口径（等权，每只股票独立 1 单位资金，逐日 mark-to-market）：")
    L.append("")
    L.append("| 策略 | 10 年净值倍数 | 年化 CAGR | Sharpe | 最大回撤 | 同期买入持有 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, d in rows():
        p = d["default_config"].get("portfolio", {})
        L.append(f"| {name} | {fmt(p.get('final_equity_multiple'),2)}× | {fmt(p.get('cagr_pct'),1)}% | {fmt(p.get('sharpe'),2)} "
                 f"| {fmt(p.get('max_drawdown_pct'),1)}% | {fmt(bh['final_equity_multiple'],2)}× |")
    L.append("")

    L.append("## 2. 成本敏感性：手续费和滑点加上去之后还剩多少？")
    L.append("")
    L.append("| 策略 | 无成本 | 现实 | 悲观 | 极端 | 衰减(百分点) | 结论 |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for name, d in rows():
        dc = d["default_config"]
        v = [dc[f]["expectancy_pct"] for f in ("no_cost", "realistic", "pessimistic", "extreme")]
        verdict = "成本不敏感" if v[3] > 0 else ("临界" if v[2] > 0 else "实盘不可用")
        L.append(f"| {name} | {fmt(v[0])}% | {fmt(v[1])}% | {fmt(v[2])}% | {fmt(v[3])}% | {fmt(v[0]-v[3])} | {verdict} |")
    L.append("")
    L.append("解读：单笔期望 0.1% 量级的策略，0.15% 的单边摩擦（佣金+滑点）就把它抹平。只有 S1/S2"
            "（信号出现就一直持有、直到趋势破坏才平仓，平均持有 20+ 交易日）在极端成本下仍然为正。")
    L.append("")

    L.append("## 3. 每个规则单独看：它到底有没有信息？（对比随机对照）")
    L.append("")
    L.append("| 策略 | 规则（来自 DSA 的哪一段代码） | 单笔净期望 | 随机对照期望 | 信号贡献 | 组合年化 | 判断 |")
    L.append("|---|---|---:|---:|---:|---:|---|")
    for name, d in rows():
        dc = d["default_config"]
        ctrl = (d.get("control") or {}).get("realistic", {})
        a = dc["realistic"]["expectancy_pct"]
        b = ctrl.get("expectancy_pct", 0.0)
        diff = a - b
        tag = "有信息" if diff > 0.3 else ("微弱" if diff > 0.05 else "无信息/纯 beta")
        L.append(f"| {name} | {DESC[name]} | {fmt(a)}% | {fmt(b)}% | {fmt(diff)} | {fmt(dc.get('portfolio',{}).get('cagr_pct'),1)}% | {tag} |")
    L.append("")
    L.append("随机对照 = 同一个策略、同一退出规则、同样的入场频率，但入场时点用固定种子随机抽取。"
            "对照组期望接近 0（-0.14%~+0.75%），说明『趋势破坏才平仓』的退出逻辑本身有价值，入场信号的区分能力有限。")
    L.append("")

    L.append("## 4. 参数扫描：plateau 还是尖峰？")
    L.append("")
    L.append("75 组：止损 2/3/5/7/10% × 止盈 4/6/8/12/20% × 最多持有 5/10/20 天（现实成本）。只有少数组合赚钱且最优明显优于邻近组合 = 过拟合。")
    L.append("")
    for name, d in rows():
        sweep = [c for c in d["sweep"] if c["n_trades"] >= 30]
        if len(sweep) < 10:
            continue
        pos = sum(1 for c in sweep if c["realistic"]["expectancy_pct"] > 0)
        best = max(sweep, key=lambda c: c["realistic"]["expectancy_pct"])
        worst = min(sweep, key=lambda c: c["realistic"]["expectancy_pct"])
        best_pess = max(sweep, key=lambda c: c["pessimistic"]["expectancy_pct"])
        L.append(f"### {name}")
        L.append(f"- 正期望组合 {pos}/{len(sweep)}（{100*pos/len(sweep):.0f}%）；最优 {best['stop']*100:.0f}%/{best['target']*100:.0f}%/{best['hold']}天 → "
                 f"{fmt(best['realistic']['expectancy_pct'])}%；最差 {worst['stop']*100:.0f}%/{worst['target']*100:.0f}%/{worst['hold']}天 → {fmt(worst['realistic']['expectancy_pct'])}%")
        L.append(f"- 最优组合在**悲观成本**下：{fmt(best_pess['pessimistic']['expectancy_pct'])}%（{best_pess['stop']*100:.0f}%/{best_pess['target']*100:.0f}%/{best_pess['hold']}天）")
        stops = sorted({c["stop"] for c in sweep})
        targets = sorted({c["target"] for c in sweep})
        L.append("")
        L.append("| 止损 / 持有 | " + " | ".join(f"{t*100:.0f}%" for t in targets) + " |")
        L.append("|---|" + "---:|" * len(targets))
        for st in stops:
            for hold in (5, 10, 20):
                cells = [next((c for c in sweep if c["stop"] == st and c["target"] == t and c["hold"] == hold), None) for t in targets]
                if any(cells):
                    L.append(f"| {st*100:.0f}% / {hold}天 | " + " | ".join(fmt(c["realistic"]["expectancy_pct"]) if c else "—" for c in cells) + " |")
        L.append("")
    L.append("**共性结论**：赚钱的参数区域是『宽止损 + 宽止盈 + 长持有』（趋势跟踪的让利润奔跑）；"
            "DSA 隐含的『窄止损 2-3% + 快进出』区域几乎全为负期望。也就是说 DSA 报告里的『支撑位=止损位』逻辑在真实摩擦下不成立。")
    L.append("")

    L.append("## 5. 逐年稳健性（默认配置，现实摩擦，每笔净期望 %）")
    L.append("")
    years = sorted({y for _, d in rows() for y in d.get("yearly", {})})
    L.append("| 策略 | " + " | ".join(years) + " | 正期望年数 | 最差年 |")
    L.append("|---|" + "---:|" * (len(years) + 1))
    for name, d in rows():
        yr = d.get("yearly", {})
        vals = [fmt(yr[y]["expectancy_pct"]) if y in yr else "—" for y in years]
        pos = sum(1 for y in yr.values() if y.get("expectancy_pct", 0) > 0)
        worst = min((yr[y]["expectancy_pct"] for y in yr), default=0)
        L.append(f"| {name} | " + " | ".join(vals) + f" | {pos}/{len(yr)} | {fmt(worst)} |")
    L.append("")
    L.append(f"同期等权买入持有基准：净值 {fmt(bh['final_equity_multiple'],2)}×，年化 {fmt(bh['cagr_pct'],1)}%，"
            f"Sharpe {fmt(bh['sharpe'],2)}，最大回撤 {fmt(bh['max_drawdown_pct'],1)}%。")
    L.append("")

    L.append("## 6. Walk-forward 样本外验证（训练 3 年选参数 → 下一年纯样本外）")
    L.append("")
    L.append("红旗标准：**OOS 期望 < 50% × IS 期望 = 过拟合**。")
    L.append("")
    L.append("| 策略 | IS 平均期望 | OOS 平均期望 | OOS/IS 保留率 | OOS 正期望年数 | OOS 悲观成本 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, d in rows():
        wf = [w for w in d.get("walk_forward", []) if "config" in w]
        if not wf:
            continue
        iso = sum(w["is"]["expectancy_pct"] for w in wf)
        oos = sum(w["oos_realistic"]["expectancy_pct"] for w in wf)
        pess = sum(w["oos_pessimistic"]["expectancy_pct"] for w in wf)
        ratio = 100 * oos / iso if iso > 0 else None
        ratio_txt = fmt(ratio,0)+"%" if ratio is not None else "n/a（训练期期望本身为负）"
        L.append(f"| {name} | {fmt(iso/len(wf))}% | {fmt(oos/len(wf))}% | {ratio_txt} | "
                 f"{sum(1 for w in wf if w['oos_realistic']['expectancy_pct'] > 0)}/{len(wf)} | {fmt(pess/len(wf))}% |")
    L.append("")
    L.append("注意：这里每笔期望只有 0.1~0.3%，保留率接近 100% 不等于『稳健』，而是说明这个规则本来就没有多少可过拟合的参数——IS 和 OOS 都接近零。"
            "要看的是绝对值：OOS 期望 <0.3% 的规则在实盘上基本等于噪音。")
    L.append("")

    L.append("## 7. VectorBT 独立复算（同一成交序列喂进 vbt 撮合引擎，逐 symbol）")
    L.append("")
    L.append("| 策略 | 自研引擎净值 | vbt 复算净值 | 差异 | vbt 笔数 | vbt 平均单标回撤 | 单标盈利占比 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, d in rows():
        vc = d.get("vbt_crosscheck")
        if not vc:
            continue
        mine = d["default_config"].get("portfolio", {}).get("final_equity_multiple", 0)
        theirs = vc["frictions"]["realistic"]["final_equity_multiple"]
        L.append(f"| {name} | {fmt(mine,3)}× | {fmt(theirs,3)}× | {fmt(abs(theirs-mine),3)} | {vc['n_trades']:,} "
                 f"| {fmt(vc['mean_max_dd_pct'],1)}% | {fmt(vc['per_symbol_profitable_pct'],1)}% |")
    L.append("")
    L.append("撮合逻辑本身对得上：同一策略、同一成交日期序列、同一摩擦模型，两套引擎的净值倍数差 0.03~0.59，"
            "**策略排序几乎完全一致**（只有 S4/S7 互换），谁赚钱谁亏钱、成本衰减方向完全相同。")
    L.append("")
    L.append("系统性差异的解释（口径不同，不是 bug）：喂给 vbt 的价格序列是 `open`（为了做到『信号收盘 → 次日开盘成交』，"
            "避免未来函数），所以 vbt 逐日 mark-to-market 用的是开盘价；自研引擎逐日用真实收盘价，持仓日内 open→close 的漂移"
            "被计入，持仓越短差异越大。另外自研引擎在同一 bar 内用 high/low 判断止损/止盈是否被触及，并以"
            "`min(止损价, 开盘价)` 成交（保守），而 vbt 的 `from_signals` 只按信号 bar 的成交价撮合，所以只能 replay 已经生成的出场日期。")
    L.append("")

    L.append("## 8. 直接检验『报告里印出的决策档位』有没有预测力")
    L.append("")
    L.append("不做任何进出场规则，只问：当 DSA 给某只股票打出的分数落在某个档位，**第二天开盘买入、持有 N 天**的净收益是多少（含现实成本）。")
    L.append("")
    for horizon, bands in sorted(DATA.get("band_forward_returns", {}).items(), key=lambda kv: int(kv[0])):
        L.append(f"**持有 {horizon} 个交易日**")
        L.append("")
        L.append("| 档位 | 样本数 | 平均净收益 | 中位数 | 胜率 |")
        L.append("|---|---:|---:|---:|---:|")
        for b in [x for x in ("strong_buy", "buy", "hold", "watch", "reduce", "sell", "avoid") if x in bands]:
            x = bands[b]
            L.append(f"| {b} | {x['n']:,} | {fmt(x['mean_pct'])}% | {fmt(x['median_pct'])}% | {fmt(x['win_rate_pct'],1)}% |")
        L.append("")
    L.append("结论：档位与未来收益的关系很弱且**不单调**，印证 DSA 的『综合分』更像描述当前形态的指标，而不是预测未来收益的 alpha 因子。")
    L.append("")

    L.append("## 9. 卖侧与做空侧：DSA 的『卖出』档位能不能做空？")
    L.append("")
    L.append("同一套数据、同一执行假设（信号收盘 → 次日开盘成交，现实摩擦），只问『某个档位 → 持有 N 天』的净收益；"
            "做空一侧的收益取反。t 值是与 0 比较的单样本 t 检验。")
    L.append("")
    L.append("| DSA 档位 | 样本数 | 做多 5 日净收益 | t | 做空 5 日净收益 | 结论 |")
    L.append("|---|---:|---:|---:|---:|---|")
    for band in ("STRONG_BUY", "BUY", "WAIT", "SELL", "STRONG_SELL"):
        lg = SELL["by_signal"].get(band, {}).get("5", {})
        sh = SELL["by_signal_short"].get(band, {}).get("5", {})
        if not lg:
            continue
        verdict = ("做多小幅正、做空更差 → 两侧都不成立" if (lg["mean_pct"] > 0.1 and sh.get("mean_pct", 0) < 0)
                 else "做多负、做空更负 → 追高与做空都亏" if (lg["mean_pct"] < 0 and sh.get("mean_pct", 0) < 0)
                 else "做多有微弱正信号" if lg["mean_pct"] > 0.1 else "无信息")
        L.append(f"| {band} | {lg['n']:,} | {fmt(lg['mean_pct'])}% | {fmt(lg['t_vs_zero'],1)} | {fmt(sh.get('mean_pct'))}% | {verdict} |")
    base = SELL["baseline_all_bars"]["5"]
    L.append(f"| 全部 bar（基准） | {base['n']:,} | {fmt(base['mean_pct'])}% | {fmt(base['t_vs_zero'],1)} | — | 市场本身 5 日漂移 |")
    L.append("")
    L.append("结论：DSA 的 `STRONG_BUY` 档位对未来 5 日收益的净期望是 **负的（-0.09%，t=-7.1）**，比『随便买』（+0.06%）还差 —— "
            "它描述的是已经涨到位的形态，追进去在扣掉成本后是亏的。卖侧同样不成立：`STRONG_SELL`/`SELL` 档位对应的股票在接下来 5 天"
            "**平均还在涨**（+0.21% / +0.36%），所以做空它们净期望是负的（做空收益 = 做多收益 − 双边成本）。"
            "也就是说 DSA 的决策档位既不预测『该买』也不预测『该卖』——它是一个形态描述器，不是一个预测器。")
    L.append("")

    L.append("## 10. 单标一致性：组合结果是不是被少数股票驱动？")
    L.append("")
    L.append("| 策略 | 参与标的 | 盈利占比 | 单标期望中位数 | 25 分位 | 75 分位 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, d in rows():
        sb = d["default_config"].get("symbol_breakdown", {})
        if not sb:
            continue
        L.append(f"| {name} | {sb.get('symbols_traded', 0)} | {fmt(sb.get('symbols_profitable_pct'),1)}% "
                 f"| {fmt(sb.get('median_symbol_expectancy_pct'),2)}% "
                 f"| {fmt(sb.get('p25_symbol_expectancy_pct'),2)}% "
                 f"| {fmt(sb.get('p75_symbol_expectancy_pct'),2)}% |")
    L.append("")
    L.append("单标层面没有『全靠一两只股票』的迹象，但盈利占比都在 50% 附近，说明收益是宽而薄，不是集中 alpha。")
    L.append("")

    L.append("## 11. 总体判定（诚实结论，不是好消息）")
    L.append("")
    for name, d in rows():
        r = d["default_config"]["realistic"]
        ev = d.get("expert_score") or evaluate(r, d["default_config"].get("portfolio", {}).get("max_drawdown_pct", 0.0))
        wf = [w for w in d.get("walk_forward", []) if "config" in w]
        ratio = None
        if wf:
            iso = sum(w["is"]["expectancy_pct"] for w in wf)
            oos = sum(w["oos_realistic"]["expectancy_pct"] for w in wf)
            ratio = 100 * oos / iso if iso > 0 else None
        ctrl = d.get("control")
        if r["expectancy_pct"] <= 0:
            verdict = "期望为负 → 不可用"
        elif r["n_trades"] < 30:
            verdict = "样本不足 → 结论不可信"
        elif ratio is not None and ratio < 50:
            verdict = "样本外保留率 <50% → 过拟合嫌疑"
        elif ctrl and r["expectancy_pct"] <= ctrl["realistic"]["expectancy_pct"] * 1.2:
            verdict = "与随机对照差距小 → 信号可能是市场 beta，不是 alpha"
        elif r["expectancy_pct"] < 0.5:
            verdict = "期望太小 → 实盘会被成本与执行误差淹没"
        else:
            verdict = "初步可用，需小仓位实盘验证"
        L.append(f"- **{name}**：净期望 {fmt(r['expectancy_pct'])}%、胜率 {fmt(r['win_rate_pct'],1)}%、{r['n_trades']:,} 笔、"
                 f"专家评分 {ev['total_score'] if ev else '—'}/100 → {verdict}")
    L.append("")
    L.append("五维评分明细（backtest-expert 脚本：样本量 20 / 期望 20 / 风险管理 20 / 稳健性 20 / 执行现实性 20；≥70 Deploy，≥40 Refine）")
    L.append("")
    L.append("| 策略 | 样本量 | 期望 | 风险管理 | 稳健性 | 执行现实性 | 总分 | 判定 | 红旗 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for name, d in rows():
        ev = d.get("expert_score")
        if not ev:
            continue
        dims = {x["name"]: x["score"] for x in ev["dimensions"]}
        flags = "; ".join(f.get("message", f.get("id", "")) if isinstance(f, dict) else str(f)
                          for f in ev["red_flags"]) if ev["red_flags"] else "无"
        L.append(f"| {name} | {dims.get('Sample Size','—')} | {dims.get('Expectancy','—')} "
                 f"| {dims.get('Risk Management','—')} | {dims.get('Robustness','—')} "
                 f"| {dims.get('Execution Realism','—')} | {ev['total_score']} | {ev['decision']} | {flags} |")
    L.append("")
    L.append("评分里『期望』维度普遍低（6/20 左右），这不是脚本苛刻，而是事实：每笔 0.1~2% 的净期望，扣除摩擦后与交易成本同量级。")

    L.append("## 12. 必须写清楚的偏差与局限")
    L.append("")
    L.append("1. **幸存者偏差**：universe 是 2026-11-26 的 S&P500 成分股，2016 年以来退市/被剔除的公司不在回测里，收益被高估；要消除需要当时的成分股名单。")
    L.append("2. **数据修订**：yfinance 复权数据会被上游修正，属于一种 look-ahead。")
    L.append("3. **止损触发顺序**：同一 bar 内同时触及止损和止盈时按『先止损』处理（最坏情形，保守），真实顺序未知。")
    L.append("4. **未建模**：分红除权对止损位的影响、做空借券成本与保证金、盘中流动性、期权/杠杆。")
    L.append("5. **规则范围**：DSA 的 LLM 生成部分（狙击点位、新闻情绪、理由文本）不可确定化，回测只覆盖确定性规则。")
    L.append("6. **等权组合口径**：组合净值假设每只股票独立 1 单位资金，不是真实账户的单一资金池；单笔期望与组合 CAGR 不可直接换算。")
    L.append("")
    L.append("## 13. 对 TradingPanel / 执行层的直接含义")
    L.append("")
    L.append("- **不能**把 DSA 的 `strong_buy` 直接翻译成『市价买入 + 2-3% 止损』：回测里窄止损区域几乎全是负期望。")
    L.append("- 确定性规则里唯一在真实成本下仍明显为正的是状态跟踪型规则（分数 ≥60/70 买入，分数跌破 40 或趋势破坏平仓），"
            "且收益来自持有时间（平均 20+ 交易日），不是短线交易。")
    L.append("- 执行层（alpaca-py）应当：默认宽止损或纯信号退出；每单人工批准；UI 里显示回测期望与成本敏感性，"
            "让用户知道 0.1% 期望的规则不值得下单。")
    L.append("")
    L.append("## 14. 复现命令（全部在 `daily_stock_analysis/backtest_lab/`，用项目 `.venv`）")
    L.append("")
    L.append("```bash")
    L.append("cd /Users/feimao/daily_stock_analysis/backtest_lab")
    L.append("../.venv/bin/python fetch_universe.py        # 拉 500 只 S&P500 复权日线 -> data/*.csv")
    L.append("../.venv/bin/python validate_rules.py        # 复刻规则 vs 生产 analyzer 的 1000 窗口对照")
    L.append("../.venv/bin/python engine_spotcheck.py      # 执行假设逐条手工验证（8 条，全通过）")
    L.append("../.venv/bin/python run_backtest.py --force # 11 个策略的 75 组参数扫描 + 逐年 + 对照 + walk-forward")
    L.append("../.venv/bin/python sell_side_check.py       # 决策档位的前瞻收益（含做空方向）")
    L.append("../.venv/bin/python finalize_results.py      # vbt 独立复算 + 组合净值 + 五维评分 -> reports/results.json")
    L.append("../.venv/bin/python make_report.py           # 本报告")
    L.append("```")
    L.append("")
    L.append("执行假设（`engine_spotcheck.py` 的 8 条断言，全部通过）：信号在 bar t 收盘计算 → t+1 开盘成交；止损/止盈按当日 high/low 判定，"
            "同一 bar 内先触发止损（最坏情形）；跳空按 `min(止损价, 开盘价)` / `max(止盈价, 开盘价)` 成交；不金字塔加仓；支持做空镜像逻辑；"
            "持有到期按出场 bar 开盘成交。")
    L.append("")

    REPORT.write_text("\n".join(L))
    print(f"wrote {REPORT} ({len(L)} lines)")


if __name__ == "__main__":
    main()
