# backtest_lab — DSA 交易规则的 VectorBT 回测验证

目的：把 DSA（`src/stock_analyzer.py` 里确定性的那部分规则）抽成可执行的进出场规则，
在 499 只 S&P500 成分股、2016-01-01 → 2026-11-25 的历史数据上，带真实手续费/滑点/固定费回测，
并做参数扫描、逐年稳健性、随机对照、walk-forward 样本外验证，以及用 VectorBT 独立复算交叉验证。

## 文件

| 文件 | 作用 |
|---|---|
| `fetch_universe.py` | yfinance 拉 503 只成分股日线（2016→2026-11-26），存 `data/<SYMBOL>.csv` |
| `dsa_rules.py` | 向量化复刻 DSA 的 MA/MACD/RSI/量比/支撑阻力/趋势判定/综合分（与 DSA 自身 analyzer 100% 一致，见 `engine_spotcheck.py`) |
| `trade_engine.py` | 事件驱动撮合：信号 t 收盘 → t+1 开盘成交；bar 内 high/low 触发止损/止盈；4 档摩擦模型；做空镜像 |
| `run_backtest.py` | 11 个策略（S1–S11）× 75 组参数 × 4 档成本；逐年统计；随机入场对照；walk-forward |
| `finalize_results.py` | 合并 part_A–E → `reports/results.json`；补 band 前向收益、vbt 复算、组合净值、专家评分 |
| `add_walkforward.py` | 补 S1/S2 的 walk-forward（signal-only 阈值扫描） |
| `sell_side_check.py` | 卖侧/做空侧独立检验 → `reports/sell_side.json` |
| `make_report.py` | 读 `reports/results.json` + `reports/sell_side.json` → `reports/vectorbt_validation_report.md` |
| `quick_summary.py` | 终端快速摘要 |

## 复现

```bash
cd /Users/feimao/daily_stock_analysis/backtest_lab
../.venv/bin/python fetch_universe.py                 # 一次性，已完成
../.venv/bin/python run_backtest.py --out reports/results.json   # 有断点续跑；--force 重算
../.venv/bin/python finalize_results.py
../.venv/bin/python add_walkforward.py
../.venv/bin/python sell_side_check.py
../.venv/bin/python make_report.py
```

## 口径与已知限制

- 幸存者偏差：universe 是当前成分股，2016 年以来退市/被剔除的不在其中 → 收益被高估。
- 组合净值是「每只股票独立 1 单位资金、逐日 mark-to-market」的等权口径，不是真实单一资金池。
- 同一 bar 内同时触及止损与止盈时按「先止损」处理（最坏情形，保守）。
- LLM 生成的部分（狙击点位、理由文本、新闻情绪）不可确定化，回测只覆盖确定性规则。
- 做空侧未建模借券成本与保证金。

结论见 `reports/vectorbt_validation_report.md`。
