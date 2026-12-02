<div align="center">

# 📈 AI Stock Analysis System

[![GitHub stars](https://img.shields.io/github/stars/feimao96101-ai/daily_stock_analysis-us?style=social)](https://github.com/feimao96101-ai/daily_stock_analysis-us/stargazers)
[![arXiv](https://img.shields.io/badge/arXiv-2608.26990-b31b1b.svg)](https://arxiv.org/abs/2608.26990)
[![CI](https://github.com/feimao96101-ai/daily_stock_analysis-us/actions/workflows/ci.yml/badge.svg)](https://github.com/feimao96101-ai/daily_stock_analysis-us/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-Ready-2088FF?logo=github-actions&logoColor=white)](https://github.com/features/actions)

**Daily AI stock decisions for US stocks — S&P 500 screened, 445 factors tested, every call debated by AI analysts and written to a tamper-proof ledger.**

Analyze your watchlist daily -> generate a decision dashboard -> push to Telegram / Discord / Slack / Email / WeChat Work / Feishu.

_Keywords: AI stock analysis · stock analysis · stocks · stock market · US stocks · S&P 500 · quant · quantitative trading · quantitative finance · factor investing · alpha research · backtesting · reinforcement learning · algorithmic trading · trading bot · trading strategy · stock screening · stock screener · technical analysis · multi-agent trading · NautilusTrader · portfolio management · market data · financial data · LLM trading · AI agent_

[**About This Fork**](#-about-this-fork) · [**Product Preview**](#-product-preview) · [**Key Features**](#-key-features) · [**Quick Start**](#-quick-start) · [**Sample Output**](#-sample-output) · [**Documentation Index**](docs/INDEX_EN.md) · [**Full Guide**](docs/full-guide_EN.md)

English | [简体中文 (upstream)](https://github.com/ZhuLinsen/daily_stock_analysis#readme) | [繁體中文](docs/README_CHT.md)

</div>

## 🍴 About This Fork

> **Version: v1.0.0** — first public release of this fork (2026-12-02).
> **Source:** Forked from [ZhuLinsen/daily_stock_analysis](https://github.com/ZhuLinsen/daily_stock_analysis); upstream `main` was merged into this branch on 2026-11-28. The original MIT License © 2026 ZhuLinsen is retained (see [LICENSE](LICENSE)); additions in this fork are released under the same MIT license. This fork does not claim a specific upstream version number: the upstream CHANGELOG tops out at 3.27.0 while the upstream README mentions v3.35.0, so the merge date is used instead.
> **Focus:** A US-stock quantitative research extension. The original project is an AI-powered stock analysis system covering A-shares, Hong Kong, US, Japanese, Korean, and Taiwanese markets; this fork reorients it toward US stocks and adds quantitative validation, factors, reinforcement learning, and multi-agent governance, mainly for the maintainer's own research. The US market is entering the 23×5 era (the SEC approved 23-hour trading, five days a week, on April 10, 2026; Nasdaq and NYSE Arca target a December 6, 2026 launch), so US stock analysis needs to cover longer trading hours.

### Changed vs Upstream

- **Screening universe:** 49 stocks → S&P 500 (503 stocks).
- **Hotspots / themes:** A-share themes → US stocks; Eastmoney sectors and the Eastmoney data source were removed.
- **US tickers** are no longer zero-padded into 6-digit A-share codes (NVDA no longer becomes `00NVDA`).
- **Home page "Today's analysis"** is grouped by US Eastern trading day, showing one latest analysis per stock.
- **Alerts center** converted to US stocks.
- **Portfolio page** is USD-first; the holdings and trading tabs were merged into a single page.
- **Screening output count** now follows each strategy's `max_output`.
- **Composite score** wired into the screening pipeline; US LLM ranking re-enabled.
- **Stock Q&A** recognizes lowercase US tickers; screening pool dates use US Eastern time.
- **Backtest page** gained a "holdings-only" view.
- **Scoring / recommendation wording** conflicts fixed, prompt constraints reorganized, leftover A-share references in US flows cleaned up, news language switch added.
- **Tests** no longer read the local machine's `.env`.
- **macOS desktop launcher** `DSA.app` added, with a restart-backend button on the home page.

### Added

- **Quantitative validation library (Phase 1):** Walk-Forward, Monte Carlo, Bootstrap, Alphalens, PSR / DSR / PBO; event-driven backtesting redone with the real NautilusTrader 1.231.0 instead of a home-grown loop.
- **Factors & data (Phase 2):** 287 Vibe alphas (usable on US stocks) + 158 Alpha158 factors — 445 factors tested one by one for IC; only 4 passed the gate (|RankIC| ≥ 0.02 and |NW-t| ≥ 2.0: `qlib158_std60`, `qlib158_max10`, `qlib158_qtlu10`, `alpha101_047`); 1-minute bars for 22,057 tickers, 34.38M rows (keeping 1 month for now).
- **Reinforcement learning (Phase 3):** PyTorch + Stable-Baselines3 + Gymnasium + FinRL; PPO +5.94% out-of-sample, Sharpe 0.406 — tutorial demo only.
- **Multi-agent & governance (Phase 4):** TradingAgents 4-analyst debate, SHA-256 hash-chained decision ledger, Kill Switch (fail-closed).
- **Quant UI (Phase 5):** Top-level "Quant" section with six sub-pages (Overview / Data / Factors / Validation / Reinforcement Learning / Ledger); candlestick charts on the holdings page and stock detail pages.
- **S&P 500 daily-bar cache:** 3 years backfilled via Massive grouped daily (376,258 rows), plus a daily incremental-update scheduled task.
- **Live-trading safety gate:** Approvals bound to session, live TOTP, hard amount cap, live market orders banned, live credentials isolated in a separate chmod-600 file. Live stays disabled by default.
- **Holdings & trading panel:** Holdings board, 5-second auto refresh, limit / market orders, manual cancel and repricing — all behind human approval; decision signals backfilled against the next session's close.
- **Audit fixes (2026-12-02):** Close vs adjusted close strictly separated, overlapping walk-forward windows de-duplicated, hit rate reported per deduplicated US group with "insufficient sample" below 30 groups, validation gate requiring evidence by category.

### Optimized

- **Screening speed:** Screening used to live-fetch yfinance per stock — every ticker failed across 7 data sources and burned ~2 minutes; it now reads the local parquet cache and finishes in seconds.
- **Test suite:** 47 failing tests fixed at the root — conftest `ENV_FILE` and auth-cache isolation, LightGBM/PyTorch dual libomp isolation, K-line collapsed-state dedup.
- **Quant overview crash fixed:** The page crashed within ~30 seconds of opening; fixed with snake_case→camelCase conversion, independent progressive rendering, and full optional chaining.
- **Market-data freshness:** Close and adj_close are tracked separately, with idempotent adj_close backfill; history reports are cut off at 16:00 to prevent look-ahead.
- **Backtest accuracy:** Overlapping walk-forward windows no longer double-count returns (15 distinct validation days were counted as 55 periods).
- **Hit-rate reporting:** De-duplicated with a sample-size guard; the validation gate now requires evidence per category instead of passing on a single Sharpe number.

### Known Limitations (read before using)

- **Strategy effectiveness not validated:** None of the 7 hypotheses passed overall (H7 was strong only in period 2); no rule beat buy-and-hold. After fixing look-ahead bias, S1's 10-year return dropped from 8.02x to 1.56x. This fork is a research tool, not a verified trading system.
- **Dirty data:** On 2026-11-30, adj_close was NaN for all 503 stocks — exclude that day from analysis.
- **Not integrated:** OpenBB, RD-Agent, the LEAN engine, the full QuantDinger suite, OpenStock weekly AI news digest (referenced only for its approach).
- **Known unfixed issue:** Subprocesses are not guaranteed to exit when a scheduled task stops.
- **Data is not shipped with the repo:** Daily bars, 1-minute data, and databases (`data/`) must be backfilled by you; `.env` must be configured from `.env.example` (model keys, Tavily, Finnhub, Alpaca paper keys).

> [!TIP]
> 🔎 **Need stock ideas?** Open-source [AlphaSift](https://github.com/ZhuLinsen/alphasift): daily picks + strategy tracking → [**Today's picks (no install)**](https://alphasift.zhulinsen.tech/?lang=en)

## 🌐 Language Support

| Area | Chinese | English | Notes |
|------|---------|---------|-------|
| README & docs | ✅ Simplified + Traditional | ✅ | [简体中文 (upstream)](https://github.com/ZhuLinsen/daily_stock_analysis#readme) · [English](docs/README_EN.md) · [繁體中文](docs/README_CHT.md) |
| Analysis reports | ✅ (default) | ✅ | `REPORT_LANGUAGE`: `zh` (default) / `en` / `ko`; per-request `report_language` override supported |
| Agent Chat | ✅ | ✅ | Follows `REPORT_LANGUAGE` unless a request sets its own language |
| Web UI | ✅ | ✅ | Independent zh/en switch (saved in the browser); does not follow `REPORT_LANGUAGE` |
| Notifications | ✅ | ✅ | Rendered in the report language |
| News | ✅ | ✅ | News language switch added in this fork |

Company names, custom strategies, and text returned by data sources stay in their original language. Strategy names and descriptions show in English when the UI is set to English (built-in strategies only).

## 🖥️ Product Preview

<p align="center">
  <a href="docs/assets/readme_workspace_tour_20260510.gif"><img src="docs/assets/readme_workspace_preview.gif" alt="DSA Web workspace demo" width="640"></a><br>
  <sub>Click the GIF to view the full demo</sub>
</p>

## ✨ Key Features

| Capability | Coverage |
|------------|----------|
| AI decision reports | Core conclusion, score, trend, entry/exit levels, risk alerts, catalysts, and action checklist |
| Multi-market data | Covers A-shares, Hong Kong, US, Japanese, Korean, Taiwan stocks, and ETFs, with quotes, K-lines, technical indicators, news, announcements, fundamentals, and report context. Data-source coverage and market boundaries are documented in [market boundaries](docs/market-support_EN.md) |
| Web / desktop workspace | Manual analysis, task progress, history, full Markdown reports, backtest, portfolio, settings, and light/dark themes |
| Agent strategy chat | Multi-turn Q&A with 20 built-in strategies across Web/Bot/API |
| Smart import & autocomplete | Image, CSV/Excel, clipboard import; code/name/pinyin/alias autocomplete |
| Automation & notifications | GitHub Actions, Docker, local scheduler, FastAPI service, and WeChat Work / Feishu / Telegram / Discord / Slack / Email delivery |

> Detailed fields, fundamental P0 timeout semantics, trading rules, data-source priority, Web/API behavior, and troubleshooting live in the [Full Guide](docs/full-guide_EN.md).

### Tech Stack & Data Sources

| Type | Supported |
|------|-----------|
| AI Models | [Modelflare](https://modelflare.dev/sign-up), [x6.ai](https://console.x6pro.io/register), Gemini, OpenAI-compatible providers, DeepSeek, Qwen, Claude, Ollama |
| Market Data | [TickPlus (Recommended)](http://www.tickplus.org/register), AkShare, Tushare, Pytdx, Baostock, YFinance, Longbridge |
| News Search | [SerpAPI](https://serpapi.com/), Tavily, Bocha, Brave, MiniMax, SearXNG |
| Social Sentiment | Stock Sentiment API for Reddit / X / Polymarket, US stocks only |

> The project includes free market-data sources such as AkShare, Baostock, and YFinance and can run without extra data-source credentials. These free sources can be rate-limited, change upstream contracts, or fluctuate by network condition, so stability is not guaranteed. For scheduled runs, batch analysis, or steadier quotes, configure token-based sources such as Tushare or Longbridge; market coverage, Actions mappings, and fallback rules are documented in [Data Source Configuration](docs/full-guide_EN.md#data-source-configuration).

## 🚀 Quick Start

### Option 1: GitHub Actions (Recommended)

> Deploy in about 5 minutes, with no server and no infrastructure cost.

#### 1. Fork this repository

Click `Fork` in the upper-right corner. A star is very welcome if this project helps you.

#### 2. Configure Secrets

Open your forked repository, then go to `Settings` -> `Secrets and variables` -> `Actions` -> `New repository secret`.

**AI model configuration (configure at least one)**

Start with one provider and one API key. For multi-model routing, image recognition, local models, or advanced routing, see the [LLM Config Guide](docs/LLM_CONFIG_GUIDE_EN.md).

| Secret Name | Description | Required |
|-------------|-------------|:--------:|
| `MODELFLARE_KEY` | [Modelflare](https://modelflare.dev/sign-up) API key for leading global models at lower cost | **Recommended** |
| `LLM_X6AI_API_KEY` | [x6.ai](https://console.x6pro.io/register) API key for affordable access to 100+ models, including Claude and GPT | **Recommended** |
| `GEMINI_API_KEY` | Google Gemini API key | Optional |
| `ANTHROPIC_API_KEY` | Anthropic Claude API key | Optional |
| `OPENAI_API_KEY` | OpenAI-compatible API key, including DeepSeek and Qwen-compatible services | Optional |
| `OPENAI_BASE_URL` / `OPENAI_MODEL` | Fill these when using an OpenAI-compatible provider | Optional |

> Ollama is better suited for local or Docker deployment. GitHub Actions is usually smoother with a cloud API.

**Notification channels (configure at least one)**

| Secret Name | Description |
|-------------|-------------|
| `WECHAT_WEBHOOK_URL` | WeChat Work bot |
| `FEISHU_WEBHOOK_URL` | Feishu bot |
| `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` | Telegram |
| `DISCORD_WEBHOOK_URL` | Discord webhook |
| `SLACK_BOT_TOKEN` + `SLACK_CHANNEL_ID` | Slack bot |
| `EMAIL_SENDER` + `EMAIL_PASSWORD` | Email push |

More channels, signatures, email groups, and Markdown-to-image settings are in [Notification Configuration](docs/full-guide_EN.md#notification-channel-configuration).

**Watchlist (required)**

| Secret Name | Description | Required |
|-------------|-------------|:--------:|
| `STOCK_LIST` | Watchlist codes, such as `600519,hk00700,AAPL,7203.T,005930.KS,2330.TW`; registered-index explicit codes (e.g. `sh000016`, `930606.CSI`) are supported via the one-shot `--stocks` argument or the GitHub Actions entry — see [Index watchlist configuration](docs/full-guide_EN.md#index-watchlist-configuration) | ✅ |

**News sources (recommended)**

News search strongly improves sentiment, announcements, events, and catalyst quality. Configure at least one search provider if possible.

| Secret Name | Description | Required |
|-------------|-------------|:--------:|
| `SERPAPI_API_KEYS` | [SerpAPI](https://serpapi.com/), search-engine results for realtime financial news | **Recommended** |
| `TAVILY_API_KEYS` | Tavily, general news search API | Optional |
| `BOCHA_API_KEYS` | Bocha, Chinese search with AI summaries | Optional |
| `BRAVE_API_KEYS` | Brave Search, privacy-first search and US-stock news enrichment | Optional |
| `MINIMAX_API_KEYS` | MiniMax, structured search results | Optional |
| `SEARXNG_BASE_URLS` | Self-hosted SearXNG instances for quota-free fallback | Optional |

More search providers, social sentiment, and fallback behavior are in [Search Configuration](docs/full-guide_EN.md#search-service-configuration).

**Market data sources (optional)**

> Free sources like AkShare, Baostock, and YFinance are used by default. "Not configured" messages in the logs are informational and do not affect execution.
> For more stable data, configure the following secrets per market:

| Secret Name | Market | Description |
|-------------|:------:|-------------|
| `TICKPLUS_API_KEY` | A-shares / ETFs | [TickPlus (Recommended)](http://www.tickplus.org/register): daily bars, realtime indicators and names |
| `TUSHARE_TOKEN` | A-shares | Improves historical data stability |
| `LONGBRIDGE_OAUTH_CLIENT_ID` + `LONGBRIDGE_OAUTH_TOKEN_CACHE_B64` | HK/US stocks | Fills in volume ratio, turnover rate, P/E, and other fields |

> See [Data Source Configuration](docs/full-guide_EN.md#data-source-configuration).

#### 3. Enable Actions

Open the `Actions` tab and click `I understand my workflows, go ahead and enable them`.

#### 4. Manual Test

`Actions` -> `每日股票分析` (`.github/workflows/00-daily-analysis.yml`) -> `Run workflow` -> `Run workflow`.

#### Done

By default, the workflow runs every weekday at 18:00 Beijing time and skips non-trading days. Forced runs, trading-day checks, and resume rules are covered in the [Full Guide](docs/full-guide_EN.md#scheduled-task-configuration).

### Option 2: Local / Docker Deployment

For a Windows source install, use a short project path such as `C:\dsa`. See [installation troubleshooting](docs/FAQ_EN.md#windows-dependency-installation-fails-on-long-paths) if pip reports a path-length error.

```bash
# Clone the project
git clone https://github.com/feimao96101-ai/daily_stock_analysis-us.git && cd daily_stock_analysis-us

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env && vim .env

# Run analysis
python main.py
```

> The default branch is `wip/2026-11-28-multi-agent-snapshot`.

Common commands:

```bash
python main.py --debug --no-notify   # verbose debug logs (runs full analysis and market review; suppresses notifications only)
python main.py --dry-run --no-market-review --no-notify   # stock-pipeline dry-run without market review or push
python main.py --stocks 600519,hk00700,AAPL,2330.TW --no-market-review  # specific tickers only (skip default market review)
python main.py --market-review
python main.py --schedule
python main.py --serve-only
```

> Docker deployment, scheduling, and cloud-server WebUI access are documented in the [Full Guide](docs/full-guide_EN.md).

### Install as an agent plugin

This repo ships an agent-agnostic marketplace at [`.agents/plugins/marketplace.json`](.agents/plugins/marketplace.json). The plugin lives in [`plugin/`](plugin/). The `stock_analyzer` skill **drives an already deployed and configured DSA checkout** (or a running DSA service); it does not ship the `src/` runtime. Marketplace installs typically cache only `plugin/`. The skill body is at `plugin/skills/stock_analyzer/SKILL.md`; repo-root `SKILL.md` is a plain-file copy for OpenClaw/docs and `core.symlinks=false` checkouts. Repo-maintenance skills (`analyze-issue`, etc.) are not shipped in the plugin.

**Codex:**

```bash
codex plugin marketplace add feimao96101-ai/daily_stock_analysis-us
codex plugin add daily-stock-analysis@daily-stock-analysis
```

**Claude Code:**

```bash
/plugin marketplace add feimao96101-ai/daily_stock_analysis-us
/plugin install daily-stock-analysis@daily-stock-analysis
```

Local checkout: `codex plugin marketplace add /path/to/daily_stock_analysis-us`. Before using the skill, deploy and configure DSA per the [Full Guide](docs/full-guide_EN.md), or point the agent at an existing checkout via `DSA_REPO_ROOT` / asking the user (examples `chdir` into that root so relative `DATABASE_PATH` / market-review locks match the Web process). In-chat market review with `send_notification=False` requires a checkout that supports that parameter; older checkouts such as v3.35.0 should be updated first to avoid `TypeError` or accidental pushes. For HTTP, see [OpenClaw integration](docs/openclaw-skill-integration.md) / [Grok Bot integration](docs/grok-bot-integration.md): in-chat stock analysis must send `"notify": false`, and market review must send `"send_notification": false`. The optional read-only MCP server (`python -m src.mcp_server`, dependency `mcp>=1.0.0,<2`) is likewise configured manually from a full checkout per the [Full Guide](docs/full-guide_EN.md#read-only-mcp-stdio-server-optional); it is not bundled in the plugin package.

## 📱 Sample Output

### Decision Dashboard

```markdown
🎯 2026-02-08 Decision Dashboard
Analyzed 3 stocks | 🟢 Buy:0 🟡 Watch:2 🔴 Sell:1

📊 Summary
🟡 000657: Watch | Score 65 | Bullish
🟡 600105: Watch | Score 48 | Range-bound
🔴 300260: Sell | Score 35 | Bearish

🚨 Risk Alerts:
Risk 1: Main-force funds showed notable outflow.
Risk 2: Chip concentration suggests short-term resistance.

✨ Positive Catalysts:
Catalyst 1: AI-server supply-chain exposure remains a market focus.
Catalyst 2: Recent earnings growth provides fundamental support.
```

### Market Review

```markdown
🎯 2026-01-10 Market Review

📊 Major Indices
- SSE Composite: 3250.12 (🟢+0.85%)
- SZSE Component: 10521.36 (🟢+1.02%)
- ChiNext: 2156.78 (🟢+1.35%)

📈 Market Breadth
Up: 3920 | Down: 1349 | Limit up: 155 | Limit down: 3

🔥 Sector Performance
Leading: Internet Services, Media & Entertainment, Minor Metals
Lagging: Insurance, Airlines & Airports, Solar Equipment
```

## ⚙️ Configuration

Full environment variables, model routing, notification channels, data-source priority, trading rules, fundamental P0 semantics, and deployment details are in the [Full Guide](docs/full-guide_EN.md).

## 🖥️ Web UI

The Web workspace supports settings, task monitoring, manual analysis, history reports, full Markdown reports, Agent strategy chat, backtest, portfolio management, smart import, and light/dark themes.

```bash
python main.py --webui
python main.py --webui-only
```

Visit `http://127.0.0.1:8000`. Authentication, smart import, autocomplete, report copying, and cloud-server access are documented in [Local WebUI Management](docs/full-guide_EN.md#local-webui-management-interface).

## 🤖 Agent Strategy Chat

After configuring any available AI API key, the Web `/chat` page can use strategy chat. Set `AGENT_MODE=false` only if you want to disable it explicitly.

- Built-in strategies include moving-average crossovers, Chan theory, Elliott wave, bull trend, hot themes, event-driven, growth quality, expectation repricing, and more
- Calls realtime quotes, K-line data, technical indicators, news, and risk context
- Supports follow-up questions, session export, notification sending, and background execution
- Supports custom strategy files and experimental multi-agent orchestration

> Agent parameters, `skill` naming compatibility, multi-agent mode, and budget guards are covered in the [Full Guide](docs/full-guide_EN.md#local-webui-management-interface) and [LLM Config Guide](docs/LLM_CONFIG_GUIDE_EN.md).

## 📞 Contact & Feedback

Questions, bug reports, and suggestions: please open an issue at [feimao96101-ai/daily_stock_analysis-us Issues](https://github.com/feimao96101-ai/daily_stock_analysis-us/issues).

For the original upstream project, see [ZhuLinsen/daily_stock_analysis](https://github.com/ZhuLinsen/daily_stock_analysis).

## 📄 License

[MIT License](LICENSE) © 2026 ZhuLinsen

Additions in this fork are released under the same MIT license. If you use or build on this project, attribution with a link back to this repository is appreciated.

## ⚠️ Disclaimer

This project is for informational and educational purposes only. AI-generated analysis is not investment advice. Stock market investing involves risk; do your own research and consult a licensed financial advisor when needed.
