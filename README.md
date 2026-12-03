# DSA US — US Stock Quant Research & Trading

Screen the S&P 500, investigate stocks with AI, and validate strategies with factor analysis and walk-forward backtests. Connect Alpaca Paper or Live to submit limit orders after human approval.

[**Quick Start**](#quick-start) · [**Factor Study**](#factor-study-445-tested-4-passed) · [**Latest Release**](https://github.com/feimao96101-ai/daily_stock_analysis-us/releases/latest) · [**Documentation**](docs/INDEX_EN.md)

**English and Simplified Chinese** · 支持简体中文界面和中文分析报告。 [中文指南](docs/full-guide.md)

![DSA US workspace showing an NVDA analysis, AI score, US premarket session, and watchlist](docs/assets/dsa-us-nvda-workspace.png)

*NVDA workspace preview. Prices and timestamps are from the captured session.*

## Quick Start

| Path | Start here |
| --- | --- |
| **Docker** | Follow the [versioned Docker quick start](docs/releases/v1.0.1.md#quick-start-with-docker) to launch the published amd64/arm64 image, open the Web UI, and analyze AAPL. |
| **From source** | Clone the repository, install dependencies, and start the Web UI with the commands below. |
| **Scheduled analysis** | See [scheduling and notifications](docs/full-guide_EN.md#scheduled-task-configuration). |

```bash
git clone https://github.com/feimao96101-ai/daily_stock_analysis-us.git
cd daily_stock_analysis-us
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `STOCK_LIST=AAPL,NVDA,MSFT` and configure a [supported model](docs/full-guide_EN.md) in `.env`. Then run `python main.py --serve-only`, open [127.0.0.1:8000](http://127.0.0.1:8000), and analyze **AAPL**. Set `REPORT_LANGUAGE=en` for English reports or `REPORT_LANGUAGE=zh` for Simplified Chinese.

## What You Can Do

- **Find US stocks to research.** Screen an S&P 500 universe from a local daily-bar cache, then review the shortlisted symbols with charts, technical indicators, and AI-assisted analysis.
- **Follow ideas across sessions.** Track reports by New York trading date, review earlier conclusions, and manage a USD portfolio.
- **Validate strategies.** Use walk-forward evaluation, Monte Carlo, bootstrap, and factor analysis. Keep historical data, adjustment policy, and transaction costs explicit.
- **Execute approved orders.** The Alpaca panel defaults to Paper mode. After human approval, the platform automatically submits whole-share limit buys and sells. Live starts disabled, uses separate credentials and TOTP, and enforces order limits. Strategy research does not submit orders independently. Real broker fills have yet to be verified for this release.

## Factor Study: 445 Tested, 4 Passed

A recorded research run evaluated 287 external Vibe factors and 158 Alpha158 factors against a three-year S&P 500 daily-bar panel. The gate required absolute Rank IC of at least **0.02** and absolute Newey–West t-statistic of at least **2.0**. Four met both thresholds in that run: `qlib158_std60`, `qlib158_max10`, `qlib158_qtlu10`, and `alpha101_047`.

The [factor evaluation pipeline](src/quant/factor_registry_pipeline.py) aligns each day's signal with subsequent returns and uses adjusted prices for returns. Missing adjusted closes stay missing. The pass count describes this research sample, and the exact result depends on the historical dataset and external factor snapshot.

To rerun the pipeline, supply your own `data/us_daily/sp500_daily_3y.parquet` and a compatible checkout of the external Vibe factors. Run this in a disposable checkout because it writes to the local quant database.

```bash
DSA_VIBE_ALPHAS_DIR=/path/to/vibe_trading_alphas python -m src.quant.factor_registry_pipeline
```

The historical dataset and original factor snapshot are not bundled. This command reruns the method with the inputs you provide.

## Data and Support

US daily bars and quotes use configured providers such as Yahoo Finance and Finnhub. Check the source and timestamp before treating a quote as live. News search requires a configured provider such as Tavily, and AI reports require a working model. Historical research data is prepared separately.

[English guide](docs/full-guide_EN.md) · [中文指南](docs/full-guide.md) · [Report an issue](https://github.com/feimao96101-ai/daily_stock_analysis-us/issues)

_Keywords: quant · quantitative trading · algorithmic trading · trading bot · US stocks · S&P 500 · backtesting · factor investing_

## Credits and License

DSA US is based on [ZhuLinsen/daily_stock_analysis](https://github.com/ZhuLinsen/daily_stock_analysis). The original copyright and the [MIT license](LICENSE) are retained. For dependency attribution, see [Third-Party Notices](THIRD_PARTY_NOTICES.md).

DSA US is for research and education. AI reports and backtests are not investment advice.
