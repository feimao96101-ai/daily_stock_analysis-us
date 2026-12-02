import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CandlestickSeries,
  ColorType,
  HistogramSeries,
  createChart,
  type IChartApi,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import apiClient from '../../api/index';
import { Card } from '../common';

export interface KlineBar {
  timestamp: string;
  ticker: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

interface KlineApiResponse {
  ticker: string;
  resample: string;
  count: number;
  bars: KlineBar[];
}

export type KlineInterval = '1D' | '5m' | '15m' | '60m';

interface LightweightKlineChartProps {
  /** 初始股票代码，如 AAPL */
  ticker: string;
  /** 可选候选标的列表（如持仓列表），提供快速切换按钮 */
  candidateTickers?: string[];
  /** 是否允许用户输入切换标的 */
  allowTickerInput?: boolean;
  /** 卡片标题 */
  heading?: string;
  /** 图表高度（px） */
  height?: number;
  /** 是否默认展开并自动拉取；在个股报告页可默认展开，失败静默兜底 */
  defaultExpanded?: boolean;
}

function toChartTime(ts: string, interval: KlineInterval): Time {
  if (interval === '1D' && /^\d{4}-\d{2}-\d{2}$/.test(ts)) {
    return ts as Time;
  }
  const ms = Date.parse(ts);
  return Math.floor(ms / 1000) as UTCTimestamp;
}

/**
 * 基于真实 TradingView `lightweight-charts` v5 的交互式 K 线图组件（蜡烛图 + 成交量）。
 * 支持本地 S&P 500 日线（1D）与美股 1 分钟 Parquet 重采样（5m / 15m / 60m）。
 */
export const LightweightKlineChart: React.FC<LightweightKlineChartProps> = ({
  ticker,
  candidateTickers = [],
  allowTickerInput = false,
  heading = 'K 线图（lightweight-charts）',
  height = 280,
  defaultExpanded = true,
}) => {
  const [expanded, setExpanded] = useState(defaultExpanded);
  const [activeTicker, setActiveTicker] = useState(() => (ticker || 'AAPL').trim().toUpperCase());
  const [draftTicker, setDraftTicker] = useState(() => (ticker || 'AAPL').trim().toUpperCase());
  const [interval, setInterval] = useState<KlineInterval>('1D');
  const [bars, setBars] = useState<KlineBar[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);

  useEffect(() => {
    const next = (ticker || '').trim().toUpperCase();
    if (next && next !== activeTicker) {
      setActiveTicker(next);
      setDraftTicker(next);
    }
  }, [ticker]);

  const fetchBars = useCallback(async (sym: string, tf: KlineInterval) => {
    if (!sym) return;
    setLoading(true);
    setError(null);
    try {
      const url =
        tf === '1D'
          ? `/api/v1/quant/data/daily/${encodeURIComponent(sym)}`
          : `/api/v1/quant/data/minute/${encodeURIComponent(sym)}`;
      const params = tf === '1D' ? { limit: 180 } : { resample: tf, limit: 240 };
      const resp = await apiClient.get<KlineApiResponse>(url, { params });
      setBars(Array.isArray(resp.data?.bars) ? resp.data.bars : []);
    } catch (err: unknown) {
      setBars([]);
      setError(err instanceof Error ? err.message : 'K 线数据加载失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!expanded || !activeTicker) return;
    void fetchBars(activeTicker, interval);
  }, [expanded, activeTicker, interval, fetchBars]);

  useEffect(() => {
    if (!expanded || !containerRef.current || bars.length === 0) {
      return;
    }
    const el = containerRef.current;
    // 在无 matchMedia 或无 canvas 2D 上下文的测试 DOM 中安全跳过图形绘制
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    try {
      const testCanvas = document.createElement('canvas');
      if (!testCanvas.getContext || !testCanvas.getContext('2d')) {
        return;
      }
    } catch {
      return;
    }
    let chart: IChartApi | null = null;
    try {
      chart = createChart(el, {
        width: el.clientWidth || 640,
        height,
        layout: {
          background: { type: ColorType.Solid, color: 'transparent' },
          textColor: '#94a3b8',
        },
        grid: {
          vertLines: { color: 'rgba(148, 163, 184, 0.12)' },
          horzLines: { color: 'rgba(148, 163, 184, 0.12)' },
        },
        rightPriceScale: {
          borderColor: 'rgba(148, 163, 184, 0.2)',
        },
        timeScale: {
          borderColor: 'rgba(148, 163, 184, 0.2)',
          timeVisible: interval !== '1D',
        },
      });
      chartRef.current = chart;

      const candleSeries = chart.addSeries(CandlestickSeries, {
        upColor: '#10b981',
        downColor: '#ef4444',
        borderVisible: false,
        wickUpColor: '#10b981',
        wickDownColor: '#ef4444',
      });
      const volSeries = chart.addSeries(HistogramSeries, {
        priceFormat: { type: 'volume' },
        priceScaleId: '',
      });
      volSeries.priceScale().applyOptions({
        scaleMargins: { top: 0.78, bottom: 0 },
      });

      const candleData = bars.map((b) => ({
        time: toChartTime(b.timestamp, interval),
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }));
      const volData = bars.map((b) => ({
        time: toChartTime(b.timestamp, interval),
        value: b.volume,
        color: b.close >= b.open ? 'rgba(16, 185, 129, 0.28)' : 'rgba(239, 68, 68, 0.28)',
      }));

      candleSeries.setData(candleData);
      volSeries.setData(volData);
      chart.timeScale().fitContent();
    } catch {
      // 在无 canvas 的测试 DOM 中安全跳过图形绘制
      chart = null;
    }

    const handleResize = () => {
      if (chart && el.clientWidth > 0) {
        chart.applyOptions({ width: el.clientWidth });
      }
    };
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
      if (chart) {
        chart.remove();
        chartRef.current = null;
      }
    };
  }, [expanded, bars, interval, height]);

  const uniqueCandidates = Array.from(
    new Set(candidateTickers.map((c) => c.trim().toUpperCase()).filter(Boolean)),
  ).slice(0, 12);

  return (
    <Card variant="bordered" padding="md">
      <div data-testid="lightweight-kline-card">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="label-uppercase">{heading}</span>
          {expanded ? (
            <span className="rounded bg-elevated px-1.5 py-0.5 font-mono text-xs text-foreground">
              {activeTicker}
            </span>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {expanded ? (
            <>
              {(['1D', '5m', '15m', '60m'] as KlineInterval[]).map((tf) => (
                <button
                  key={tf}
                  type="button"
                  onClick={() => setInterval(tf)}
                  className={`rounded-md border px-2 py-0.5 text-[11px] transition-colors ${
                    interval === tf
                      ? 'border-primary/70 bg-primary/15 text-foreground'
                      : 'border-border/60 text-secondary-text hover:text-foreground'
                  }`}
                >
                  {tf}
                </button>
              ))}
            </>
          ) : null}
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            className="rounded-md border border-border/60 px-2 py-0.5 text-[11px] text-secondary-text hover:text-foreground"
          >
            {expanded ? '收起 K 线' : '展开 K 线'}
          </button>
        </div>
      </div>

      {expanded ? (
        <div className="mt-3 space-y-2.5">
          {(allowTickerInput || uniqueCandidates.length > 0) ? (
            <div className="flex flex-wrap items-center gap-2">
              {allowTickerInput ? (
                <form
                  className="flex items-center gap-1.5"
                  onSubmit={(e) => {
                    e.preventDefault();
                    const cleaned = draftTicker.trim().toUpperCase();
                    if (cleaned) setActiveTicker(cleaned);
                  }}
                >
                  <input
                    type="text"
                    value={draftTicker}
                    onChange={(e) => setDraftTicker(e.target.value)}
                    placeholder="输入美股代码如 AAPL"
                    className="input-surface h-7 w-32 rounded-lg border px-2 text-xs font-mono uppercase"
                  />
                  <button
                    type="submit"
                    className="rounded-lg border border-primary/50 bg-primary/10 px-2.5 py-1 text-xs text-foreground"
                  >
                    切换
                  </button>
                </form>
              ) : null}

              {uniqueCandidates.map((sym) => (
                <button
                  key={sym}
                  type="button"
                  onClick={() => {
                    setActiveTicker(sym);
                    setDraftTicker(sym);
                  }}
                  className={`rounded-md border px-2 py-0.5 font-mono text-[11px] ${
                    activeTicker === sym
                      ? 'border-primary/70 bg-primary/15 text-foreground'
                      : 'border-border/60 text-secondary-text hover:text-foreground'
                  }`}
                >
                  {sym}
                </button>
              ))}
            </div>
          ) : null}

          {loading ? (
            <div className="flex h-36 items-center justify-center text-xs text-muted-text">
              正在加载 {activeTicker} ({interval}) K 线数据...
            </div>
          ) : error ? (
            <div className="flex h-24 items-center justify-center text-xs text-muted-text">
              暂无 {activeTicker} ({interval}) 本地 K 线数据（{error}）
            </div>
          ) : bars.length === 0 ? (
            <div className="flex h-24 items-center justify-center text-xs text-muted-text">
              本地 {interval === '1D' ? '日线' : '1 分钟'} Parquet 暂未收录 {activeTicker}
            </div>
          ) : (
            <>
              <div ref={containerRef} style={{ height }} className="w-full" />
              <div className="flex items-center justify-between text-[11px] text-muted-text font-mono">
                <span>
                  区间：{bars[0].timestamp} ~ {bars[bars.length - 1].timestamp}（{bars.length} 根）
                </span>
                <span>
                  最新收盘：{bars[bars.length - 1].close.toFixed(2)}
                </span>
              </div>
            </>
          )}
        </div>
      ) : null}
      </div>
    </Card>
  );
};
