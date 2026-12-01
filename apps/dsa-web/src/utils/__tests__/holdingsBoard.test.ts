import { describe, expect, it } from 'vitest';
import type { PortfolioSnapshotResponse } from '../../types/portfolio';
import {
  brokerPositionsToRows,
  buildHoldingBoardRows,
  buildHoldingsCsv,
  filterAndSortHoldings,
  summarizeHoldings,
} from '../holdingsBoard';
import type { HoldingRow } from '../holdingsBoard';

function row(overrides: Partial<HoldingRow>): HoldingRow {
  return {
    accountId: 1,
    accountName: '主账户',
    symbol: '600519',
    market: 'cn',
    currency: 'CNY',
    quantity: 100,
    avgCost: 10,
    totalCost: 1000,
    lastPrice: 12,
    marketValueBase: 1200,
    unrealizedPnlBase: 200,
    unrealizedPnlPct: 20,
    valuationCurrency: 'CNY',
    priceSource: 'realtime_quote',
    priceAvailable: true,
    ...overrides,
  };
}

function snapshot(overrides: Partial<PortfolioSnapshotResponse> = {}): PortfolioSnapshotResponse {
  return {
    asOf: '2026-12-01',
    costMethod: 'fifo',
    currency: 'CNY',
    accountCount: 1,
    totalCash: 0,
    totalMarketValue: 2000,
    totalEquity: 2000,
    realizedPnl: 50,
    unrealizedPnl: 400,
    feeTotal: 0,
    taxTotal: 0,
    fxStale: false,
    accounts: [],
    ...overrides,
  };
}

describe('holdingsBoard', () => {
  it('computes portfolio weights and leaves unpriced rows without weight', () => {
    const rows = buildHoldingBoardRows([
      row({ symbol: 'A', marketValueBase: 1500 }),
      row({ symbol: 'B', marketValueBase: 500 }),
      row({ symbol: 'C', marketValueBase: 0, priceAvailable: false, priceSource: 'missing' }),
    ], snapshot());
    expect(rows.map((item) => item.weightPct)).toEqual([75, 25, null]);
  });

  it('falls back to in-account weights when valuation currencies are mixed', () => {
    const rows = buildHoldingBoardRows([
      row({ accountId: 1, symbol: 'A', marketValueBase: 300 }),
      row({ accountId: 1, symbol: 'B', marketValueBase: 100 }),
      row({ accountId: 2, symbol: 'AAPL', marketValueBase: 50, valuationCurrency: 'USD' }),
    ], snapshot({ accounts: [{} as never, {} as never] }));
    expect(rows.map((item) => item.weightPct)).toEqual([75, 25, 100]);
  });

  it('summarizes gain and loss counts and cost-based return', () => {
    const summary = summarizeHoldings([
      row({ unrealizedPnlBase: 10 }),
      row({ unrealizedPnlBase: -5 }),
      row({ priceAvailable: false, priceSource: 'missing' }),
    ], snapshot());
    expect(summary).toMatchObject({ gainCount: 1, lossCount: 1, unpricedCount: 1, realizedPnl: 50 });
    expect(summary.unrealizedPnlPct).toBeCloseTo(25);
  });

  it('sorts with unpriced rows last and filters by query and P/L', () => {
    const rows = buildHoldingBoardRows([
      row({ symbol: 'LOW', marketValueBase: 100, unrealizedPnlBase: -1 }),
      row({ symbol: 'HIGH', marketValueBase: 900 }),
      row({ symbol: 'NOPX', priceAvailable: false, priceSource: 'missing' }),
    ], snapshot());
    const asc = filterAndSortHoldings(rows, { query: '', pnlFilter: 'all', sortKey: 'marketValue', sortDesc: false });
    expect(asc.map((item) => item.symbol)).toEqual(['LOW', 'HIGH', 'NOPX']);
    const losers = filterAndSortHoldings(rows, { query: '', pnlFilter: 'loss', sortKey: 'marketValue', sortDesc: true });
    expect(losers.map((item) => item.symbol)).toEqual(['LOW']);
    const searched = filterAndSortHoldings(rows, { query: 'hi', pnlFilter: 'all', sortKey: 'symbol', sortDesc: false });
    expect(searched.map((item) => item.symbol)).toEqual(['HIGH']);
  });

  it('exports escaped CSV with a UTF-8 BOM', () => {
    const rows = buildHoldingBoardRows([row({ accountName: '华泰,A股' })], snapshot());
    const csv = buildHoldingsCsv(rows, ['账户', '代码']);
    expect(csv.charCodeAt(0)).toBe(0xfeff);
    expect(csv).toContain('"华泰,A股",600519,cn,CNY,100,10,12,1200.00,200.00,20.00,100.00');
  });

  it('maps Alpaca positions into USD board rows', () => {
    const [mapped] = brokerPositionsToRows([{
      symbol: 'NVDA', qty: '4', avg_entry_price: '100', current_price: '110',
      unrealized_pl: '40', unrealized_plpc: '0.1', market_value: null,
    }], 'Paper');
    expect(mapped).toMatchObject({
      symbol: 'NVDA', quantity: 4, avgCost: 100, lastPrice: 110, marketValueBase: 440,
      unrealizedPnlBase: 40, valuationCurrency: 'USD', priceAvailable: true,
    });
    expect(mapped.unrealizedPnlPct).toBeCloseTo(10);
  });
});
