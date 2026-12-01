import type { PortfolioPositionItem, PortfolioSnapshotResponse } from '../types/portfolio';
import { hasPositionPrice } from './portfolioFormat';

export type HoldingRow = PortfolioPositionItem & {
  accountId: number;
  accountName: string;
};

export type HoldingSortKey = 'marketValue' | 'pnl' | 'returnPct' | 'weight' | 'symbol';
export type HoldingPnlFilter = 'all' | 'gain' | 'loss';

export type HoldingBoardRow = HoldingRow & {
  rowKey: string;
  /** Share of market value in percent, or null when it cannot be computed honestly. */
  weightPct: number | null;
};

export type HoldingSummary = {
  positionCount: number;
  gainCount: number;
  lossCount: number;
  unpricedCount: number;
  unrealizedPnl: number | null;
  unrealizedPnlPct: number | null;
  realizedPnl: number | null;
  currency: string;
};

export function holdingRowKey(row: Pick<HoldingRow, 'accountId' | 'symbol' | 'market'>): string {
  return `${row.accountId}-${row.symbol}-${row.market}`;
}

/**
 * Attach a market-value weight to each row.
 *
 * Position market values are expressed in each position's valuation currency, so a
 * portfolio-wide weight is only meaningful when every row shares one currency. With
 * mixed currencies the weight falls back to the share inside the row's own account.
 */
export function buildHoldingBoardRows(
  rows: HoldingRow[],
  snapshot: PortfolioSnapshotResponse | null,
): HoldingBoardRow[] {
  const pricedRows = rows.filter(hasPositionPrice);
  const currencies = new Set(pricedRows.map((row) => String(row.valuationCurrency || '').toUpperCase()));
  const singleCurrency = currencies.size <= 1;
  const portfolioTotal = pricedRows.reduce((sum, row) => sum + Number(row.marketValueBase || 0), 0);
  const accountTotals = new Map<number, number>();
  for (const row of pricedRows) {
    accountTotals.set(row.accountId, (accountTotals.get(row.accountId) || 0) + Number(row.marketValueBase || 0));
  }
  const accountCount = snapshot?.accounts?.length ?? 0;

  return rows.map((row) => {
    let weightPct: number | null = null;
    if (hasPositionPrice(row)) {
      const denominator = singleCurrency || accountCount <= 1
        ? portfolioTotal
        : (accountTotals.get(row.accountId) || 0);
      if (denominator > 0) {
        weightPct = (Number(row.marketValueBase || 0) / denominator) * 100;
      }
    }
    return { ...row, rowKey: holdingRowKey(row), weightPct };
  });
}

export function summarizeHoldings(
  rows: HoldingRow[],
  snapshot: PortfolioSnapshotResponse | null,
): HoldingSummary {
  let gainCount = 0;
  let lossCount = 0;
  let unpricedCount = 0;
  for (const row of rows) {
    if (!hasPositionPrice(row)) {
      unpricedCount += 1;
      continue;
    }
    const pnl = Number(row.unrealizedPnlBase || 0);
    if (pnl > 0) gainCount += 1;
    else if (pnl < 0) lossCount += 1;
  }

  const unrealizedPnl = snapshot ? Number(snapshot.unrealizedPnl) : null;
  const marketValue = snapshot ? Number(snapshot.totalMarketValue) : null;
  let unrealizedPnlPct: number | null = null;
  if (unrealizedPnl != null && marketValue != null && Number.isFinite(unrealizedPnl) && Number.isFinite(marketValue)) {
    const costBasis = marketValue - unrealizedPnl;
    if (costBasis > 0) unrealizedPnlPct = (unrealizedPnl / costBasis) * 100;
  }

  return {
    positionCount: rows.length,
    gainCount,
    lossCount,
    unpricedCount,
    unrealizedPnl: unrealizedPnl != null && Number.isFinite(unrealizedPnl) ? unrealizedPnl : null,
    unrealizedPnlPct,
    realizedPnl: snapshot && Number.isFinite(Number(snapshot.realizedPnl)) ? Number(snapshot.realizedPnl) : null,
    currency: snapshot?.currency || 'USD',
  };
}

function sortValue(row: HoldingBoardRow, key: HoldingSortKey): number | null {
  if (key === 'marketValue') return hasPositionPrice(row) ? Number(row.marketValueBase || 0) : null;
  if (key === 'pnl') return hasPositionPrice(row) ? Number(row.unrealizedPnlBase || 0) : null;
  if (key === 'returnPct') {
    return hasPositionPrice(row) && row.unrealizedPnlPct != null ? Number(row.unrealizedPnlPct) : null;
  }
  if (key === 'weight') return row.weightPct;
  return null;
}

export function filterAndSortHoldings(
  rows: HoldingBoardRow[],
  options: { query: string; pnlFilter: HoldingPnlFilter; sortKey: HoldingSortKey; sortDesc: boolean },
): HoldingBoardRow[] {
  const query = options.query.trim().toLowerCase();
  const filtered = rows.filter((row) => {
    if (query && !row.symbol.toLowerCase().includes(query) && !row.accountName.toLowerCase().includes(query)) {
      return false;
    }
    if (options.pnlFilter === 'all') return true;
    if (!hasPositionPrice(row)) return false;
    const pnl = Number(row.unrealizedPnlBase || 0);
    return options.pnlFilter === 'gain' ? pnl > 0 : pnl < 0;
  });

  const direction = options.sortDesc ? -1 : 1;
  return [...filtered].sort((left, right) => {
    if (options.sortKey === 'symbol') {
      return direction * left.symbol.localeCompare(right.symbol);
    }
    const a = sortValue(left, options.sortKey);
    const b = sortValue(right, options.sortKey);
    // Rows without a usable value always go last, regardless of direction.
    if (a == null && b == null) return 0;
    if (a == null) return 1;
    if (b == null) return -1;
    return direction * (a - b);
  });
}

function csvCell(value: string | number | null | undefined): string {
  if (value == null) return '';
  const textValue = String(value);
  return /[",\n]/.test(textValue) ? `"${textValue.replace(/"/g, '""')}"` : textValue;
}

export function buildHoldingsCsv(rows: HoldingBoardRow[], headers: string[]): string {
  const lines = [headers.map(csvCell).join(',')];
  for (const row of rows) {
    const priced = hasPositionPrice(row);
    lines.push([
      row.accountName,
      row.symbol,
      row.market,
      row.valuationCurrency,
      row.quantity,
      row.avgCost,
      priced ? row.lastPrice : null,
      priced ? Number(row.marketValueBase).toFixed(2) : null,
      priced ? Number(row.unrealizedPnlBase).toFixed(2) : null,
      priced && row.unrealizedPnlPct != null ? Number(row.unrealizedPnlPct).toFixed(2) : null,
      row.weightPct != null ? row.weightPct.toFixed(2) : null,
    ].map(csvCell).join(','));
  }
  // Prefix a BOM so spreadsheet apps detect UTF-8 for Chinese account names.
  return `${'\uFEFF'}${lines.join('\n')}\n`;
}

/** A position as returned by the Alpaca broker endpoints (string decimals). */
export type BrokerPosition = {
  symbol: string;
  qty: string;
  qty_available?: string | null;
  avg_entry_price: string | null;
  current_price: string | null;
  unrealized_pl: string | null;
  unrealized_plpc: string | null;
  market_value?: string | null;
};

function toNumber(value: string | null | undefined): number | null {
  if (value == null || value === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

export function brokerPositionsToRows(positions: BrokerPosition[], accountName: string): HoldingRow[] {
  return positions.map((position) => {
    const quantity = toNumber(position.qty) ?? 0;
    const avgCost = toNumber(position.avg_entry_price) ?? 0;
    const lastPrice = toNumber(position.current_price);
    const marketValue = toNumber(position.market_value) ?? (lastPrice != null ? lastPrice * quantity : 0);
    const pnlPct = toNumber(position.unrealized_plpc);
    return {
      accountId: 0,
      accountName,
      symbol: position.symbol,
      market: 'us',
      currency: 'USD',
      valuationCurrency: 'USD',
      quantity,
      avgCost,
      totalCost: avgCost * quantity,
      lastPrice: lastPrice ?? 0,
      marketValueBase: marketValue,
      unrealizedPnlBase: toNumber(position.unrealized_pl) ?? 0,
      unrealizedPnlPct: pnlPct == null ? null : pnlPct * 100,
      priceSource: lastPrice == null ? 'missing' : 'realtime_quote',
      priceAvailable: lastPrice != null,
    };
  });
}
