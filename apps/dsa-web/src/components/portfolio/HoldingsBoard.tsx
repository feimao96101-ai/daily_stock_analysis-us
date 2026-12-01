import type React from 'react';
import { useMemo, useState } from 'react';
import { Download, FileUp, PenLine, Search } from 'lucide-react';
import { Card, EmptyState } from '../common';
import type { PortfolioSnapshotResponse } from '../../types/portfolio';
import {
  formatMoney,
  formatPositionMoney,
  formatPositionPrice,
  formatSignedPct,
  getPositionPriceLabel,
  hasPositionPrice,
} from '../../utils/portfolioFormat';
import {
  buildHoldingBoardRows,
  buildHoldingsCsv,
  filterAndSortHoldings,
  summarizeHoldings,
} from '../../utils/holdingsBoard';
import type {
  HoldingBoardRow,
  HoldingPnlFilter,
  HoldingRow,
  HoldingSortKey,
} from '../../utils/holdingsBoard';

export type QuickTradeMode = 'add' | 'reduce' | 'close';
export type HoldingsJumpTarget = 'trade' | 'csv';

type BoardLanguage = 'zh' | 'en';

const BOARD_TEXT = {
  zh: {
    title: '持仓看板',
    count: '共 {count} 项',
    unrealizedPnl: '浮动盈亏',
    realizedPnl: '已实现盈亏',
    holdings: '持仓只数',
    gainLoss: '盈利 {gain} · 亏损 {loss}',
    unpriced: '缺价 {count}',
    searchPlaceholder: '搜索代码或账户',
    sortBy: '排序',
    sortMarketValue: '按市值',
    sortPnl: '按盈亏',
    sortReturn: '按收益率',
    sortWeight: '按占比',
    sortSymbol: '按代码',
    desc: '降序',
    asc: '升序',
    filterAll: '全部',
    filterGain: '盈利',
    filterLoss: '亏损',
    recordTrade: '录入交易',
    importCsv: '导入 CSV',
    exportCsv: '导出持仓',
    account: '账户',
    code: '代码',
    quantity: '数量',
    avgCost: '均价',
    lastPrice: '现价',
    marketValue: '市值',
    pnl: '浮动盈亏',
    returnPct: '收益率',
    weight: '占比',
    weightHint: '多币种组合按账户内占比计算',
    action: '操作',
    add: '买入',
    reduce: '卖出',
    close: '清仓',
    analyze: '分析',
    submitting: '提交中',
    noMatchTitle: '没有符合条件的持仓',
    noMatchDescription: '换个关键词或筛选条件试试。',
    clearFilters: '清除筛选',
    emptyTitle: '当前无持仓数据',
    emptyDescription: '录入第一笔买入交易，或从券商导出的 CSV 批量导入，这里就会出现你的持仓看板。',
    recordFirstTrade: '录入第一笔交易',
    loadingTitle: '刷新中...',
    unavailableTitle: '持仓快照不可用',
    unavailableDescription: '无法确认持仓数量或估值，请刷新重试。',
    csvHeaders: ['账户', '代码', '市场', '币种', '数量', '均价', '现价', '市值', '浮动盈亏', '收益率%', '占比%'],
    csvFilename: '持仓',
  },
  en: {
    title: 'Holdings board',
    count: '{count} items',
    unrealizedPnl: 'Unrealized P/L',
    realizedPnl: 'Realized P/L',
    holdings: 'Holdings',
    gainLoss: '{gain} up · {loss} down',
    unpriced: '{count} unpriced',
    searchPlaceholder: 'Search code or account',
    sortBy: 'Sort',
    sortMarketValue: 'Market value',
    sortPnl: 'P/L',
    sortReturn: 'Return',
    sortWeight: 'Weight',
    sortSymbol: 'Code',
    desc: 'Desc',
    asc: 'Asc',
    filterAll: 'All',
    filterGain: 'Gainers',
    filterLoss: 'Losers',
    recordTrade: 'Record trade',
    importCsv: 'Import CSV',
    exportCsv: 'Export',
    account: 'Account',
    code: 'Code',
    quantity: 'Quantity',
    avgCost: 'Avg cost',
    lastPrice: 'Last price',
    marketValue: 'Market value',
    pnl: 'Unrealized P/L',
    returnPct: 'Return',
    weight: 'Weight',
    weightHint: 'Mixed-currency portfolios use the weight within each account',
    action: 'Actions',
    add: 'Buy',
    reduce: 'Sell',
    close: 'Close',
    analyze: 'Analyze',
    submitting: 'Submitting',
    noMatchTitle: 'No matching holdings',
    noMatchDescription: 'Try another keyword or filter.',
    clearFilters: 'Clear filters',
    emptyTitle: 'No positions',
    emptyDescription: 'Record your first buy trade or import a broker CSV export to see your holdings here.',
    recordFirstTrade: 'Record first trade',
    loadingTitle: 'Refreshing...',
    unavailableTitle: 'Portfolio snapshot unavailable',
    unavailableDescription: 'Holdings and valuation are unknown. Refresh to try again.',
    csvHeaders: ['Account', 'Code', 'Market', 'Currency', 'Quantity', 'Avg cost', 'Last price', 'Market value', 'Unrealized P/L', 'Return %', 'Weight %'],
    csvFilename: 'holdings',
  },
} as const;

function fill(template: string, values: Record<string, string | number>): string {
  return template.replace(/\{(\w+)\}/g, (_, key: string) => String(values[key] ?? ''));
}

/** 收益/收益率沿用 A 股习惯：红涨绿跌，0 保持中性。 */
function pnlTone(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value) || value === 0) return 'text-foreground';
  return value > 0 ? 'text-price-up' : 'text-price-down';
}

function downloadCsv(content: string, filename: string): void {
  const blob = new Blob([content], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

const CONTROL_CLASS =
  'h-9 rounded-lg border border-white/10 bg-white/[0.03] px-3 text-sm text-foreground focus:border-cyan/50 focus:outline-none';

type HoldingsBoardProps = {
  language: BoardLanguage;
  rows: HoldingRow[];
  snapshot: PortfolioSnapshotResponse | null;
  isLoading: boolean;
  notice?: React.ReactNode;
  signalColumnTitle: string;
  renderSignal: (rowKey: string) => React.ReactNode;
  analyzingKeys: Record<string, boolean>;
  onAnalyze: (row: HoldingBoardRow) => void;
  onQuickTrade: (row: HoldingBoardRow, mode: QuickTradeMode) => void;
  /** Ledger accounts jump to the manual entry forms; omit for broker accounts. */
  onJump?: (target: HoldingsJumpTarget) => void;
  /** Extra toolbar buttons, e.g. "Place order" for broker accounts. */
  toolbarExtra?: React.ReactNode;
  emptyDescription?: string;
  emptyAction?: React.ReactNode;
  /** Label for the second summary stat (defaults to realized P/L). */
  realizedLabel?: string;
};

export const HoldingsBoard: React.FC<HoldingsBoardProps> = ({
  language,
  rows,
  snapshot,
  isLoading,
  notice,
  signalColumnTitle,
  renderSignal,
  analyzingKeys,
  onAnalyze,
  onQuickTrade,
  onJump,
  toolbarExtra,
  emptyDescription,
  emptyAction,
  realizedLabel,
}) => {
  const text = BOARD_TEXT[language];
  const [query, setQuery] = useState('');
  const [pnlFilter, setPnlFilter] = useState<HoldingPnlFilter>('all');
  const [sortKey, setSortKey] = useState<HoldingSortKey>('marketValue');
  const [sortDesc, setSortDesc] = useState(true);

  const boardRows = useMemo(() => buildHoldingBoardRows(rows, snapshot), [rows, snapshot]);
  const summary = useMemo(() => summarizeHoldings(rows, snapshot), [rows, snapshot]);
  const visibleRows = useMemo(
    () => filterAndSortHoldings(boardRows, { query, pnlFilter, sortKey, sortDesc }),
    [boardRows, query, pnlFilter, sortKey, sortDesc],
  );
  const hasFilters = query.trim() !== '' || pnlFilter !== 'all';
  const mixedCurrencies = new Set(boardRows.map((row) => row.valuationCurrency)).size > 1;

  const handleExport = () => {
    const csv = buildHoldingsCsv(visibleRows, [...text.csvHeaders]);
    const date = (snapshot?.asOf || new Date().toISOString()).slice(0, 10);
    downloadCsv(csv, `${text.csvFilename}-${date}.csv`);
  };

  const jumpButtons = onJump ? (
    <>
      <button type="button" className="btn-secondary inline-flex items-center gap-1.5 text-xs px-3 py-1.5" onClick={() => onJump('trade')}>
        <PenLine className="h-3.5 w-3.5" aria-hidden="true" />
        {text.recordTrade}
      </button>
      <button type="button" className="btn-secondary inline-flex items-center gap-1.5 text-xs px-3 py-1.5" onClick={() => onJump('csv')}>
        <FileUp className="h-3.5 w-3.5" aria-hidden="true" />
        {text.importCsv}
      </button>
    </>
  ) : null;

  return (
    <Card padding="md" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-baseline gap-2">
          <h2 className="text-sm font-semibold text-foreground">{text.title}</h2>
          <span className="text-xs text-secondary">
            {fill(text.count, { count: snapshot === null ? '--' : rows.length })}
          </span>
        </div>
        <div className="flex flex-wrap gap-2">
          {toolbarExtra}
          {jumpButtons}
          <button
            type="button"
            className="btn-secondary inline-flex items-center gap-1.5 text-xs px-3 py-1.5"
            onClick={handleExport}
            disabled={visibleRows.length === 0}
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            {text.exportCsv}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
        <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2">
          <p className="text-xs text-secondary">{text.unrealizedPnl}</p>
          <p className={`mt-1 text-lg font-semibold ${pnlTone(summary.unrealizedPnl)}`}>
            {formatMoney(summary.unrealizedPnl, summary.currency)}
          </p>
          <p className={`text-xs ${pnlTone(summary.unrealizedPnlPct)}`}>{formatSignedPct(summary.unrealizedPnlPct)}</p>
        </div>
        <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2">
          <p className="text-xs text-secondary">{realizedLabel ?? text.realizedPnl}</p>
          <p className={`mt-1 text-lg font-semibold ${pnlTone(summary.realizedPnl)}`}>
            {formatMoney(summary.realizedPnl, summary.currency)}
          </p>
        </div>
        <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2">
          <p className="text-xs text-secondary">{text.holdings}</p>
          <p className="mt-1 text-lg font-semibold text-foreground">{snapshot === null ? '--' : summary.positionCount}</p>
          <p className="text-xs text-secondary">
            {fill(text.gainLoss, { gain: summary.gainCount, loss: summary.lossCount })}
            {summary.unpricedCount > 0 ? ` · ${fill(text.unpriced, { count: summary.unpricedCount })}` : ''}
          </p>
        </div>
      </div>

      {notice}

      {snapshot === null ? (
        <EmptyState
          title={isLoading ? text.loadingTitle : text.unavailableTitle}
          description={text.unavailableDescription}
          className="border-none bg-transparent px-4 py-8 shadow-none"
        />
      ) : rows.length === 0 ? (
        <EmptyState
          title={text.emptyTitle}
          description={emptyDescription ?? text.emptyDescription}
          className="border-none bg-transparent px-4 py-8 shadow-none"
          action={emptyAction ?? (onJump ? (
            <div className="flex flex-wrap justify-center gap-2">
              <button type="button" className="btn-primary text-sm" onClick={() => onJump('trade')}>
                {text.recordFirstTrade}
              </button>
              <button type="button" className="btn-secondary text-sm" onClick={() => onJump('csv')}>
                {text.importCsv}
              </button>
            </div>
          ) : undefined)}
        />
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <label className="relative flex-1 min-w-[180px]">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-secondary" aria-hidden="true" />
              <input
                type="search"
                className={`${CONTROL_CLASS} w-full pl-8`}
                placeholder={text.searchPlaceholder}
                aria-label={text.searchPlaceholder}
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
            </label>
            <div className="flex rounded-lg border border-white/10 p-0.5" role="group" aria-label={text.filterAll}>
              {(['all', 'gain', 'loss'] as const).map((value) => (
                <button
                  key={value}
                  type="button"
                  aria-pressed={pnlFilter === value}
                  onClick={() => setPnlFilter(value)}
                  className={`rounded-md px-3 py-1 text-xs ${pnlFilter === value ? 'bg-cyan/15 text-foreground' : 'text-secondary hover:text-foreground'}`}
                >
                  {value === 'all' ? text.filterAll : value === 'gain' ? text.filterGain : text.filterLoss}
                </button>
              ))}
            </div>
            <select
              className={CONTROL_CLASS}
              aria-label={text.sortBy}
              value={sortKey}
              onChange={(event) => setSortKey(event.target.value as HoldingSortKey)}
            >
              <option value="marketValue">{text.sortMarketValue}</option>
              <option value="pnl">{text.sortPnl}</option>
              <option value="returnPct">{text.sortReturn}</option>
              <option value="weight">{text.sortWeight}</option>
              <option value="symbol">{text.sortSymbol}</option>
            </select>
            <button type="button" className="btn-secondary text-xs px-3 py-1.5" onClick={() => setSortDesc((prev) => !prev)}>
              {sortDesc ? text.desc : text.asc}
            </button>
          </div>

          {visibleRows.length === 0 ? (
            <EmptyState
              title={text.noMatchTitle}
              description={text.noMatchDescription}
              className="border-none bg-transparent px-4 py-6 shadow-none"
              action={hasFilters ? (
                <button
                  type="button"
                  className="btn-secondary text-sm"
                  onClick={() => {
                    setQuery('');
                    setPnlFilter('all');
                  }}
                >
                  {text.clearFilters}
                </button>
              ) : undefined}
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="min-w-[1040px] w-full text-sm">
                <thead className="text-xs text-secondary border-b border-white/10">
                  <tr>
                    <th className="text-left py-2 pr-2">{text.account}</th>
                    <th className="text-left py-2 pr-2">{text.code}</th>
                    <th className="text-right py-2 pr-2">{text.quantity}</th>
                    <th className="text-right py-2 pr-2">{text.avgCost}</th>
                    <th className="text-right py-2 pr-2">{text.lastPrice}</th>
                    <th className="text-right py-2 pr-2">{text.marketValue}</th>
                    <th className="text-right py-2 pr-2">{text.pnl}</th>
                    <th className="text-right py-2 pr-2">{text.returnPct}</th>
                    <th className="text-right py-2 pr-3" title={mixedCurrencies ? text.weightHint : undefined}>
                      {text.weight}{mixedCurrencies ? '*' : ''}
                    </th>
                    <th className="min-w-[9rem] text-right py-2 pr-3">{signalColumnTitle}</th>
                    <th className="text-right py-2">{text.action}</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleRows.map((row) => {
                    const priced = hasPositionPrice(row);
                    const analyzing = Boolean(analyzingKeys[row.rowKey]);
                    return (
                      <tr key={row.rowKey} className="border-b border-white/5">
                        <td className="py-2 pr-2 whitespace-nowrap text-secondary">{row.accountName}</td>
                        <td className="py-2 pr-2 font-mono text-foreground">{row.symbol}</td>
                        <td className="py-2 pr-2 text-right">{row.quantity.toFixed(2)}</td>
                        <td className="py-2 pr-2 text-right">{row.avgCost.toFixed(4)}</td>
                        <td className="py-2 pr-2 text-right">
                          <div>{formatPositionPrice(row)}</div>
                          <div className={`text-[11px] ${priced ? 'text-secondary' : 'text-warning'}`}>
                            {getPositionPriceLabel(row)}
                          </div>
                        </td>
                        <td className="py-2 pr-2 text-right">{formatPositionMoney(row.marketValueBase, row)}</td>
                        <td className={`py-2 pr-2 text-right ${priced ? pnlTone(row.unrealizedPnlBase) : 'text-secondary'}`}>
                          {formatPositionMoney(row.unrealizedPnlBase, row)}
                        </td>
                        <td className={`py-2 pr-2 text-right ${priced ? pnlTone(row.unrealizedPnlPct) : 'text-secondary'}`}>
                          {formatSignedPct(row.unrealizedPnlPct)}
                        </td>
                        <td className="py-2 pr-3 text-right">
                          {row.weightPct == null ? '--' : (
                            <div className="flex items-center justify-end gap-2">
                              <div className="h-1.5 w-12 overflow-hidden rounded-full bg-white/10">
                                <div className="h-full rounded-full bg-cyan/70" style={{ width: `${Math.min(100, row.weightPct)}%` }} />
                              </div>
                              <span>{row.weightPct.toFixed(1)}%</span>
                            </div>
                          )}
                        </td>
                        <td className="py-2 pr-3 text-right align-top">{renderSignal(row.rowKey)}</td>
                        <td className="py-2 text-right">
                          <div className="flex justify-end gap-1">
                            <button type="button" className="btn-secondary px-2 py-1 text-xs" onClick={() => onQuickTrade(row, 'add')}>
                              {text.add}
                            </button>
                            <button type="button" className="btn-secondary px-2 py-1 text-xs" onClick={() => onQuickTrade(row, 'reduce')}>
                              {text.reduce}
                            </button>
                            <button
                              type="button"
                              className="btn-secondary px-2 py-1 text-xs border-red-400/40 text-red-100 hover:bg-red-500/15"
                              onClick={() => onQuickTrade(row, 'close')}
                            >
                              {text.close}
                            </button>
                            <button
                              type="button"
                              onClick={() => onAnalyze(row)}
                              disabled={analyzing}
                              className="btn-secondary px-2 py-1 text-xs disabled:cursor-wait disabled:opacity-60"
                            >
                              {analyzing ? text.submitting : text.analyze}
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </Card>
  );
};

const ONBOARDING_TEXT = {
  zh: {
    title: '三步建立你的持仓看板',
    steps: [
      { title: '新建账户', description: '在下方填写账户名称和市场，例如“华泰 A 股”。' },
      { title: '录入买入记录', description: '手工录入交易，或导入券商导出的 CSV 对账单。' },
      { title: '查看看板', description: '自动汇总市值、浮动盈亏、占比，并可一键加仓、减仓或分析。' },
    ],
  },
  en: {
    title: 'Set up your holdings board in three steps',
    steps: [
      { title: 'Create an account', description: 'Fill in an account name and market below.' },
      { title: 'Record your buys', description: 'Enter trades manually or import a broker CSV export.' },
      { title: 'Use the board', description: 'See market value, P/L and weights, then add, reduce or analyze in one click.' },
    ],
  },
} as const;

export const HoldingsOnboarding: React.FC<{ language: BoardLanguage }> = ({ language }) => {
  const text = ONBOARDING_TEXT[language];
  return (
    <Card padding="md">
      <h2 className="text-sm font-semibold text-foreground">{text.title}</h2>
      <ol className="mt-3 grid grid-cols-1 md:grid-cols-3 gap-2">
        {text.steps.map((step, index) => (
          <li key={step.title} className="rounded-xl border border-white/10 bg-white/[0.02] px-3 py-3">
            <div className="flex items-center gap-2">
              <span className="flex h-6 w-6 items-center justify-center rounded-full bg-cyan/15 text-xs font-semibold text-cyan">
                {index + 1}
              </span>
              <span className="text-sm font-medium text-foreground">{step.title}</span>
            </div>
            <p className="mt-2 text-xs text-secondary">{step.description}</p>
          </li>
        ))}
      </ol>
    </Card>
  );
};
