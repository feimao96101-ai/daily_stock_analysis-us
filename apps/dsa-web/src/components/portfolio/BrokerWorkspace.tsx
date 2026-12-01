import type React from 'react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ShoppingCart } from 'lucide-react';
import apiClient from '../../api';
import { analysisApi } from '../../api/analysis';
import { getParsedApiError } from '../../api/error';
import { Badge, Card, Drawer, InlineAlert } from '../common';
import type { PortfolioSnapshotResponse } from '../../types/portfolio';
import { brokerPositionsToRows } from '../../utils/holdingsBoard';
import type { BrokerPosition, HoldingRow } from '../../utils/holdingsBoard';
import { HoldingsBoard } from './HoldingsBoard';
import type { QuickTradeMode } from './HoldingsBoard';
import { TradingPanel } from './TradingPanel';

export type BrokerMode = 'paper' | 'live';
type Side = 'buy' | 'sell';
type OrderType = 'limit' | 'market';
type Language = 'zh' | 'en';

type BrokerAccount = {
  equity?: string | null;
  last_equity?: string | null;
  cash?: string | null;
  cash_balance?: string | null;
  long_market_value?: string | null;
  buying_power?: string | null;
};
type BrokerOrder = {
  id: string;
  symbol: string;
  side: Side;
  qty: string;
  status: string;
  type?: string | null;
  limit_price: string | null;
  filled_qty: string;
  filled_avg_price: string | null;
  submitted_at?: string | null;
};
type Intent = {
  id: string;
  symbol: string;
  side: Side;
  quantity: number;
  order_type?: OrderType;
  limit_price: string | null;
};
type Approval = { approval_token: string };

const PAPER_ACKNOWLEDGEMENT = 'I personally approve this order';
const LIVE_ACKNOWLEDGEMENT = 'I personally approve this live order and accept real-money risk';
/** Broker states after which an order will not fill any further. */
const FINAL_ORDER_STATUSES = new Set(['filled', 'canceled', 'cancelled', 'expired', 'rejected', 'done_for_day']);
const TICKER_PATTERN = /^[A-Z]{1,5}(?:[.-][A-Z])?$/;
const TRACK_INTERVAL_MS = 2000;
const TRACK_MAX_POLLS = 30;
/** Live refresh cadence while the page is visible. */
export const LIVE_REFRESH_INTERVAL_MS = 5000;
const LIVE_REFRESH_STORAGE_KEY = 'dsa.portfolio.liveRefresh';

function readLiveRefreshPreference(): boolean {
  try {
    return window.localStorage.getItem(LIVE_REFRESH_STORAGE_KEY) !== 'off';
  } catch {
    return true;
  }
}

const TEXT = {
  zh: {
    paper: 'Alpaca 模拟盘',
    live: 'Alpaca 实盘',
    notConnectedTitle: '{account}还没有连接',
    notConnectedBody: '在下面填写这个模式的 API Key 并连接，连接后持仓和订单会直接显示在这里。',
    loadFailed: '读取券商数据失败',
    equity: '总资产',
    todayChange: '今日 {value}',
    marketValue: '持仓市值',
    todayPnl: '今日盈亏',
    cash: '现金',
    buyingPower: '可用购买力 {value}',
    placeOrder: '下单',
    placeFirstOrder: '下单买入',
    emptyDescription: '这个账户还没有持仓。下单成交后，持仓会自动出现在这里。',
    recentOrders: '最近订单',
    noOrders: '暂无订单',
    filled: '已成交 {qty}',
    tracking: '正在跟踪订单 {symbol} 的成交状态…',
    trackDone: '订单 {symbol} 状态：{status}，持仓已刷新。',
    trackTimeout: '订单 {symbol} 还没有最终结果（{status}），可稍后在最近订单里查看。',
    analysisSubmitted: '已提交 {symbol} 分析任务',
    orderTitle: '下单 · {account}',
    symbol: '股票代码',
    side: '方向',
    buy: '买入',
    sell: '卖出',
    qty: '数量（整股）',
    holdingQty: '当前可卖 {qty} 股',
    priceType: '价格类型',
    market: '现价（市价单）',
    limit: '限价',
    limitPrice: '限价（USD）',
    lastPrice: '参考现价 USD {price}',
    marketRisk: '市价单按成交时的市场价成交，可能与看到的价格有偏差；非常规交易时段会排队到下一个开盘成交。',
    liveRisk: '实盘订单会动用真实资金。',
    next: '下一步：确认',
    invalid: '请填写有效的美股代码、整股数量；限价单还需填写价格。',
    confirmTitle: '请确认这笔订单',
    ack: '我本人确认以上参数，并批准这笔订单',
    liveAck: '实盘风险确认：输入 live',
    confirm: '确认下单',
    submitting: '正在提交…',
    back: '返回修改',
    cancel: '取消',
    submitted: '订单已提交到券商，正在跟踪成交。',
    atMarket: '市价',
    liveRefresh: '实时更新',
    liveRefreshHint: '每 5 秒自动刷新持仓、现价和盈亏（页面在后台时暂停）',
    lastUpdated: '最后更新 {time}',
    notUpdated: '尚未更新',
    refreshNow: '立即刷新',
    advanced: '高级：撤单、改价、按 AI 信号下单',
  },
  en: {
    paper: 'Alpaca paper',
    live: 'Alpaca live',
    notConnectedTitle: '{account} is not connected',
    notConnectedBody: 'Enter the API key for this mode below. Once connected, positions and orders show up here.',
    loadFailed: 'Could not load broker data',
    equity: 'Total assets',
    todayChange: 'Today {value}',
    marketValue: 'Position value',
    todayPnl: 'Today P/L',
    cash: 'Cash',
    buyingPower: 'Buying power {value}',
    placeOrder: 'Place order',
    placeFirstOrder: 'Place a buy order',
    emptyDescription: 'No positions yet. Filled orders show up here automatically.',
    recentOrders: 'Recent orders',
    noOrders: 'No orders',
    filled: 'Filled {qty}',
    tracking: 'Tracking order {symbol}…',
    trackDone: 'Order {symbol}: {status}. Positions refreshed.',
    trackTimeout: 'Order {symbol} has no final result yet ({status}). Check recent orders later.',
    analysisSubmitted: 'Analysis submitted for {symbol}',
    orderTitle: 'Order · {account}',
    symbol: 'Symbol',
    side: 'Side',
    buy: 'Buy',
    sell: 'Sell',
    qty: 'Quantity (whole shares)',
    holdingQty: '{qty} shares available to sell',
    priceType: 'Price type',
    market: 'Market (current price)',
    limit: 'Limit',
    limitPrice: 'Limit price (USD)',
    lastPrice: 'Reference price USD {price}',
    marketRisk: 'Market orders fill at the broker’s price, which can differ from what you saw; outside regular hours they fill at the next open.',
    liveRisk: 'Live orders use real money.',
    next: 'Next: confirm',
    invalid: 'Enter a valid US ticker and whole-share quantity, plus a price for limit orders.',
    confirmTitle: 'Confirm this order',
    ack: 'I personally confirm these parameters and approve this order',
    liveAck: 'Live risk confirmation: type live',
    confirm: 'Place order',
    submitting: 'Submitting…',
    back: 'Edit',
    cancel: 'Cancel',
    submitted: 'Order sent to the broker; tracking the fill.',
    atMarket: 'market',
    liveRefresh: 'Live updates',
    liveRefreshHint: 'Refresh positions, prices and P/L every 5 seconds (paused while the page is hidden)',
    lastUpdated: 'Updated {time}',
    notUpdated: 'Not updated yet',
    refreshNow: 'Refresh now',
    advanced: 'Advanced: cancel, reprice, order from AI signals',
  },
} as const;

function fill(template: string, values: Record<string, string | number>): string {
  return template.replace(/\{(\w+)\}/g, (_, key: string) => String(values[key] ?? ''));
}

function num(value: string | null | undefined): number | null {
  if (value == null || value === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function usd(value: number | null): string {
  if (value == null) return '--';
  return `USD ${value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function signedUsd(value: number | null): string {
  if (value == null) return '--';
  return `${value > 0 ? '+' : ''}${usd(value)}`;
}

function toneClass(value: number | null): string {
  if (value == null || value === 0) return 'text-secondary';
  return value > 0 ? 'text-price-up' : 'text-price-down';
}

const api = (mode: BrokerMode, endpoint: string) => `/api/v1/manual-trading/${mode}/${endpoint}`;
const inputClass = 'input-surface input-focus-glow mt-1 w-full rounded-xl border px-3 py-2';

type OrderDraft = { symbol: string; side: Side; quantity: string };

export const BrokerWorkspace: React.FC<{ mode: BrokerMode; language: Language }> = ({ mode, language }) => {
  const text = TEXT[language];
  const accountName = text[mode];
  const [configured, setConfigured] = useState<boolean | null>(null);
  const [account, setAccount] = useState<BrokerAccount | null>(null);
  const [positions, setPositions] = useState<BrokerPosition[]>([]);
  const [orders, setOrders] = useState<BrokerOrder[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [draft, setDraft] = useState<OrderDraft | null>(null);
  const [tracking, setTracking] = useState<{ id: string; symbol: string } | null>(null);
  const [analyzing, setAnalyzing] = useState<Record<string, boolean>>({});
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [liveRefresh, setLiveRefresh] = useState(readLiveRefreshPreference);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const requestSeqRef = useRef(0);

  const load = useCallback(async (options: { quiet?: boolean } = {}) => {
    const seq = ++requestSeqRef.current;
    if (!options.quiet) setLoading(true);
    try {
      const { data } = await apiClient.get<{ configured: boolean }>(api(mode, 'status'));
      if (seq !== requestSeqRef.current) return null;
      setConfigured(Boolean(data.configured));
      if (!data.configured) {
        setAccount(null);
        setPositions([]);
        setOrders([]);
        return null;
      }
      const [accountData, positionsData, ordersData] = await Promise.all([
        apiClient.get<{ account: BrokerAccount }>(api(mode, 'account')).then((r) => r.data.account).catch(() => null),
        apiClient.get<{ positions: BrokerPosition[] }>(api(mode, 'positions')).then((r) => r.data.positions ?? []),
        apiClient.get<{ orders: BrokerOrder[] }>(api(mode, 'orders')).then((r) => r.data.orders ?? []),
      ]);
      if (seq !== requestSeqRef.current) return null;
      setAccount(accountData);
      setPositions(positionsData);
      setOrders(ordersData);
      setError('');
      setLastUpdated(new Date());
      return ordersData;
    } catch (err) {
      if (seq === requestSeqRef.current) setError(getParsedApiError(err).message);
      return null;
    } finally {
      if (seq === requestSeqRef.current) setLoading(false);
    }
  }, [mode]);

  useEffect(() => {
    setTracking(null);
    setNotice('');
    void load();
  }, [load]);

  // Live updates: quiet refresh on a fixed cadence while the page is visible.
  // Fill tracking already polls faster, so live refresh pauses while it runs.
  useEffect(() => {
    if (!liveRefresh || !configured || tracking) return undefined;
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') void load({ quiet: true });
    }, LIVE_REFRESH_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [liveRefresh, configured, tracking, load]);

  const toggleLiveRefresh = (enabled: boolean) => {
    setLiveRefresh(enabled);
    try {
      window.localStorage.setItem(LIVE_REFRESH_STORAGE_KEY, enabled ? 'on' : 'off');
    } catch {
      // Preference simply resets on the next visit when storage is unavailable.
    }
  };

  // After a submission, poll the broker until the order reaches a final state.
  useEffect(() => {
    if (!tracking) return undefined;
    let polls = 0;
    let lastStatus = 'new';
    const timer = window.setInterval(() => {
      polls += 1;
      void load({ quiet: true }).then((latest) => {
        const order = latest?.find((item) => item.id === tracking.id);
        if (order) lastStatus = order.status;
        if (order && FINAL_ORDER_STATUSES.has(order.status)) {
          setNotice(fill(text.trackDone, { symbol: tracking.symbol, status: order.status }));
          setTracking(null);
        } else if (polls >= TRACK_MAX_POLLS) {
          setNotice(fill(text.trackTimeout, { symbol: tracking.symbol, status: lastStatus }));
          setTracking(null);
        }
      });
    }, TRACK_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [tracking, load, text.trackDone, text.trackTimeout]);

  const rows = useMemo(() => brokerPositionsToRows(positions, accountName), [positions, accountName]);
  const equity = num(account?.equity);
  const lastEquity = num(account?.last_equity);
  const todayChange = equity != null && lastEquity != null ? equity - lastEquity : null;
  const marketValue = num(account?.long_market_value) ?? rows.reduce((sum, row) => sum + row.marketValueBase, 0);
  const cash = num(account?.cash) ?? num(account?.cash_balance);
  const unrealized = rows.reduce((sum, row) => sum + row.unrealizedPnlBase, 0);

  const snapshot: PortfolioSnapshotResponse | null = configured ? {
    asOf: new Date().toISOString(),
    costMethod: 'avg',
    currency: 'USD',
    accountCount: 1,
    totalCash: cash ?? 0,
    totalMarketValue: marketValue,
    totalEquity: equity ?? 0,
    realizedPnl: todayChange ?? Number.NaN,
    unrealizedPnl: unrealized,
    feeTotal: 0,
    taxTotal: 0,
    fxStale: false,
    accounts: [],
  } : null;

  const handleQuickTrade = (row: HoldingRow, quickMode: QuickTradeMode) => {
    setDraft({
      symbol: row.symbol,
      side: quickMode === 'add' ? 'buy' : 'sell',
      quantity: quickMode === 'close' ? String(row.quantity) : '',
    });
  };

  const handleAnalyze = async (row: HoldingRow) => {
    const key = `${row.accountId}-${row.symbol}-${row.market}`;
    setAnalyzing((prev) => ({ ...prev, [key]: true }));
    try {
      await analysisApi.analyzeAsync({ stockCode: row.symbol, analysisPhase: 'auto', selectionSource: 'manual' });
      setNotice(fill(text.analysisSubmitted, { symbol: row.symbol }));
    } catch (err) {
      setError(getParsedApiError(err).message);
    } finally {
      setAnalyzing((prev) => {
        const next = { ...prev };
        delete next[key];
        return next;
      });
    }
  };

  if (configured === false) {
    return (
      <div className="space-y-3">
        <InlineAlert
          variant="info"
          title={fill(text.notConnectedTitle, { account: accountName })}
          message={text.notConnectedBody}
        />
        <TradingPanel key={mode} defaultMode={mode} onBrokerChange={() => void load()} />
      </div>
    );
  }

  const orderButton = (
    <button
      type="button"
      className="btn-primary inline-flex items-center gap-1.5 text-xs px-3 py-1.5"
      onClick={() => setDraft({ symbol: '', side: 'buy', quantity: '' })}
    >
      <ShoppingCart className="h-3.5 w-3.5" aria-hidden="true" />
      {text.placeOrder}
    </button>
  );

  return (
    <div className="space-y-3">
      {error ? <InlineAlert variant="danger" title={text.loadFailed} message={error} /> : null}
      {tracking ? (
        <InlineAlert variant="info" message={fill(text.tracking, { symbol: tracking.symbol })} />
      ) : notice ? (
        <InlineAlert variant="success" message={notice} />
      ) : null}

      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2 text-xs">
        <label className="flex items-center gap-2 text-foreground" title={text.liveRefreshHint}>
          <input
            type="checkbox"
            role="switch"
            checked={liveRefresh}
            onChange={(event) => toggleLiveRefresh(event.target.checked)}
          />
          <span className={`inline-block h-2 w-2 rounded-full ${liveRefresh ? 'animate-pulse bg-emerald-400' : 'bg-white/30'}`} aria-hidden="true" />
          {text.liveRefresh}
        </label>
        <span className="flex items-center gap-2 text-secondary">
          <span aria-live="polite">
            {lastUpdated
              ? fill(text.lastUpdated, { time: lastUpdated.toLocaleTimeString(language === 'zh' ? 'zh-CN' : 'en-US', { hour12: false }) })
              : text.notUpdated}
          </span>
          <button type="button" className="btn-secondary !px-2 !py-1 !text-xs" disabled={loading} onClick={() => void load({ quiet: true })}>
            {text.refreshNow}
          </button>
        </span>
      </div>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-3">
        <Card variant="gradient" padding="md">
          <p className="text-xs text-secondary">{text.equity}</p>
          <p className="mt-1 text-xl font-semibold text-foreground">{usd(equity)}</p>
          <p className={`text-xs ${toneClass(todayChange)}`}>{fill(text.todayChange, { value: signedUsd(todayChange) })}</p>
        </Card>
        <Card variant="gradient" padding="md">
          <p className="text-xs text-secondary">{text.marketValue}</p>
          <p className="mt-1 text-xl font-semibold text-foreground">{usd(configured ? marketValue : null)}</p>
        </Card>
        <Card variant="gradient" padding="md">
          <p className="text-xs text-secondary">{text.cash}</p>
          <p className="mt-1 text-xl font-semibold text-foreground">{usd(cash)}</p>
          <p className="text-xs text-secondary">{fill(text.buyingPower, { value: usd(num(account?.buying_power)) })}</p>
        </Card>
      </section>

      <HoldingsBoard
        language={language}
        rows={rows}
        snapshot={snapshot}
        isLoading={loading}
        signalColumnTitle={language === 'zh' ? 'AI 建议' : 'AI signal'}
        renderSignal={() => <span className="text-secondary">--</span>}
        analyzingKeys={analyzing}
        onAnalyze={(row) => void handleAnalyze(row)}
        onQuickTrade={handleQuickTrade}
        toolbarExtra={orderButton}
        emptyDescription={text.emptyDescription}
        realizedLabel={text.todayPnl}
        emptyAction={(
          <button type="button" className="btn-primary text-sm" onClick={() => setDraft({ symbol: '', side: 'buy', quantity: '' })}>
            {text.placeFirstOrder}
          </button>
        )}
      />

      <Card padding="md">
        <h2 className="text-sm font-semibold text-foreground mb-2">{text.recentOrders}</h2>
        {orders.length === 0 ? (
          <p className="text-sm text-secondary">{text.noOrders}</p>
        ) : (
          <ul className="divide-y divide-white/5 text-sm">
            {orders.slice(0, 8).map((order) => (
              <li key={order.id} className="flex flex-wrap items-center justify-between gap-2 py-2">
                <span className="font-medium">
                  {order.symbol} · {order.side === 'buy' ? text.buy : text.sell} · {order.qty}
                  {order.limit_price ? ` · USD ${order.limit_price}` : ` · ${text.atMarket}`}
                </span>
                <span className="flex items-center gap-2 text-secondary">
                  {fill(text.filled, { qty: order.filled_qty })}
                  {order.filled_avg_price ? ` @ USD ${order.filled_avg_price}` : ''}
                  <Badge variant={order.status === 'filled' ? 'success' : FINAL_ORDER_STATUSES.has(order.status) ? 'default' : 'warning'}>
                    {order.status}
                  </Badge>
                </span>
              </li>
            ))}
          </ul>
        )}
      </Card>

      <details
        className="rounded-xl border border-white/10 bg-white/[0.02] p-3"
        open={advancedOpen}
        onToggle={(event) => setAdvancedOpen(event.currentTarget.open)}
      >
        <summary className="cursor-pointer select-none text-sm font-semibold text-foreground">{text.advanced}</summary>
        {/* Mounted only when opened so it does not duplicate the broker requests above. */}
        {advancedOpen ? (
          <div className="mt-3">
            <TradingPanel key={mode} defaultMode={mode} onBrokerChange={() => void load({ quiet: true })} />
          </div>
        ) : null}
      </details>

      {draft ? (
        <OrderDrawer
          key={`${draft.symbol}-${draft.side}-${draft.quantity}`}
          mode={mode}
          language={language}
          accountName={accountName}
          initial={draft}
          positions={positions}
          onClose={() => setDraft(null)}
          onSubmitted={(order) => {
            setDraft(null);
            setNotice(text.submitted);
            setTracking({ id: order.id, symbol: order.symbol });
            void load({ quiet: true });
          }}
        />
      ) : null}
    </div>
  );
};

const OrderDrawer: React.FC<{
  mode: BrokerMode;
  language: Language;
  accountName: string;
  initial: OrderDraft;
  positions: BrokerPosition[];
  onClose: () => void;
  onSubmitted: (order: BrokerOrder) => void;
}> = ({ mode, language, accountName, initial, positions, onClose, onSubmitted }) => {
  const text = TEXT[language];
  const [symbol, setSymbol] = useState(initial.symbol);
  const [side, setSide] = useState<Side>(initial.side);
  const [quantity, setQuantity] = useState(initial.quantity);
  const [orderType, setOrderType] = useState<OrderType>('market');
  const [price, setPrice] = useState('');
  const [intent, setIntent] = useState<Intent | null>(null);
  const [acknowledged, setAcknowledged] = useState(false);
  const [liveAck, setLiveAck] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const code = symbol.trim().toUpperCase();
  const position = positions.find((item) => item.symbol === code);
  const referencePrice = num(position?.current_price);

  const cancelDraftIntent = async () => {
    if (!intent) return;
    try {
      await apiClient.post(api(mode, `intents/${intent.id}/cancel`));
    } catch {
      // A leftover draft cannot reach the broker without a new approval.
    }
  };

  const close = () => {
    void cancelDraftIntent();
    onClose();
  };

  const createIntent = async (event: React.FormEvent) => {
    event.preventDefault();
    const shares = Number(quantity);
    const isMarket = orderType === 'market';
    if (!TICKER_PATTERN.test(code) || !Number.isSafeInteger(shares) || shares <= 0
      || (!isMarket && (!/^\d{1,10}(?:\.\d{1,2})?$/.test(price) || Number(price) <= 0))) {
      setError(text.invalid);
      return;
    }
    setBusy(true);
    setError('');
    try {
      const { data } = await apiClient.post<{ intent: Intent }>(api(mode, 'intents'), {
        symbol: code, side, quantity: shares, order_type: orderType, limit_price: isMarket ? null : price, source: 'manual',
      }, { timeout: 20000 });
      setIntent(data.intent);
    } catch (err) {
      setError(getParsedApiError(err).message);
    } finally {
      setBusy(false);
    }
  };

  const confirm = async () => {
    if (!intent || busy) return;
    setBusy(true);
    setError('');
    try {
      // Approval and submission stay two server steps; the human's tick and click authorise both.
      const { data: approval } = await apiClient.post<Approval>(api(mode, `intents/${intent.id}/approve`), {
        symbol: intent.symbol, side: intent.side, quantity: intent.quantity,
        order_type: intent.order_type ?? 'limit', limit_price: intent.limit_price,
        acknowledgement: mode === 'live' ? LIVE_ACKNOWLEDGEMENT : PAPER_ACKNOWLEDGEMENT,
        live_ack: mode === 'live' ? 'live' : null,
      }, { timeout: 20000 });
      const { data } = await apiClient.post<{ order: BrokerOrder }>(api(mode, 'orders'), {
        intent_id: intent.id, approval_token: approval.approval_token,
      }, { timeout: 70000 });
      onSubmitted(data.order);
    } catch (err) {
      setError(getParsedApiError(err).message);
      setBusy(false);
    }
  };

  const canConfirm = acknowledged && (mode !== 'live' || liveAck.trim().toLowerCase() === 'live');

  return (
    <Drawer isOpen onClose={close} title={fill(text.orderTitle, { account: accountName })} width="max-w-md">
      <div className="space-y-4 text-sm">
        {error ? <InlineAlert variant="danger" message={error} /> : null}
        {!intent ? (
          <form className="space-y-3" onSubmit={(event) => void createIntent(event)}>
            <label className="block">{text.symbol}
              <input required value={symbol} placeholder="AAPL" className={inputClass} autoFocus={!initial.symbol}
                onChange={(event) => setSymbol(event.target.value.toUpperCase())} />
            </label>
            <div className="flex gap-2" role="radiogroup" aria-label={text.side}>
              {(['buy', 'sell'] as const).map((value) => (
                <button key={value} type="button" role="radio" aria-checked={side === value}
                  className={`flex-1 ${side === value ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setSide(value)}>
                  {value === 'buy' ? text.buy : text.sell}
                </button>
              ))}
            </div>
            <label className="block">{text.qty}
              <input required type="number" min="1" step="1" value={quantity} className={inputClass}
                autoFocus={Boolean(initial.symbol)} onChange={(event) => setQuantity(event.target.value)} />
            </label>
            {side === 'sell' && position ? (
              <p className="-mt-2 text-xs text-secondary">
                {fill(text.holdingQty, { qty: position.qty_available ?? position.qty })}
              </p>
            ) : null}
            <div className="flex gap-2" role="radiogroup" aria-label={text.priceType}>
              {(['market', 'limit'] as const).map((value) => (
                <button key={value} type="button" role="radio" aria-checked={orderType === value}
                  className={`flex-1 ${orderType === value ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setOrderType(value)}>
                  {value === 'market' ? text.market : text.limit}
                </button>
              ))}
            </div>
            {orderType === 'limit' ? (
              <label className="block">{text.limitPrice}
                <input required type="number" min="0.01" step="0.01" value={price} className={inputClass}
                  onChange={(event) => setPrice(event.target.value)} />
              </label>
            ) : (
              <p className="rounded-xl border border-amber-400/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-100">
                {text.marketRisk}{mode === 'live' ? ` ${text.liveRisk}` : ''}
              </p>
            )}
            {referencePrice != null ? (
              <p className="text-xs text-secondary">{fill(text.lastPrice, { price: referencePrice.toFixed(2) })}</p>
            ) : null}
            <div className="flex gap-2">
              <button type="submit" className="btn-primary flex-1" disabled={busy}>{text.next}</button>
              <button type="button" className="btn-secondary" onClick={close}>{text.cancel}</button>
            </div>
          </form>
        ) : (
          <div className="space-y-3">
            <p className="text-xs text-secondary">{text.confirmTitle}</p>
            <p className="text-base font-semibold">
              {intent.symbol} · {intent.side === 'buy' ? text.buy : text.sell} · {intent.quantity} ·{' '}
              {intent.order_type === 'market' ? text.market : `${text.limit} USD ${intent.limit_price}`}
            </p>
            {mode === 'live' ? <InlineAlert variant="warning" message={text.liveRisk} /> : null}
            <label className="flex items-start gap-2">
              <input type="checkbox" checked={acknowledged} onChange={(event) => setAcknowledged(event.target.checked)} />
              {text.ack}
            </label>
            {mode === 'live' ? (
              <label className="block">{text.liveAck}
                <input value={liveAck} className={inputClass} placeholder="live" autoComplete="off"
                  onChange={(event) => setLiveAck(event.target.value)} />
              </label>
            ) : null}
            <div className="flex gap-2">
              <button type="button" className="btn-primary flex-1" disabled={!canConfirm || busy} onClick={() => void confirm()}>
                {busy ? text.submitting : text.confirm}
              </button>
              <button type="button" className="btn-secondary" disabled={busy}
                onClick={() => { void cancelDraftIntent(); setIntent(null); setAcknowledged(false); setLiveAck(''); }}>
                {text.back}
              </button>
            </div>
          </div>
        )}
      </div>
    </Drawer>
  );
};
