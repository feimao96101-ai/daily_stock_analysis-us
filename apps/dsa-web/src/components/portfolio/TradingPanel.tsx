import { useEffect, useRef, useState, type FormEvent } from 'react';
import apiClient from '../../api';
import { getParsedApiError } from '../../api/error';
import { Card, InlineAlert } from '../common';
import { useUiLanguage } from '../../contexts/UiLanguageContext';

type Mode = 'paper' | 'live';
type Side = 'buy' | 'sell';
type Order = {
  id: string;
  symbol: string;
  side: Side;
  qty: string;
  status: string;
  limit_price: string | null;
  type?: string | null;
  filled_qty: string;
  filled_avg_price: string | null;
};
type Account = {
  currency: string | null;
  equity: string | null;
  buying_power: string | null;
  cash_balance: string | null;
  long_market_value: string | null;
  unrealized_pl: string | null;
};
type Position = {
  symbol: string;
  qty: string;
  qty_available: string;
  avg_entry_price: string | null;
  current_price: string | null;
  unrealized_pl: string | null;
  unrealized_plpc: string | null;
};
type OrderType = 'limit' | 'market';
/** A proposal stored on the server. It is not an order until a human approves it. */
type Intent = {
  id: string;
  mode: Mode;
  symbol: string;
  side: Side;
  quantity: number;
  /** Missing on intents stored before market orders existed; treat as limit. */
  order_type?: OrderType;
  limit_price: string | null;
  client_order_id: string;
  source: string;
  signal_ref: string | null;
  note: string | null;
  status: string;
  created_at: string;
};
/** Single-use, expiring proof that a human approved the intent. */
type Approval = {
  approval_token: string;
  issued_at: string;
  expires_at: string;
  ttl_seconds: number;
};
type Signal = {
  id: number | null;
  action: string | null;
  actionLabel: string | null;
  score: number | null;
  entryLow: number | null;
  entryHigh: number | null;
  stopLoss: number | null;
  targetPrice: number | null;
};

const PAPER_ACKNOWLEDGEMENT = 'I personally approve this order';
const LIVE_ACKNOWLEDGEMENT = 'I personally approve this live order and accept real-money risk';

const labels = {
  zh: {
    title: 'Alpaca 股票交易', paper: '模拟盘', live: '实盘', toggle: '切换到实盘',
    hint: 'DSA 只生成待批准订单。创建 → 批准 → 提交，每一步都需要人工确认，系统不会自动下单。',
    connect: '验证并连接', key: 'API Key ID', secret: 'Secret Key',
    restartRequired: '当前后端尚未加载密钥连接接口。请重启 DSA 后端，再重新打开此页。',
    temporary: '密钥仅在当前服务进程中保留。服务重启后需重新连接。',
    missing: '当前模式的 Alpaca 凭据尚未配置。', checking: '检查连接配置…',
    keyMismatch: '模式与 Key 不匹配：模拟盘 Key 以 PK 开头，实盘 Key 以 AK 开头。',
    rejected: '凭据被 Alpaca 拒绝。请检查 Key 与 Secret 是否成对，模拟盘 Key 是否以 PK 开头。',
    unreachable: '连不上 Alpaca，请检查网络后重试。',
    connected: '该模式已连接，无需重新连接。',
    envSource: '已通过 .env 配置，重启后仍有效。',
    sessionSource: '本次会话有效，重启后需重新连接。',
    disconnect: '断开连接', replace: '更换凭据',
    cleared: '会话凭据已清除。若该模式仍显示已连接，说明凭据来自 .env。',
    account: '账户概览', equity: '权益', buyingPower: '可用购买力', cash: '现金',
    marketValue: '持仓市值', unrealized: '未实现盈亏',
    positions: '券商持仓', emptyPositions: '暂无持仓', shares: '股数', entry: '成本', current: '现价',
    symbol: '股票代码', side: '方向', buy: '买入', sell: '卖出', qty: '整股数量',
    price: '限价（USD）', create: '创建待批准订单',
    orderType: '价格类型', limitOrder: '限价', marketOrder: '现价（市价单）', marketPrice: '按成交时市价',
    marketRisk: '市价单不设价格上限，按券商撮合时的市场价成交，可能和你看到的价格有偏差（滑点），流动性差或开盘、消息时段偏差更大。非常规交易时段提交时会排队到下一个开盘按开盘价成交。',
    marketLiveRisk: '实盘市价单会立即动用真实资金，且成交价无法预先锁定。',
    draftTitle: '待批准订单', approving: '正在批准…',
    liveWarning: '实盘模式：提交后的订单会动用真实资金。',
    approve: '批准并生成一次性令牌',
    ack: '我本人确认以上参数，并批准这笔订单',
    liveAck: '实盘风险确认：输入 live',
    liveAckHint: '实盘下单会动用真实资金，必须额外输入 live。',
    submit: '提交到券商', submitting: '正在提交…',
    tokenTitle: '已批准 · 令牌剩余',
    tokenExpired: '批准令牌已过期，必须重新批准。',
    tokenNote: '令牌一次性使用；过期或已使用后无法重放。',
    signalTitle: 'DSA 信号', signalNone: '该代码暂无 active 信号，可手动填写参数。',
    useSignal: '按信号填入', entryRange: '入场区间', stop: '止损', target: '目标', score: '评分',
    cancel: '取消该待批准订单', recent: '最近订单', refresh: '刷新订单', empty: '暂无订单',
    status: '订单状态', filled: '已成交', waiting: '正在处理…',
    invalid: '请填写有效代码、整股数量；限价单还需填写限价。',
    submitted: '订单已提交', brokerStatus: '券商状态',
    uncertain: '提交未能确认。如需重试，必须重新批准。',
    accountScope: '券商订单和本地持仓账本分别显示。', expiry: '当日有效 · 常规交易时段',
    approvalExpiredError: '批准已过期，请重新批准。',
    noApprovalError: '没有有效的人工批准，订单不会提交。',
    cancelOrder: '撤单', confirmCancel: '确认撤单', keepOrder: '不撤了',
    cancelAsk: '确认撤销这笔订单？未成交部分将不再成交。',
    cancelled: '撤单请求已发送', modify: '改价', newPrice: '新限价（USD）',
    modifyAck: '我本人确认把这笔订单改为新限价', confirmModify: '确认改价', closeModify: '收起',
    modified: '改价已提交', samePrice: '新限价与当前限价相同。',
    invalidPrice: '请填写有效的新限价（最多两位小数）。',
  },
  en: {
    title: 'Alpaca stock orders', paper: 'Paper', live: 'Live', toggle: 'Switch to live',
    hint: 'DSA only creates pending intents. Create → approve → submit: every step needs a human click. Nothing trades automatically.',
    connect: 'Verify and connect', key: 'API Key ID', secret: 'Secret Key',
    restartRequired: 'This server has not loaded the connection endpoint. Restart the DSA backend and reopen this page.',
    temporary: 'Credentials stay in the running server process. Reconnect after a restart.',
    missing: 'Alpaca credentials for this mode are not configured.', checking: 'Checking configuration…',
    keyMismatch: 'Mode and key do not match: paper keys start with PK, live keys start with AK.',
    rejected: 'Alpaca rejected the credentials. Check that the key and secret are a pair, and that a paper key starts with PK.',
    unreachable: 'Could not reach Alpaca. Check the network and retry.',
    connected: 'This trading mode is already connected.',
    envSource: 'Configured from .env and still valid after a restart.',
    sessionSource: 'Valid for this server session; reconnect after a restart.',
    disconnect: 'Disconnect', replace: 'Replace credentials',
    cleared: 'Session credentials cleared. If the mode still shows connected, they come from .env.',
    account: 'Account overview', equity: 'Equity', buyingPower: 'Buying power', cash: 'Cash',
    marketValue: 'Position value', unrealized: 'Unrealized P/L',
    positions: 'Broker positions', emptyPositions: 'No positions', shares: 'shares', entry: 'Entry', current: 'Price',
    symbol: 'Symbol', side: 'Side', buy: 'Buy', sell: 'Sell', qty: 'Whole shares',
    price: 'Limit price (USD)', create: 'Create pending intent',
    orderType: 'Price type', limitOrder: 'Limit', marketOrder: 'Market (current price)', marketPrice: 'at market',
    marketRisk: 'Market orders have no price cap and fill at whatever price the broker gets, which can differ from the price you saw (slippage), more so for thin stocks, at the open or around news. Outside the regular session the order waits and fills at the next open.',
    marketLiveRisk: 'Live market orders use real money immediately and the fill price cannot be locked in advance.',
    draftTitle: 'Intent awaiting approval', approving: 'Approving…',
    liveWarning: 'Live mode: submitted orders use real money.',
    approve: 'Approve and issue a one-time token',
    ack: 'I personally confirm these parameters and approve this order',
    liveAck: 'Live risk confirmation: type live',
    liveAckHint: 'Live orders use real money and need this extra confirmation.',
    submit: 'Submit to broker', submitting: 'Submitting…',
    tokenTitle: 'Approved · token expires in',
    tokenExpired: 'The approval token expired. Approve again.',
    tokenNote: 'The token is single use; expired or used tokens cannot be replayed.',
    signalTitle: 'DSA signal', signalNone: 'No active signal for this symbol. Fill the parameters manually.',
    useSignal: 'Prefill from signal', entryRange: 'Entry range', stop: 'Stop', target: 'Target', score: 'Score',
    cancel: 'Cancel this intent', recent: 'Recent orders', refresh: 'Refresh orders', empty: 'No orders',
    status: 'Order status', filled: 'Filled', waiting: 'Working…',
    invalid: 'Enter a valid symbol and whole-share quantity, plus a limit price for limit orders.',
    submitted: 'Order submitted', brokerStatus: 'Broker status',
    uncertain: 'Submission was not confirmed. A retry needs a new approval.',
    accountScope: 'Broker orders are shown separately from the local portfolio ledger.', expiry: 'Day order · regular session',
    approvalExpiredError: 'The approval expired; approve again.',
    noApprovalError: 'Without a human approval the order is never submitted.',
    cancelOrder: 'Cancel order', confirmCancel: 'Confirm cancel', keepOrder: 'Keep order',
    cancelAsk: 'Cancel this order? Any unfilled part will no longer fill.',
    cancelled: 'Cancel request sent', modify: 'Change price', newPrice: 'New limit price (USD)',
    modifyAck: 'I personally confirm changing this order to the new limit price', confirmModify: 'Confirm new price',
    closeModify: 'Close', modified: 'Price change submitted', samePrice: 'The new limit price equals the current one.',
    invalidPrice: 'Enter a valid new limit price (up to 2 decimals).',
  },
} as const;

const path = (mode: Mode, endpoint: string) => `/api/v1/manual-trading/${mode}/${endpoint}`;
/** Broker order states that can still be cancelled or repriced. */
const OPEN_ORDER_STATUSES = new Set(['new', 'accepted', 'pending_new', 'partially_filled', 'accepted_for_bidding', 'held']);
type OrderAction = { id: string; kind: 'cancel' | 'modify' };
const intentKey = 'dsa.manualTrading.intent';
const tickerPattern = /^[A-Z]{1,5}(?:[.-][A-Z])?$/;
type CredentialSource = 'env' | 'session';
type StatusResponse = { configured: boolean; source: CredentialSource | null };

function readStoredIntent(): Intent | null {
  try {
    const value = JSON.parse(sessionStorage.getItem(intentKey) || 'null') as Intent | null;
    return value && (value.mode === 'paper' || value.mode === 'live') && typeof value.id === 'string'
      ? value : null;
  } catch {
    return null;
  }
}

function saveStoredIntent(intent: Intent | null): void {
  try {
    if (intent) sessionStorage.setItem(intentKey, JSON.stringify(intent));
    else sessionStorage.removeItem(intentKey);
  } catch {
    // Browser storage may be unavailable; the in-memory state still holds the intent.
  }
}

const inputClass = 'input-surface input-focus-glow mt-1 w-full rounded-xl border px-3 py-2';

const money = (value: string | null) => {
  const number = Number(value);
  return Number.isFinite(number) && value !== null && value !== ''
    ? `USD ${number.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    : '—';
};

const price = (value: number | null) => (
  Number.isFinite(Number(value)) ? `USD ${Number(value).toFixed(2)}` : '—'
);

const secondsLeft = (approval: Approval, now: number) => {
  const expires = Date.parse(approval.expires_at);
  return Number.isFinite(expires) ? Math.max(0, Math.floor((expires - now) / 1000)) : 0;
};

type TradingPanelProps = {
  /** Mode to open with when no stored intent decides it. */
  defaultMode?: Mode;
  /** Called after anything that changes broker state (connect, submit, cancel, reprice). */
  onBrokerChange?: () => void;
};

export function TradingPanel({ defaultMode = 'paper', onBrokerChange }: TradingPanelProps = {}) {
  const { language } = useUiLanguage();
  const t = labels[language];
  const [restoredIntent] = useState(readStoredIntent);
  const [mode, setMode] = useState<Mode>(restoredIntent?.mode ?? defaultMode);
  const [configured, setConfigured] = useState<boolean | null>(null);
  const [symbol, setSymbol] = useState('');
  const [side, setSide] = useState<Side>('buy');
  const [quantity, setQuantity] = useState('');
  const [priceValue, setPriceValue] = useState('');
  const [orderType, setOrderType] = useState<OrderType>('limit');
  const [intent, setIntent] = useState<Intent | null>(restoredIntent);
  const [approval, setApproval] = useState<Approval | null>(null);
  const [signal, setSignal] = useState<Signal | null>(null);
  const [acknowledged, setAcknowledged] = useState(false);
  const [liveAck, setLiveAck] = useState('');
  const [now, setNow] = useState(() => Date.now());
  const [orders, setOrders] = useState<Order[]>([]);
  const [account, setAccount] = useState<Account | null>(null);
  const [positions, setPositions] = useState<Position[]>([]);
  const [loading, setLoading] = useState(false);
  const [approving, setApproving] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [connecting, setConnecting] = useState(false);
  const [source, setSource] = useState<CredentialSource | null>(null);
  const [notice, setNotice] = useState('');
  const [showCredentials, setShowCredentials] = useState(false);
  const [reload, setReload] = useState(0);
  const [orderAction, setOrderAction] = useState<OrderAction | null>(null);
  const [newPrice, setNewPrice] = useState('');
  const [modifyAck, setModifyAck] = useState(false);
  const [modifyLiveAck, setModifyLiveAck] = useState('');
  const [orderBusy, setOrderBusy] = useState(false);
  const [orderNotice, setOrderNotice] = useState('');
  const [orderError, setOrderError] = useState('');

  const onBrokerChangeRef = useRef(onBrokerChange);
  useEffect(() => {
    onBrokerChangeRef.current = onBrokerChange;
  }, [onBrokerChange]);
  const isFirstLoadRef = useRef(true);

  useEffect(() => {
    // Every reload after the first follows a broker-changing action.
    if (isFirstLoadRef.current) isFirstLoadRef.current = false;
    else onBrokerChangeRef.current?.();
  }, [reload]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    void (async () => {
      try {
        const { data } = await apiClient.get<StatusResponse>(path(mode, 'status'), { signal: controller.signal });
        if (controller.signal.aborted) return;
        setConfigured(data.configured);
        setSource(data.source);
        if (data.configured) {
          const [ordersResponse, accountResponse, positionsResponse] = await Promise.all([
            apiClient.get<{ orders: Order[] }>(path(mode, 'orders'), { signal: controller.signal }),
            apiClient.get<{ account: Account }>(path(mode, 'account'), { signal: controller.signal })
              .then((response) => response.data.account).catch(() => null),
            apiClient.get<{ positions: Position[] }>(path(mode, 'positions'), { signal: controller.signal })
              .then((response) => response.data.positions).catch(() => []),
          ]);
          if (controller.signal.aborted) return;
          setOrders(ordersResponse.data.orders);
          setAccount(accountResponse);
          setPositions(positionsResponse);
        } else {
          setAccount(null);
          setPositions([]);
        }
      } catch (err) {
        if (!controller.signal.aborted) setError(getParsedApiError(err).message);
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    })();
    return () => controller.abort();
  }, [mode, reload]);

  useEffect(() => {
    if (!approval) return undefined;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [approval]);

  useEffect(() => {
    if (!tickerPattern.test(symbol)) {
      setSignal(null);
      return undefined;
    }
    const controller = new AbortController();
    void (async () => {
      try {
        const response = await apiClient.get<Record<string, unknown>>(
          `/api/v1/decision-signals/latest/${symbol}`,
          { params: { market: 'us', limit: 1 }, signal: controller.signal },
        );
        const items = Array.isArray(response.data?.items) ? response.data.items as Record<string, unknown>[] : [];
        const latest = items[0];
        if (!latest || controller.signal.aborted) {
          setSignal(null);
          return;
        }
        setSignal({
          id: typeof latest.id === 'number' ? latest.id : null,
          action: typeof latest.action === 'string' ? latest.action : null,
          actionLabel: typeof latest.action_label === 'string' ? latest.action_label : null,
          score: typeof latest.score === 'number' ? latest.score : null,
          entryLow: typeof latest.entry_low === 'number' ? latest.entry_low : null,
          entryHigh: typeof latest.entry_high === 'number' ? latest.entry_high : null,
          stopLoss: typeof latest.stop_loss === 'number' ? latest.stop_loss : null,
          targetPrice: typeof latest.target_price === 'number' ? latest.target_price : null,
        });
      } catch {
        setSignal(null);
      }
    })();
    return () => controller.abort();
  }, [symbol]);

  const switchMode = (live: boolean) => {
    setMode(live ? 'live' : 'paper');
    setConfigured(null);
    setSource(null);
    setNotice('');
    setShowCredentials(false);
    setOrders([]);
    setIntent(null);
    setApproval(null);
    setAcknowledged(false);
    setLiveAck('');
    setError('');
    saveStoredIntent(null);
  };

  const connect = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    const fields = new FormData(form);
    const keyId = String(fields.get('key_id') ?? '').trim();
    if (!keyId.toUpperCase().startsWith(mode === 'paper' ? 'PK' : 'AK')) {
      setError(t.keyMismatch);
      return;
    }
    setConnecting(true);
    setError('');
    setNotice('');
    try {
      await apiClient.post(path(mode, 'connect'), {
        key_id: keyId,
        secret_key: fields.get('secret_key'),
      });
      setConfigured(true);
      setSource('session');
      setShowCredentials(false);
      form.reset();
      setReload((current) => current + 1);
    } catch (err) {
      const status = (err as { response?: { status?: number } }).response?.status;
      if (status === 409) {
        setConfigured(true);
        setNotice(t.connected);
        setReload((current) => current + 1);
      } else if (status === 404 || status === 405) {
        setError(t.restartRequired);
      } else if (status === 401 || status === 424) {
        setError(t.rejected);
      } else if (status === undefined || status === 502) {
        setError(t.unreachable);
      } else {
        setError(getParsedApiError(err).message);
      }
    } finally {
      setConnecting(false);
    }
  };

  const disconnect = async () => {
    setError('');
    setNotice('');
    try {
      const { data } = await apiClient.delete<StatusResponse>(path(mode, 'connect'));
      setSource(data.source);
      setConfigured(data.configured);
      setNotice(t.cleared);
      setReload((current) => current + 1);
    } catch (err) {
      setError(getParsedApiError(err).message);
    }
  };

  const createIntent = async (event: FormEvent) => {
    event.preventDefault();
    const code = symbol.trim().toUpperCase();
    const shares = Number(quantity);
    const isMarket = orderType === 'market';
    if (!tickerPattern.test(code) || !Number.isSafeInteger(shares) || shares <= 0
      || (!isMarket && (!/^\d{1,10}(?:\.\d{1,2})?$/.test(priceValue) || Number(priceValue) <= 0))) {
      setError(t.invalid);
      return;
    }
    setError('');
    setApproval(null);
    setAcknowledged(false);
    try {
      const { data } = await apiClient.post<{ intent: Intent }>(path(mode, 'intents'), {
        symbol: code, side, quantity: shares,
        order_type: orderType, limit_price: isMarket ? null : priceValue,
        source: signal ? 'decision_signal' : 'manual',
        signal_ref: signal?.id ? String(signal.id) : null,
        signal_summary: signal ? {
          action: signal.action, action_label: signal.actionLabel, score: signal.score,
          entry_low: signal.entryLow, entry_high: signal.entryHigh,
          stop_loss: signal.stopLoss, target_price: signal.targetPrice,
        } : null,
      }, { timeout: 20000 });
      setIntent(data.intent);
      saveStoredIntent(data.intent);
      setNotice(language === 'zh'
        ? '待批准订单已创建，尚未发送到券商。'
        : 'Intent created. Nothing has been sent to the broker yet.');
    } catch (err) {
      setError(getParsedApiError(err).message);
    }
  };

  const approve = async () => {
    if (!intent || approving) return;
    if (!acknowledged || (mode === 'live' && liveAck.trim().toLowerCase() !== 'live')) {
      setError(mode === 'live' ? t.liveAckHint : t.noApprovalError);
      return;
    }
    setApproving(true);
    setError('');
    try {
      const { data } = await apiClient.post<Approval>(path(mode, `intents/${intent.id}/approve`), {
        symbol: intent.symbol, side: intent.side, quantity: intent.quantity,
        order_type: intent.order_type ?? 'limit', limit_price: intent.limit_price,
        acknowledgement: mode === 'live' ? LIVE_ACKNOWLEDGEMENT : PAPER_ACKNOWLEDGEMENT,
        live_ack: mode === 'live' ? 'live' : null,
      }, { timeout: 20000 });
      setApproval(data);
      setNow(Date.now());
      setIntent({ ...intent, status: 'approved' });
      saveStoredIntent({ ...intent, status: 'approved' });
    } catch (err) {
      setError(getParsedApiError(err).message);
    } finally {
      setApproving(false);
    }
  };

  const submit = async () => {
    if (!intent || !approval || submitting) return;
    setSubmitting(true);
    setError('');
    try {
      const { data } = await apiClient.post<{ order: Order }>(path(mode, 'orders'), {
        intent_id: intent.id, approval_token: approval.approval_token,
      }, { timeout: 70000 });
      setApproval(null);
      setIntent(null);
      setAcknowledged(false);
      setLiveAck('');
      saveStoredIntent(null);
      setNotice(`${t.submitted} · ${data.order.symbol} · ${t.brokerStatus} ${data.order.status}`);
      setReload((current) => current + 1);
    } catch (err) {
      const status = (err as { response?: { status?: number } }).response?.status;
      if (status === 410) {
        setApproval(null);
        setError(t.approvalExpiredError);
      } else if (status === 409 || status === 403) {
        setApproval(null);
        setError(t.noApprovalError);
      } else if (status === undefined || status >= 500) {
        setApproval(null);
        setError(t.uncertain);
      } else {
        setError(getParsedApiError(err).message);
      }
    } finally {
      setSubmitting(false);
    }
  };

  const cancelIntent = async () => {
    if (!intent) return;
    setError('');
    try {
      if (intent.status !== 'cancelled') {
        await apiClient.post(path(mode, `intents/${intent.id}/cancel`), {});
      }
    } catch {
      // The local draft is dropped regardless; the ledger keeps the audit entry.
    }
    setIntent(null);
    setApproval(null);
    setAcknowledged(false);
    saveStoredIntent(null);
  };

  const openOrderAction = (order: Order, kind: OrderAction['kind']) => {
    setOrderError('');
    setOrderNotice('');
    setOrderAction({ id: order.id, kind });
    setNewPrice(kind === 'modify' && order.limit_price ? Number(order.limit_price).toFixed(2) : '');
    setModifyAck(false);
    setModifyLiveAck('');
  };

  const closeOrderAction = () => {
    setOrderAction(null);
    setNewPrice('');
    setModifyAck(false);
    setModifyLiveAck('');
  };

  const cancelBrokerOrder = async (order: Order) => {
    if (orderBusy) return;
    setOrderBusy(true);
    setOrderError('');
    try {
      const { data } = await apiClient.post<{ order: Order }>(path(mode, `orders/${order.id}/cancel`), {
        symbol: order.symbol,
      }, { timeout: 20000 });
      closeOrderAction();
      setOrderNotice(`${t.cancelled} · ${data.order.symbol} · ${t.brokerStatus} ${data.order.status}`);
      setReload((current) => current + 1);
    } catch (err) {
      setOrderError(getParsedApiError(err).message);
    } finally {
      setOrderBusy(false);
    }
  };

  const modifyBrokerOrder = async (order: Order) => {
    if (orderBusy) return;
    if (!/^\d{1,10}(?:\.\d{1,2})?$/.test(newPrice) || Number(newPrice) <= 0) {
      setOrderError(t.invalidPrice);
      return;
    }
    if (order.limit_price && Number(newPrice) === Number(order.limit_price)) {
      setOrderError(t.samePrice);
      return;
    }
    if (!modifyAck || (mode === 'live' && modifyLiveAck.trim().toLowerCase() !== 'live')) {
      setOrderError(mode === 'live' ? t.liveAckHint : t.noApprovalError);
      return;
    }
    setOrderBusy(true);
    setOrderError('');
    try {
      const { data } = await apiClient.post<{ order: Order }>(path(mode, `orders/${order.id}/replace`), {
        symbol: order.symbol, side: order.side, quantity: order.qty,
        current_limit_price: Number(order.limit_price).toFixed(2),
        new_limit_price: Number(newPrice).toFixed(2),
        acknowledgement: mode === 'live' ? LIVE_ACKNOWLEDGEMENT : PAPER_ACKNOWLEDGEMENT,
        live_ack: mode === 'live' ? 'live' : null,
      }, { timeout: 20000 });
      closeOrderAction();
      setOrderNotice(`${t.modified} · ${data.order.symbol} · USD ${Number(newPrice).toFixed(2)} · ${t.brokerStatus} ${data.order.status}`);
      setReload((current) => current + 1);
    } catch (err) {
      setOrderError(getParsedApiError(err).message);
    } finally {
      setOrderBusy(false);
    }
  };

  const prefillFromSignal = () => {
    if (!signal) return;
    const isSell = ['sell', 'reduce', 'short', 'exit'].includes(String(signal.action ?? '').toLowerCase());
    setSide(isSell ? 'sell' : 'buy');
    const suggested = isSell
      ? (signal.targetPrice ?? signal.entryHigh ?? signal.entryLow)
      : (signal.entryHigh ?? signal.entryLow ?? signal.targetPrice);
    if (Number.isFinite(Number(suggested))) {
      // A signal suggests a price, so prefill it as a limit order.
      setOrderType('limit');
      setPriceValue(String(Number(suggested).toFixed(2)));
    }
  };

  const remaining = approval ? secondsLeft(approval, now) : 0;
  const expired = approval !== null && remaining === 0;

  return (
    <div className="grid items-start gap-4 xl:grid-cols-[minmax(340px,0.9fr)_minmax(0,1.1fr)]">
      <Card padding="md">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-semibold text-foreground">{t.title} · {mode === 'paper' ? t.paper : t.live}</h2>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" role="switch" checked={mode === 'live'}
              disabled={submitting || approving || connecting} onChange={(event) => switchMode(event.target.checked)} />
            {t.toggle}
          </label>
        </div>
        <p className="mb-3 text-sm text-secondary">{t.hint}</p>
        {mode === 'live' && <InlineAlert variant="warning" message={t.liveWarning} />}
        {configured === null && loading && <p role="status" className="my-3 text-sm">{t.checking}</p>}
        {configured === true && (
          <div className="my-3 flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm text-secondary">{source === 'session' ? t.sessionSource : t.envSource}</p>
            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn-secondary" disabled={loading || connecting || submitting}
                onClick={() => setShowCredentials((current) => !current)}>{t.replace}</button>
              <button type="button" className="btn-secondary" disabled={loading || connecting || submitting}
                onClick={() => void disconnect()}>{t.disconnect}</button>
            </div>
          </div>
        )}
        {(configured === false || showCredentials) && (
          <form key={mode} onSubmit={(event) => void connect(event)} autoComplete="off"
            className="my-4 grid gap-3 rounded-xl border border-border p-3 text-sm">
            <p className="text-secondary">{t.missing}</p>
            <label>{t.key}<input name="key_id" type="password" required autoComplete="off" className={inputClass} /></label>
            <label>{t.secret}<input name="secret_key" type="password" required autoComplete="off" className={inputClass} /></label>
            <p className="text-xs text-secondary">{t.temporary}</p>
            <button type="submit" className="btn-secondary" disabled={connecting}>
              {connecting ? t.checking : t.connect}
            </button>
          </form>
        )}
        {error && <InlineAlert variant="danger" message={error} />}
        {notice && <InlineAlert variant="info" message={notice} />}

        <div className="mt-3 rounded-xl border border-border p-3 text-sm">
          <h3 className="font-semibold">{t.signalTitle}</h3>
          {signal ? (
            <>
              <p className="mt-1 text-secondary">
                {signal.actionLabel ?? signal.action ?? '—'} · {t.score} {signal.score ?? '—'} ·
                {t.entryRange} {price(signal.entryLow)}–{price(signal.entryHigh)} ·
                {t.stop} {price(signal.stopLoss)} · {t.target} {price(signal.targetPrice)}
              </p>
              <button type="button" className="btn-secondary mt-2" disabled={!configured || intent !== null}
                onClick={prefillFromSignal}>{t.useSignal}</button>
            </>
          ) : (
            <p className="mt-1 text-secondary">{t.signalNone}</p>
          )}
        </div>

        {!intent ? (
          <form className="mt-4 grid grid-cols-2 gap-3 text-sm" onSubmit={(event) => void createIntent(event)}>
            <label>{t.symbol}<input required value={symbol} placeholder="AAPL" className={inputClass}
              onChange={(event) => setSymbol(event.target.value.toUpperCase())} /></label>
            <label>{t.side}<select value={side} className={inputClass}
              onChange={(event) => setSide(event.target.value as Side)}>
              <option value="buy">{t.buy}</option><option value="sell">{t.sell}</option>
            </select></label>
            <label>{t.qty}<input required type="number" min="1" step="1" value={quantity} className={inputClass}
              onChange={(event) => setQuantity(event.target.value)} /></label>
            <fieldset className="col-span-2">
              <legend>{t.orderType}</legend>
              <div className="mt-1 flex gap-2" role="radiogroup" aria-label={t.orderType}>
                {(['limit', 'market'] as const).map((value) => (
                  <button key={value} type="button" role="radio" aria-checked={orderType === value}
                    className={orderType === value ? 'btn-primary' : 'btn-secondary'}
                    onClick={() => setOrderType(value)}>
                    {value === 'limit' ? t.limitOrder : t.marketOrder}
                  </button>
                ))}
              </div>
            </fieldset>
            {orderType === 'limit' ? (
              <label className="col-span-2">{t.price}<input required type="number" min="0.01" step="0.01" value={priceValue} className={inputClass}
                onChange={(event) => setPriceValue(event.target.value)} /></label>
            ) : (
              <p role="note" className="col-span-2 rounded-xl border border-amber-400/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-100">
                {t.marketRisk}{mode === 'live' ? ` ${t.marketLiveRisk}` : ''}
              </p>
            )}
            <button type="submit" className="btn-primary col-span-2" disabled={!configured}>{t.create}</button>
          </form>
        ) : (
          <div className="mt-4 space-y-3 rounded-xl border border-border p-4">
            <p className="text-sm text-secondary">{mode === 'live' ? t.liveAckHint : t.expiry}</p>
            <p className="font-semibold">{intent.symbol} · {t[intent.side]} · {intent.quantity} · {
              intent.order_type === 'market' ? `${t.marketOrder} · ${t.marketPrice}` : `${t.limitOrder} USD ${intent.limit_price}`
            }</p>
            {intent.order_type === 'market' ? (
              <p className="text-xs text-amber-200">{t.marketRisk}{mode === 'live' ? ` ${t.marketLiveRisk}` : ''}</p>
            ) : null}
            <p className="text-xs text-secondary">{intent.source === 'decision_signal' ? t.signalTitle : t.draftTitle}</p>
            {!approval ? (
              <>
                <label className="flex items-start gap-2 text-sm">
                  <input type="checkbox" checked={acknowledged} onChange={(event) => setAcknowledged(event.target.checked)} />
                  {t.ack}
                </label>
                {mode === 'live' && (
                  <label>{t.liveAck}
                    <input value={liveAck} className={inputClass} placeholder="live" autoComplete="off"
                      onChange={(event) => setLiveAck(event.target.value)} />
                  </label>
                )}
                <div className="flex flex-wrap gap-2">
                  <button type="button" className="btn-primary"
                    disabled={approving || !acknowledged || (mode === 'live' && liveAck.trim().toLowerCase() !== 'live')}
                    onClick={() => void approve()}>{approving ? t.approving : t.approve}</button>
                  <button type="button" className="btn-secondary" disabled={approving || submitting}
                    onClick={() => void cancelIntent()}>{t.cancel}</button>
                </div>
              </>
            ) : (
              <>
                <p className="text-sm">
                  {expired ? t.tokenExpired : `${t.tokenTitle} ${remaining}s`}
                </p>
                <p className="text-xs text-secondary">{t.tokenNote}</p>
                <div className="flex flex-wrap gap-2">
                  <button type="button" className="btn-primary" disabled={expired || submitting}
                    onClick={() => void submit()}>{submitting ? t.submitting : t.submit}</button>
                  <button type="button" className="btn-secondary" disabled={submitting}
                    onClick={() => void cancelIntent()}>{t.cancel}</button>
                </div>
              </>
            )}
          </div>
        )}
      </Card>
      <Card padding="md">
        <div className="flex items-center justify-between gap-2">
          <h2 className="font-semibold">{t.recent} · {mode === 'paper' ? t.paper : t.live}</h2>
          <button type="button" className="btn-secondary" disabled={!configured || loading}
            onClick={() => { setError(''); setNotice(''); setReload((current) => current + 1); }}>{t.refresh}</button>
        </div>
        {account && (
          <div className="mt-3 rounded-xl border border-border p-3 text-sm">
            <h3 className="font-semibold">{t.account} · {mode === 'paper' ? t.paper : t.live}</h3>
            <div className="mt-2 grid grid-cols-2 gap-3">
              {[
                [t.equity, account.equity],
                [t.buyingPower, account.buying_power],
                [t.cash, account.cash_balance],
                [t.marketValue, account.long_market_value],
                [t.unrealized, account.unrealized_pl],
              ].filter(([, value]) => value !== null && value !== undefined).map(([label, value]) => (
                <div key={label}><p className="text-secondary">{label}</p><p className="font-semibold">{money(value)}</p></div>
              ))}
            </div>
          </div>
        )}
        <p className="mt-2 text-sm text-secondary">{t.accountScope}</p>
        {configured === true && (
          <div className="mt-3">
            <h3 className="text-sm font-semibold">{t.positions} · {mode === 'paper' ? t.paper : t.live}</h3>
            {positions.length === 0 ? <p className="mt-2 text-sm text-secondary">{t.emptyPositions}</p> : (
              <ul className="mt-2 divide-y divide-border">
                {positions.map((position) => (
                  <li key={position.symbol} className="flex flex-wrap items-center justify-between gap-2 py-2 text-sm">
                    <span className="font-medium">{position.symbol} · {position.qty} {t.shares}
                      {position.avg_entry_price ? ` · ${t.entry} ${money(position.avg_entry_price)}` : ''}
                      {position.current_price ? ` · ${t.current} ${money(position.current_price)}` : ''}</span>
                    <span className="text-secondary">{t.unrealized} {money(position.unrealized_pl)}
                      {position.unrealized_plpc ? ` (${position.unrealized_plpc}%)` : ''}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
        {orderError && <div className="mt-3"><InlineAlert variant="danger" message={orderError} /></div>}
        {orderNotice && <div className="mt-3"><InlineAlert variant="info" message={orderNotice} /></div>}
        {orders.length === 0 ? <p className="mt-4 text-sm text-secondary">{t.empty}</p> : (
          <ul className="mt-3 divide-y divide-border">
            {orders.map((order) => {
              const isOpen = OPEN_ORDER_STATUSES.has(order.status);
              const active = orderAction?.id === order.id ? orderAction : null;
              return (
                <li key={order.id} className="py-3 text-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium">{order.symbol} · {t[order.side]} · {order.qty}{order.limit_price ? ` · USD ${order.limit_price}` : order.type === 'market' ? ` · ${t.marketOrder}` : ''}</span>
                    <span className="text-secondary">{t.status} {order.status} · {t.filled} {order.filled_qty}
                      {order.filled_avg_price ? ` @ USD ${order.filled_avg_price}` : ''}</span>
                  </div>
                  {isOpen && !active && (
                    <div className="mt-2 flex flex-wrap gap-2">
                      {order.limit_price && (
                        <button type="button" className="btn-secondary" disabled={orderBusy}
                          onClick={() => openOrderAction(order, 'modify')}>{t.modify}</button>
                      )}
                      <button type="button" className="btn-secondary" disabled={orderBusy}
                        onClick={() => openOrderAction(order, 'cancel')}>{t.cancelOrder}</button>
                    </div>
                  )}
                  {isOpen && active?.kind === 'cancel' && (
                    <div className="mt-2 space-y-2 rounded-xl border border-border p-3">
                      <p>{t.cancelAsk}</p>
                      <div className="flex flex-wrap gap-2">
                        <button type="button" className="btn-primary" disabled={orderBusy}
                          onClick={() => void cancelBrokerOrder(order)}>{orderBusy ? t.waiting : t.confirmCancel}</button>
                        <button type="button" className="btn-secondary" disabled={orderBusy}
                          onClick={closeOrderAction}>{t.keepOrder}</button>
                      </div>
                    </div>
                  )}
                  {isOpen && active?.kind === 'modify' && (
                    <div className="mt-2 space-y-2 rounded-xl border border-border p-3">
                      <label>{t.newPrice}
                        <input type="number" min="0.01" step="0.01" value={newPrice} className={inputClass}
                          onChange={(event) => setNewPrice(event.target.value)} />
                      </label>
                      <label className="flex items-start gap-2">
                        <input type="checkbox" checked={modifyAck} onChange={(event) => setModifyAck(event.target.checked)} />
                        {t.modifyAck}
                      </label>
                      {mode === 'live' && (
                        <label>{t.liveAck}
                          <input value={modifyLiveAck} className={inputClass} placeholder="live" autoComplete="off"
                            onChange={(event) => setModifyLiveAck(event.target.value)} />
                        </label>
                      )}
                      <div className="flex flex-wrap gap-2">
                        <button type="button" className="btn-primary"
                          disabled={orderBusy || !modifyAck || (mode === 'live' && modifyLiveAck.trim().toLowerCase() !== 'live')}
                          onClick={() => void modifyBrokerOrder(order)}>{orderBusy ? t.waiting : t.confirmModify}</button>
                        <button type="button" className="btn-secondary" disabled={orderBusy}
                          onClick={closeOrderAction}>{t.closeModify}</button>
                      </div>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </Card>
    </div>
  );
}
