import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import apiClient from '../../../api';
import { UiLanguageProvider } from '../../../contexts/UiLanguageContext';
import { TradingPanel } from '../TradingPanel';

vi.mock('../../../api', () => ({ default: { get: vi.fn(), post: vi.fn(), delete: vi.fn() } }));

const draftIntent = {
  id: 'intent-1', mode: 'paper', symbol: 'AAPL', side: 'buy', quantity: 2, limit_price: '150.25',
  client_order_id: 'client-1', source: 'manual', signal_ref: null, note: null,
  status: 'draft', created_at: '2026-11-27T00:00:00+00:00',
};
const approval = {
  approval_token: 'a'.repeat(32),
  issued_at: new Date().toISOString(),
  expires_at: new Date(Date.now() + 120000).toISOString(),
  ttl_seconds: 120,
};

describe('TradingPanel', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    sessionStorage.clear();
    localStorage.setItem('dsa.uiLanguage', 'zh');
    vi.mocked(apiClient.get).mockImplementation(async (url) => {
      if (url.endsWith('/status')) return { data: { configured: true, source: 'env' } };
      if (url.endsWith('/account')) return { data: { account: {} } };
      if (url.endsWith('/positions')) return { data: { positions: [] } };
      return { data: { orders: [] } };
    });
    vi.mocked(apiClient.post).mockImplementation(async (url) => {
      if (url.endsWith('/approve')) return { data: approval };
      if (url.endsWith('/intents')) return { data: { intent: draftIntent } };
      if (url.endsWith('/cancel')) return { data: { intent: { ...draftIntent, status: 'cancelled' } } };
      return { data: { order: { id: 'test', symbol: 'AAPL', side: 'buy', qty: '2', status: 'accepted', limit_price: '150.25', filled_qty: '0', filled_avg_price: null } } };
    });
  });

  const fill = () => {
    fireEvent.change(screen.getByLabelText('股票代码'), { target: { value: 'AAPL' } });
    fireEvent.change(screen.getByLabelText('整股数量'), { target: { value: '2' } });
    fireEvent.change(screen.getByLabelText('限价（USD）'), { target: { value: '150.25' } });
  };

  const openDraft = async () => {
    render(<UiLanguageProvider><TradingPanel /></UiLanguageProvider>);
    await waitFor(() => expect(screen.getByRole('button', { name: '创建待批准订单' })).toBeEnabled());
    fill();
    fireEvent.click(screen.getByRole('button', { name: '创建待批准订单' }));
    await screen.findByText('待批准订单已创建，尚未发送到券商。');
  };

  it('creates an intent without ever touching the order endpoint', async () => {
    await openDraft();
    expect(screen.getByText('AAPL · 买入 · 2 · 限价 USD 150.25')).toBeInTheDocument();
    const calls = vi.mocked(apiClient.post).mock.calls.map((call) => String(call[0]));
    expect(calls.some((url) => url.endsWith('/orders'))).toBe(false);
    expect(calls).toContain('/api/v1/manual-trading/paper/intents');
  });

  it('creates a market intent without a price and echoes the type on approval', async () => {
    const marketIntent = { ...draftIntent, order_type: 'market', limit_price: null };
    vi.mocked(apiClient.post).mockImplementation(async (url) => {
      if (url.endsWith('/approve')) return { data: approval };
      if (url.endsWith('/intents')) return { data: { intent: marketIntent } };
      return { data: {} };
    });
    render(<UiLanguageProvider><TradingPanel /></UiLanguageProvider>);
    await waitFor(() => expect(screen.getByRole('button', { name: '创建待批准订单' })).toBeEnabled());
    fireEvent.change(screen.getByLabelText('股票代码'), { target: { value: 'AAPL' } });
    fireEvent.change(screen.getByLabelText('整股数量'), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('radio', { name: '现价（市价单）' }));
    expect(screen.queryByLabelText('限价（USD）')).not.toBeInTheDocument();
    expect(screen.getByRole('note')).toHaveTextContent('市价单不设价格上限');
    fireEvent.click(screen.getByRole('button', { name: '创建待批准订单' }));
    await screen.findByText('AAPL · 买入 · 2 · 现价（市价单） · 按成交时市价');

    const intentCall = vi.mocked(apiClient.post).mock.calls.find((call) => String(call[0]).endsWith('/intents'));
    expect(intentCall?.[1]).toMatchObject({ symbol: 'AAPL', quantity: 2, order_type: 'market', limit_price: null });
    fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }));
    fireEvent.click(screen.getByRole('button', { name: '批准并生成一次性令牌' }));
    await screen.findByText(/已批准 · 令牌剩余/);
    const approveCall = vi.mocked(apiClient.post).mock.calls.find((call) => String(call[0]).endsWith('/approve'));
    expect(approveCall?.[1]).toMatchObject({ order_type: 'market', limit_price: null });
    expect(vi.mocked(apiClient.post).mock.calls.some((call) => String(call[0]).endsWith('/orders'))).toBe(false);
  });

  it('approval stays disabled until the human ticks the confirmation box', async () => {
    await openDraft();
    const approveButton = screen.getByRole('button', { name: '批准并生成一次性令牌' });
    expect(approveButton).toBeDisabled();
    fireEvent.click(approveButton);
    expect(vi.mocked(apiClient.post).mock.calls.some((call) => String(call[0]).endsWith('/approve'))).toBe(false);
    fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }));
    expect(screen.getByRole('button', { name: '批准并生成一次性令牌' })).toBeEnabled();
  });

  it('submits only after approval, with the single-use token', async () => {
    await openDraft();
    fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }));
    fireEvent.click(screen.getByRole('button', { name: '批准并生成一次性令牌' }));
    await screen.findByText(/已批准 · 令牌剩余/);
    fireEvent.click(screen.getByRole('button', { name: '提交到券商' }));
    await screen.findByText('订单已提交 · AAPL · 券商状态 accepted');
    const orderCall = vi.mocked(apiClient.post).mock.calls.find((call) => String(call[0]).endsWith('/orders'));
    expect(orderCall?.[0]).toBe('/api/v1/manual-trading/paper/orders');
    expect(orderCall?.[1]).toEqual({ intent_id: 'intent-1', approval_token: 'a'.repeat(32) });
    expect(sessionStorage.getItem('dsa.manualTrading.intent')).toBeNull();
  });

  it('refuses to submit when the approval token expired', async () => {
    await openDraft();
    fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }));
    vi.mocked(apiClient.post).mockImplementation(async (url) => {
      if (url.endsWith('/approve')) return { data: { ...approval, expires_at: new Date(Date.now() - 1000).toISOString() } };
      return { data: {} };
    });
    fireEvent.click(screen.getByRole('button', { name: '批准并生成一次性令牌' }));
    await screen.findByText('批准令牌已过期，必须重新批准。');
    expect(screen.getByRole('button', { name: '提交到券商' })).toBeDisabled();
    expect(vi.mocked(apiClient.post).mock.calls.some((call) => String(call[0]).endsWith('/orders'))).toBe(false);
  });

  it('shows the countdown and blocks submission once it runs out', async () => {
    await openDraft();
    fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }));
    fireEvent.click(screen.getByRole('button', { name: '批准并生成一次性令牌' }));
    await screen.findByText(/已批准 · 令牌剩余/);
    vi.mocked(apiClient.post).mockImplementation(async (url) => {
      if (url.endsWith('/orders')) return Promise.reject({ response: { status: 410, data: { error: 'approval_expired', message: 'expired' } } });
      return { data: {} };
    });
    fireEvent.click(screen.getByRole('button', { name: '提交到券商' }));
    await screen.findByText('批准已过期，请重新批准。');
    expect(vi.mocked(apiClient.post).mock.calls.filter((call) => String(call[0]).endsWith('/orders')).length).toBe(1);
    await screen.findByText('批准并生成一次性令牌');
  });

  it('requires the extra live confirmation before a live order can be approved', async () => {
    render(<UiLanguageProvider><TradingPanel /></UiLanguageProvider>);
    fireEvent.click(screen.getByRole('switch'));
    await waitFor(() => expect(screen.getByRole('button', { name: '创建待批准订单' })).toBeEnabled());
    expect(screen.getByText('实盘模式：提交后的订单会动用真实资金。')).toBeInTheDocument();
    fill();
    fireEvent.click(screen.getByRole('button', { name: '创建待批准订单' }));
    await screen.findByText('待批准订单已创建，尚未发送到券商。');
    fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }));
    expect(screen.getByRole('button', { name: '批准并生成一次性令牌' })).toBeDisabled();
    fireEvent.change(screen.getByLabelText('实盘风险确认：输入 live'), { target: { value: 'live' } });
    fireEvent.click(screen.getByRole('button', { name: '批准并生成一次性令牌' }));
    await waitFor(() => expect(screen.getByRole('button', { name: '提交到券商' })).toBeEnabled());
    const approveCall = vi.mocked(apiClient.post).mock.calls.find((call) => String(call[0]).endsWith('/approve'));
    expect(approveCall?.[1]).toMatchObject({ acknowledgement: 'I personally approve this live order and accept real-money risk', live_ack: 'live' });
  });

  it('prefills the order from the latest DSA decision signal', async () => {
    vi.mocked(apiClient.get).mockImplementation(async (url) => {
      if (url.endsWith('/status')) return { data: { configured: true, source: 'env' } };
      if (url.includes('decision-signals')) {
        return { data: { items: [{ id: 12, action: 'buy', action_label: '买入', score: 78.4, entry_low: 150.1, entry_high: 152.0, stop_loss: 148.0, target_price: 160.0, status: 'active' }] } };
      }
      if (url.endsWith('/account')) return { data: { account: {} } };
      if (url.endsWith('/positions')) return { data: { positions: [] } };
      return { data: { orders: [] } };
    });
    render(<UiLanguageProvider><TradingPanel /></UiLanguageProvider>);
    fireEvent.change(screen.getByLabelText('股票代码'), { target: { value: 'AAPL' } });
    await screen.findByText(/入场区间 USD 150.10–USD 152.00/);
    fireEvent.click(screen.getByRole('button', { name: '按信号填入' }));
    expect((screen.getByLabelText('限价（USD）') as HTMLInputElement).value).toBe('152.00');
    fireEvent.change(screen.getByLabelText('整股数量'), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: '创建待批准订单' }));
    const intentCall = vi.mocked(apiClient.post).mock.calls.find((call) => String(call[0]).endsWith('/intents'));
    expect(intentCall?.[1]).toMatchObject({ symbol: 'AAPL', side: 'buy', quantity: 3, limit_price: '152.00', source: 'decision_signal', signal_ref: '12' });
  });

  it('cancels the intent instead of sending anything to the broker', async () => {
    await openDraft();
    fireEvent.click(screen.getByRole('button', { name: '取消该待批准订单' }));
    await waitFor(() => expect(screen.getByRole('button', { name: '创建待批准订单' })).toBeEnabled());
    expect(vi.mocked(apiClient.post).mock.calls.some((call) => String(call[0]).endsWith('/orders'))).toBe(false);
    expect(vi.mocked(apiClient.post).mock.calls.some((call) => String(call[0]).endsWith('/cancel'))).toBe(true);
  });

  const renderDisconnected = async (
    status: () => { configured: boolean; source: string | null } = () => ({ configured: false, source: null }),
  ) => {
    vi.mocked(apiClient.get).mockImplementation(async (url) => {
      if (url.endsWith('/status')) return { data: status() };
      if (url.endsWith('/account')) return { data: { account: {} } };
      if (url.endsWith('/positions')) return { data: { positions: [] } };
      return { data: { orders: [] } };
    });
    render(<UiLanguageProvider><TradingPanel /></UiLanguageProvider>);
    await waitFor(() => expect(screen.getByRole('button', { name: '验证并连接' })).toBeEnabled());
  };

  it('keeps the typed credentials and explains a rejected connection', async () => {
    vi.mocked(apiClient.post).mockRejectedValue({ response: { status: 424 } });
    await renderDisconnected();
    fireEvent.change(screen.getByLabelText('API Key ID'), { target: { value: 'PKABCDEFGHIJKLMNOP' } });
    fireEvent.change(screen.getByLabelText('Secret Key'), { target: { value: 'not-the-pair' } });
    fireEvent.click(screen.getByRole('button', { name: '验证并连接' }));
    await screen.findByText('凭据被 Alpaca 拒绝。请检查 Key 与 Secret 是否成对，模拟盘 Key 是否以 PK 开头。');
    expect((screen.getByLabelText('API Key ID') as HTMLInputElement).value).toBe('PKABCDEFGHIJKLMNOP');
    expect((screen.getByLabelText('Secret Key') as HTMLInputElement).value).toBe('not-the-pair');
  });

  it('blocks a key that does not match the mode before calling the backend', async () => {
    await renderDisconnected();
    fireEvent.change(screen.getByLabelText('API Key ID'), { target: { value: 'AKABCDEFGHIJKLMNOP' } });
    fireEvent.change(screen.getByLabelText('Secret Key'), { target: { value: 'any-secret' } });
    fireEvent.click(screen.getByRole('button', { name: '验证并连接' }));
    await screen.findByText('模式与 Key 不匹配：模拟盘 Key 以 PK 开头，实盘 Key 以 AK 开头。');
    expect(apiClient.post).not.toHaveBeenCalled();
  });

  it('shows a network hint when Alpaca is unreachable', async () => {
    vi.mocked(apiClient.post).mockRejectedValue({ response: { status: 502 } });
    await renderDisconnected();
    fireEvent.change(screen.getByLabelText('API Key ID'), { target: { value: 'PKABCDEFGHIJKLMNOP' } });
    fireEvent.change(screen.getByLabelText('Secret Key'), { target: { value: 'any-secret' } });
    fireEvent.click(screen.getByRole('button', { name: '验证并连接' }));
    await screen.findByText('连不上 Alpaca，请检查网络后重试。');
  });

  it('treats 409 as already connected and refreshes the state', async () => {
    let statusChecks = 0;
    vi.mocked(apiClient.post).mockRejectedValue({ response: { status: 409 } });
    await renderDisconnected(() => statusChecks++ > 0
      ? { configured: true, source: 'env' }
      : { configured: false, source: null });
    fireEvent.change(screen.getByLabelText('API Key ID'), { target: { value: 'PKABCDEFGHIJKLMNOP' } });
    fireEvent.change(screen.getByLabelText('Secret Key'), { target: { value: 'any-secret' } });
    fireEvent.click(screen.getByRole('button', { name: '验证并连接' }));
    await screen.findByText('该模式已连接，无需重新连接。');
    await waitFor(() => expect(screen.getByRole('button', { name: '创建待批准订单' })).toBeEnabled());
  });

  it('shows the account balance and broker positions', async () => {
    vi.mocked(apiClient.get).mockImplementation(async (url) => {
      if (url.endsWith('/status')) return { data: { configured: true, source: 'env' } };
      if (url.endsWith('/account')) return {
        data: { account: { equity: '1000000', buying_power: '2000000', cash_balance: '999000', long_market_value: '355.58', unrealized_pl: '12.34' } },
      };
      if (url.endsWith('/positions')) return {
        data: { positions: [{ symbol: 'AAPL', qty: '2', qty_available: '2', avg_entry_price: '150.25', current_price: '155.85', unrealized_pl: '11.20', unrealized_plpc: '3.727252' }] },
      };
      return { data: { orders: [] } };
    });
    render(<UiLanguageProvider><TradingPanel /></UiLanguageProvider>);
    await waitFor(() => expect(screen.getByText(/账户概览/)).toBeInTheDocument());
    expect(screen.getByText('USD 1,000,000.00')).toBeInTheDocument();
    expect(screen.getByText('USD 2,000,000.00')).toBeInTheDocument();
    expect(screen.getByText('券商持仓 · 模拟盘')).toBeInTheDocument();
    expect(screen.getByText(/AAPL · 2 股数/)).toBeInTheDocument();
  });

  it('labels the credential source and clears session credentials on disconnect', async () => {
    let connected = false;
    vi.mocked(apiClient.post).mockImplementation(async () => {
      connected = true;
      return { data: { configured: true, source: 'session' } };
    });
    await renderDisconnected(() => ({ configured: connected, source: connected ? 'session' : null }));
    fireEvent.change(screen.getByLabelText('API Key ID'), { target: { value: 'PKABCDEFGHIJKLMNOP' } });
    fireEvent.change(screen.getByLabelText('Secret Key'), { target: { value: 'paired-secret' } });
    fireEvent.click(screen.getByRole('button', { name: '验证并连接' }));
    await waitFor(() => expect(screen.getByRole('button', { name: '创建待批准订单' })).toBeEnabled());
    expect(screen.getByText('本次会话有效，重启后需重新连接。')).toBeInTheDocument();

    vi.mocked(apiClient.delete).mockImplementation(async () => {
      connected = false;
      return { data: { configured: false, source: null } };
    });
    fireEvent.click(screen.getByRole('button', { name: '断开连接' }));
    await screen.findByText('会话凭据已清除。若该模式仍显示已连接，说明凭据来自 .env。');
    await waitFor(() => expect(screen.getByRole('button', { name: '创建待批准订单' })).toBeDisabled());
  });

  it('lets a .env configured panel replace its credentials without a restart', async () => {
    let source = 'env';
    vi.mocked(apiClient.get).mockImplementation(async (url) => {
      if (url.endsWith('/status')) return { data: { configured: true, source } };
      if (url.endsWith('/account')) return { data: { account: {} } };
      if (url.endsWith('/positions')) return { data: { positions: [] } };
      return { data: { orders: [] } };
    });
    vi.mocked(apiClient.post).mockImplementation(async () => {
      source = 'session';
      return { data: { configured: true, source: 'session' } };
    });
    render(<UiLanguageProvider><TradingPanel /></UiLanguageProvider>);
    await waitFor(() => expect(screen.getByRole('button', { name: '创建待批准订单' })).toBeEnabled());
    fireEvent.click(screen.getByRole('button', { name: '更换凭据' }));
    fireEvent.change(screen.getByLabelText('API Key ID'), { target: { value: 'PKNEWKEY' } });
    fireEvent.change(screen.getByLabelText('Secret Key'), { target: { value: 'new-secret' } });
    fireEvent.click(screen.getByRole('button', { name: '验证并连接' }));
    await waitFor(() => expect(screen.getByText('本次会话有效，重启后需重新连接。')).toBeInTheDocument());
  });
  describe('broker order cancel / reprice', () => {
    const openOrder = {
      id: '0f2c9a3e-1111-4222-8333-944455556666', symbol: 'NVDA', side: 'buy', qty: '10',
      status: 'new', limit_price: '150', filled_qty: '0', filled_avg_price: null,
    };
    const doneOrder = { ...openOrder, id: 'done-1', symbol: 'AAPL', status: 'canceled', limit_price: '1' };

    const renderWithOrders = async () => {
      vi.mocked(apiClient.get).mockImplementation(async (url) => {
        if (url.endsWith('/status')) return { data: { configured: true, source: 'env' } };
        if (url.endsWith('/account')) return { data: { account: {} } };
        if (url.endsWith('/positions')) return { data: { positions: [] } };
        return { data: { orders: [openOrder, doneOrder] } };
      });
      render(<UiLanguageProvider><TradingPanel /></UiLanguageProvider>);
      await screen.findByText('NVDA · 买入 · 10 · USD 150');
    };

    it('offers cancel and reprice only for orders that are still open', async () => {
      await renderWithOrders();
      expect(screen.getAllByRole('button', { name: '撤单' })).toHaveLength(1);
      expect(screen.getAllByRole('button', { name: '改价' })).toHaveLength(1);
    });

    it('cancels only after a second confirmation click', async () => {
      vi.mocked(apiClient.post).mockResolvedValue({ data: { order: { ...openOrder, status: 'pending_cancel' } } });
      await renderWithOrders();
      fireEvent.click(screen.getByRole('button', { name: '撤单' }));
      expect(apiClient.post).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: '确认撤单' }));
      await screen.findByText('撤单请求已发送 · NVDA · 券商状态 pending_cancel');
      expect(apiClient.post).toHaveBeenCalledWith(
        `/api/v1/manual-trading/paper/orders/${openOrder.id}/cancel`, { symbol: 'NVDA' }, { timeout: 20000 },
      );
    });

    it('reprices only after the human confirmation box is ticked', async () => {
      vi.mocked(apiClient.post).mockResolvedValue({ data: { order: { ...openOrder, id: 'new-id', limit_price: '152.5', status: 'accepted' } } });
      await renderWithOrders();
      fireEvent.click(screen.getByRole('button', { name: '改价' }));
      fireEvent.change(screen.getByLabelText('新限价（USD）'), { target: { value: '152.5' } });
      expect(screen.getByRole('button', { name: '确认改价' })).toBeDisabled();
      fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认把这笔订单改为新限价' }));
      fireEvent.click(screen.getByRole('button', { name: '确认改价' }));
      await screen.findByText('改价已提交 · NVDA · USD 152.50 · 券商状态 accepted');
      expect(apiClient.post).toHaveBeenCalledWith(
        `/api/v1/manual-trading/paper/orders/${openOrder.id}/replace`,
        expect.objectContaining({
          symbol: 'NVDA', side: 'buy', quantity: '10', current_limit_price: '150.00',
          new_limit_price: '152.50', acknowledgement: 'I personally approve this order',
        }),
        { timeout: 20000 },
      );
    });

    it('does not send a reprice with the same price', async () => {
      await renderWithOrders();
      fireEvent.click(screen.getByRole('button', { name: '改价' }));
      fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认把这笔订单改为新限价' }));
      fireEvent.click(screen.getByRole('button', { name: '确认改价' }));
      await screen.findByText('新限价与当前限价相同。');
      expect(apiClient.post).not.toHaveBeenCalled();
    });
  });
});
