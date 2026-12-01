import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import apiClient from '../../../api';
import { UiLanguageProvider } from '../../../contexts/UiLanguageContext';
import { BrokerWorkspace } from '../BrokerWorkspace';

vi.mock('../../../api', () => ({ default: { get: vi.fn(), post: vi.fn(), delete: vi.fn() } }));
vi.mock('../../../api/analysis', () => ({ analysisApi: { analyzeAsync: vi.fn(async () => ({ taskId: 't1' })) } }));

const position = {
  symbol: 'AAPL', qty: '10', qty_available: '10', avg_entry_price: '150', current_price: '160',
  unrealized_pl: '100', unrealized_plpc: '0.0667', market_value: '1600',
};
const account = { equity: '10100', last_equity: '10000', cash: '8500', long_market_value: '1600', buying_power: '17000' };
const marketIntent = { id: 'intent-9', symbol: 'MSFT', side: 'buy', quantity: 3, order_type: 'market', limit_price: null };

let orderStatus = 'accepted';
let positions = [position];

function renderWorkspace(mode: 'paper' | 'live' = 'paper') {
  render(<UiLanguageProvider><BrokerWorkspace mode={mode} language="zh" /></UiLanguageProvider>);
}

describe('BrokerWorkspace', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    localStorage.setItem('dsa.uiLanguage', 'zh');
    localStorage.removeItem('dsa.portfolio.liveRefresh');
    orderStatus = 'accepted';
    positions = [position];
    vi.mocked(apiClient.get).mockImplementation(async (url: string) => {
      if (url.endsWith('/status')) return { data: { configured: true, source: 'env' } };
      if (url.endsWith('/account')) return { data: { account } };
      if (url.endsWith('/positions')) return { data: { positions } };
      if (url.endsWith('/orders')) {
        return { data: { orders: [{ id: 'order-1', symbol: 'MSFT', side: 'buy', qty: '3', status: orderStatus, type: 'market', limit_price: null, filled_qty: orderStatus === 'filled' ? '3' : '0', filled_avg_price: null }] } };
      }
      return { data: {} };
    });
    vi.mocked(apiClient.post).mockImplementation(async (url: string) => {
      if (url.endsWith('/intents')) return { data: { intent: marketIntent } };
      if (url.endsWith('/approve')) return { data: { approval_token: 'a'.repeat(32) } };
      if (url.endsWith('/orders')) return { data: { order: { id: 'order-1', symbol: 'MSFT', side: 'buy', qty: '3', status: 'accepted' } } };
      return { data: {} };
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('shows broker positions, totals and recent orders', async () => {
    renderWorkspace();
    const row = (await screen.findByText('AAPL', { selector: 'td' })).closest('tr') as HTMLTableRowElement;
    expect(within(row).getByText('+6.67%')).toBeInTheDocument();
    expect(screen.getByText('USD 10,100.00')).toBeInTheDocument();
    expect(screen.getByText('今日 +USD 100.00')).toBeInTheDocument();
    expect(screen.getByText('USD 8,500.00')).toBeInTheDocument();
    expect(screen.getByText(/MSFT · 买入 · 3 · 市价/)).toBeInTheDocument();
  });

  it('places a market order through approve and submit, then tracks the fill and refreshes holdings', async () => {
    renderWorkspace();
    await screen.findByText('AAPL', { selector: 'td' });
    fireEvent.click(screen.getByRole('button', { name: '下单' }));
    fireEvent.change(await screen.findByLabelText('股票代码'), { target: { value: 'MSFT' } });
    fireEvent.change(screen.getByLabelText('数量（整股）'), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: '下一步：确认' }));

    const confirmButton = await screen.findByRole('button', { name: '确认下单' });
    expect(confirmButton).toBeDisabled();
    const intentCall = vi.mocked(apiClient.post).mock.calls.find((call) => String(call[0]).endsWith('/intents'));
    expect(intentCall?.[1]).toMatchObject({ symbol: 'MSFT', side: 'buy', quantity: 3, order_type: 'market', limit_price: null });
    expect(vi.mocked(apiClient.post).mock.calls.some((call) => String(call[0]).endsWith('/orders'))).toBe(false);

    vi.useFakeTimers({ shouldAdvanceTime: true });
    fireEvent.click(screen.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }));
    fireEvent.click(screen.getByRole('button', { name: '确认下单' }));
    await screen.findByText('正在跟踪订单 MSFT 的成交状态…');

    const posts = vi.mocked(apiClient.post).mock.calls.map((call) => String(call[0]));
    expect(posts.slice(-2)).toEqual([
      '/api/v1/manual-trading/paper/intents/intent-9/approve',
      '/api/v1/manual-trading/paper/orders',
    ]);
    const approveCall = vi.mocked(apiClient.post).mock.calls.find((call) => String(call[0]).endsWith('/approve'));
    expect(approveCall?.[1]).toMatchObject({ order_type: 'market', limit_price: null, acknowledgement: 'I personally approve this order' });

    orderStatus = 'filled';
    positions = [position, { ...position, symbol: 'MSFT', qty: '3', market_value: '1200', current_price: '400', avg_entry_price: '400', unrealized_pl: '0', unrealized_plpc: '0' }];
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2100);
    });
    await screen.findByText('订单 MSFT 状态：filled，持仓已刷新。');
    expect(screen.getByText('MSFT', { selector: 'td' })).toBeInTheDocument();
  });

  it('requires the extra live confirmation before a live order can be sent', async () => {
    renderWorkspace('live');
    const row = (await screen.findByText('AAPL', { selector: 'td' })).closest('tr') as HTMLTableRowElement;
    fireEvent.click(within(row).getByRole('button', { name: '清仓' }));
    expect(await screen.findByLabelText('数量（整股）')).toHaveValue(10);
    fireEvent.click(screen.getByRole('button', { name: '下一步：确认' }));
    fireEvent.click(await screen.findByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }));
    expect(screen.getByRole('button', { name: '确认下单' })).toBeDisabled();
    fireEvent.change(screen.getByLabelText('实盘风险确认：输入 live'), { target: { value: 'live' } });
    await waitFor(() => expect(screen.getByRole('button', { name: '确认下单' })).toBeEnabled());
    const intentCall = vi.mocked(apiClient.post).mock.calls.find((call) => String(call[0]).endsWith('/intents'));
    expect(intentCall?.[0]).toBe('/api/v1/manual-trading/live/intents');
    expect(intentCall?.[1]).toMatchObject({ symbol: 'AAPL', side: 'sell', quantity: 10 });
  });

  it('refreshes prices every 5 seconds while live updates are on, and stops when switched off', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    renderWorkspace();
    const row = (await screen.findByText('AAPL', { selector: 'td' })).closest('tr') as HTMLTableRowElement;
    expect(within(row).getByText('160.0000')).toBeInTheDocument();
    expect(screen.getByText(/^最后更新 /)).toBeInTheDocument();

    positions = [{ ...position, current_price: '165', market_value: '1650', unrealized_pl: '150', unrealized_plpc: '0.1' }];
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5100);
    });
    await waitFor(() => expect(within(row).getByText('165.0000')).toBeInTheDocument());

    fireEvent.click(screen.getByRole('switch', { name: '实时更新' }));
    expect(localStorage.getItem('dsa.portfolio.liveRefresh')).toBe('off');
    const callsBefore = vi.mocked(apiClient.get).mock.calls.length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15000);
    });
    expect(vi.mocked(apiClient.get).mock.calls.length).toBe(callsBefore);
  });

  it('shows the connect panel when the broker mode is not configured', async () => {
    vi.mocked(apiClient.get).mockImplementation(async () => ({ data: { configured: false, source: null, orders: [] } }));
    renderWorkspace();
    expect(await screen.findByText('Alpaca 模拟盘还没有连接')).toBeInTheDocument();
  });
});
