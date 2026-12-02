import { expect, test } from '@playwright/test';

// Browser-level proof of the approval gate: the broker order endpoint is only
// ever reached after a human approval issues a single-use token. Every API call
// is intercepted here, so the specs never touch a real broker.
const intent = {
  id: 'intent-e2e-0001', mode: 'paper', symbol: 'AAPL', side: 'buy', quantity: 3,
  limit_price: '152.00', client_order_id: 'dsa-e2e-intent', source: 'manual',
  signal_ref: null, note: null, status: 'draft', created_at: '2026-11-27T00:00:00+00:00',
};

function mockApis(page: import('@playwright/test').Page, approvalTtlSeconds: number) {
  const orderRequests: string[] = [];
  page.on('request', (request) => {
    if (request.method() === 'POST' && /\/manual-trading\/(paper|live)\/orders$/.test(request.url())) {
      orderRequests.push(request.url());
    }
  });

  page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (!path.startsWith('/api/')) return route.continue();

    if (path.includes('/manual-trading/')) {
      const mode = path.includes('/manual-trading/live/') ? 'live' : 'paper';
      const modeIntent = { ...intent, mode };
      const method = route.request().method();
      if (method === 'GET') {
        if (path.endsWith('/status')) return route.fulfill({ json: { configured: true, source: 'env' } });
        if (path.endsWith('/orders')) return route.fulfill({ json: { orders: [] } });
        if (path.endsWith('/account')) return route.fulfill({ json: { account: { equity: '100000', buying_power: '100000', cash_balance: '100000' } } });
        if (path.endsWith('/positions')) return route.fulfill({ json: { positions: [] } });
        if (path.endsWith('/audit')) return route.fulfill({ json: { audit: [] } });
        return route.fulfill({ json: { intent: modeIntent } });
      }
      if (path.endsWith('/approve')) {
        return route.fulfill({
          json: {
            approval_token: 'e2e-approval-token-000000000000',
            issued_at: new Date().toISOString(),
            expires_at: new Date(Date.now() + approvalTtlSeconds * 1000).toISOString(),
            ttl_seconds: approvalTtlSeconds,
          },
        });
      }
      if (path.endsWith('/cancel')) return route.fulfill({ json: { intent: { ...modeIntent, status: 'cancelled' } } });
      if (path.endsWith('/intents')) return route.fulfill({ json: { intent: modeIntent } });
      if (path.endsWith('/orders')) {
        return route.fulfill({
          json: {
            order: { id: 'order-e2e', symbol: 'AAPL', side: 'buy', qty: '3', status: 'accepted',
              limit_price: '152.00', filled_qty: '0', filled_avg_price: null },
            intent: { ...modeIntent, status: 'submitted' },
          },
        });
      }
      return route.fulfill({ status: 404, json: { detail: 'not mocked' } });
    }

    if (path.endsWith('/auth/status')) return route.fulfill({ json: { authEnabled: false, loggedIn: true, setupState: 'no_password' } });
    if (path.endsWith('/portfolio/accounts')) return route.fulfill({ json: { accounts: [] } });
    if (path.endsWith('/portfolio/imports/csv/brokers')) return route.fulfill({ json: { brokers: [] } });
    return route.fulfill({ json: { items: [], total: 0, page: 1, pageSize: 20 } });
  });

  return orderRequests;
}

async function openTradingWorkspace(page: import('@playwright/test').Page, account = '模拟盘') {
  await page.goto('/portfolio');
  await page.getByRole('button', { name: `Alpaca ${account}` }).click();
  await page.getByText('高级：撤单、改价、按 AI 信号下单', { exact: true }).click();
  await expect(page.getByRole('heading', { name: `Alpaca 股票交易 · ${account}` })).toBeVisible();
}

async function fillForm(page: import('@playwright/test').Page, quantity: string, price: string) {
  await page.fill('input[placeholder="AAPL"]', 'AAPL');
  await page.fill('input[type="number"][min="1"]', quantity);
  await page.fill('input[type="number"][min="0.01"]', price);
}

test('no broker order request is sent before a human approval', async ({ page }) => {
  const orderRequests = mockApis(page, 120);
  await openTradingWorkspace(page);
  await fillForm(page, '3', '152.00');

  const approveButton = page.getByRole('button', { name: '批准并生成一次性令牌' });
  await page.getByRole('button', { name: '创建待批准订单' }).click();
  await expect(page.getByText('待批准订单已创建，尚未发送到券商。')).toBeVisible();
  await expect(approveButton).toBeDisabled();
  await expect(page.getByRole('button', { name: '提交到券商' })).toHaveCount(0);
  expect(orderRequests).toEqual([]);

  await page.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }).click();
  await expect(approveButton).toBeEnabled();
  expect(orderRequests).toEqual([]);

  await approveButton.click();
  await expect(page.getByText(/已批准 · 令牌剩余/)).toBeVisible();
  await expect(page.getByRole('button', { name: '提交到券商' })).toBeEnabled();
  expect(orderRequests).toEqual([]);

  await page.getByRole('button', { name: '提交到券商' }).click();
  await expect(page.getByText('订单已提交 · AAPL · 券商状态 accepted')).toBeVisible();
  expect(orderRequests.length).toBe(1);
});

test('cancelling the intent never reaches the broker order endpoint', async ({ page }) => {
  const orderRequests = mockApis(page, 120);
  await openTradingWorkspace(page);
  await fillForm(page, '3', '152.00');
  await page.getByRole('button', { name: '创建待批准订单' }).click();
  await expect(page.getByText('待批准订单已创建，尚未发送到券商。')).toBeVisible();
  await page.getByRole('button', { name: '取消该待批准订单' }).click();
  await expect(page.getByRole('button', { name: '创建待批准订单' })).toBeVisible();
  expect(orderRequests).toEqual([]);
});

test('live mode requires an extra typed confirmation before approval is possible', async ({ page }) => {
  const orderRequests = mockApis(page, 120);
  await openTradingWorkspace(page, '实盘');
  await expect(page.getByText('实盘模式：提交后的订单会动用真实资金。')).toBeVisible();

  await fillForm(page, '1', '150.00');
  await page.getByRole('button', { name: '创建待批准订单' }).click();
  await expect(page.getByText('待批准订单已创建，尚未发送到券商。')).toBeVisible();

  const approveButton = page.getByRole('button', { name: '批准并生成一次性令牌' });
  await page.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }).click();
  await expect(approveButton).toBeDisabled();
  await page.fill('input[placeholder="live"]', 'live');
  await expect(approveButton).toBeEnabled();
  await approveButton.click();
  await expect(page.getByText(/已批准 · 令牌剩余/)).toBeVisible();
  expect(orderRequests).toEqual([]);
});

test('an expired approval token blocks submission and asks for a new approval', async ({ page }) => {
  const orderRequests = mockApis(page, 1);
  await openTradingWorkspace(page);
  await fillForm(page, '3', '152.00');
  await page.getByRole('button', { name: '创建待批准订单' }).click();
  await page.getByRole('checkbox', { name: '我本人确认以上参数，并批准这笔订单' }).click();
  await page.getByRole('button', { name: '批准并生成一次性令牌' }).click();
  await expect(page.getByText('批准令牌已过期，必须重新批准。')).toBeVisible({ timeout: 10000 });
  await expect(page.getByRole('button', { name: '提交到券商' })).toBeDisabled();
  expect(orderRequests).toEqual([]);
});
