import { expect, test, type Page } from '@playwright/test';

// End-to-end paper-trading flow against the real backend: create intent → human
// approval → submission to Alpaca paper. No live keys are used, so nothing can
// touch real money.
const SYMBOL = 'AAPL';

async function apiJson(page: Page, path: string) {
  const response = await page.request.get(path);
  expect(response.ok(), `${path} → ${response.status()}`).toBe(true);
  return response.json();
}

async function loginIfRequired(page: Page) {
  const status = await (await page.request.get('/api/v1/auth/status')).json();
  if (!status.authEnabled) return;

  await page.goto('/login');
  await page.waitForLoadState('domcontentloaded');
  const password = process.env.DSA_WEB_SMOKE_PASSWORD ?? '';
  await page.fill('#password', password);
  const confirm = page.locator('#passwordConfirm');
  if (await confirm.isVisible({ timeout: 2_000 }).catch(() => false)) {
    await confirm.fill(password);
  }
  await Promise.all([
    page.waitForResponse((response) => response.url().includes('/api/v1/auth/login') && response.status() === 200, { timeout: 15_000 }),
    page.getByRole('button', { name: /授权进入工作台|完成设置并登录/ }).click(),
  ]);
}

test('a paper order only reaches Alpaca after the human approval step', async ({ page }) => {
  test.skip(!process.env.DSA_WEB_SMOKE_PASSWORD, 'Requires a dedicated authenticated smoke backend.');
  test.skip(process.env.DSA_WEB_SMOKE_ALPACA_PAPER !== '1', 'This test submits to Alpaca paper and requires explicit opt-in.');
  await loginIfRequired(page);
  const status = await apiJson(page, '/api/v1/manual-trading/paper/status');
  test.skip(!status.configured, 'Alpaca paper credentials are not configured on this backend.');

  await page.goto('/portfolio');
  await page.evaluate(() => sessionStorage.removeItem('dsa.manualTrading.intent'));
  await page.reload();
  await page.getByRole('button', { name: 'Alpaca 模拟盘' }).click();
  await page.getByText('高级：撤单、改价、按 AI 信号下单', { exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Alpaca 股票交易 · 模拟盘' })).toBeVisible();

  // A low limit reduces the chance of a simulated fill. The order can remain in the paper account.
  await page.fill('input[placeholder="AAPL"]', SYMBOL);
  await page.fill('input[type="number"][min="1"]', '1');
  await page.fill('input[type="number"][min="0.01"]', '1.00');
  await page.getByRole('button', { name: '创建待批准订单' }).click();
  await expect(page.getByText('待批准订单已创建，尚未发送到券商。')).toBeVisible();

  await expect(page.getByRole('button', { name: '批准并生成一次性令牌' })).toBeDisabled();
  await page.locator('label:has-text("我本人确认以上参数") input[type="checkbox"]').check();
  await page.getByRole('button', { name: '批准并生成一次性令牌' }).click();
  await expect(page.getByText('已批准 · 令牌剩余')).toBeVisible();

  await page.getByRole('button', { name: '提交到券商' }).click();
  await expect(page.getByText(`订单已提交 · ${SYMBOL} · 券商状态 accepted`)).toBeVisible();

  const orders = await apiJson(page, '/api/v1/manual-trading/paper/orders');
  const placed = orders.orders.find((order: { symbol: string }) => order.symbol === SYMBOL);
  expect(placed?.side).toBe('buy');
  expect(placed?.status).toBe('accepted');

  const ledger = await apiJson(page, '/api/v1/manual-trading/paper/intents');
  const intentId = ledger.intents.find((intent: { symbol: string }) => intent.symbol === SYMBOL)?.id;
  expect(intentId).toBeTruthy();

  const audit = await apiJson(page, '/api/v1/manual-trading/paper/audit');
  const trail = audit.audit
    .filter((event: { intent_id: string }) => event.intent_id === intentId)
    .map((event: { action: string }) => event.action);
  expect(trail).toEqual(['order_submitted', 'approval_redeemed', 'approved', 'intent_created']);
});
