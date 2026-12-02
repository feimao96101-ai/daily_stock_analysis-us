import { expect, test, type Page } from '@playwright/test';

// Runs against the real backend (no mocked APIs), paper mode only: it proves the
// approval gate is enforced by the server, not by the UI. Nothing is approved here,
// so no order can reach Alpaca.
const FORGED_TOKEN = 'x'.repeat(32);
const SYMBOL = 'TEST';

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

test('the live backend only places orders after a human approval', async ({ page }) => {
  const orderRequests: string[] = [];
  page.on('request', (request) => {
    if (request.method() === 'POST' && request.url().includes('/manual-trading/paper/orders')) {
      orderRequests.push(request.postData() ?? '');
    }
  });

  test.skip(!process.env.DSA_WEB_SMOKE_PASSWORD, 'Requires a dedicated authenticated smoke backend.');
  await loginIfRequired(page);
  const status = await apiJson(page, '/api/v1/manual-trading/paper/status');
  test.skip(!status.configured, 'Alpaca paper credentials are not configured on this backend.');

  await page.goto('/portfolio');
  await page.evaluate(() => sessionStorage.removeItem('dsa.manualTrading.intent'));
  await page.reload();
  await page.getByRole('button', { name: 'Alpaca 模拟盘' }).click();
  await page.getByText('高级：撤单、改价、按 AI 信号下单', { exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Alpaca 股票交易 · 模拟盘' })).toBeVisible();
  await expect(page.getByText(/每一步都需要人工确认，系统不会自动下单/)).toBeVisible();

  // An intent created through the panel stays a draft until a human approves it.
  await page.fill('input[placeholder="AAPL"]', SYMBOL);
  await page.fill('input[type="number"][min="1"]', '1');
  await page.fill('input[type="number"][min="0.01"]', '100.00');
  await page.getByRole('button', { name: '创建待批准订单' }).click();
  await expect(page.getByText('待批准订单已创建，尚未发送到券商。')).toBeVisible();
  await expect(page.getByRole('button', { name: '批准并生成一次性令牌' })).toBeDisabled();

  const ledger = await apiJson(page, '/api/v1/manual-trading/paper/intents');
  const draft = ledger.intents.find((item: { symbol: string }) => item.symbol === SYMBOL);
  expect(draft?.status, 'intent must stay a draft before approval').toBe('draft');

  // A browser that skips the approval step is rejected by the server itself, even
  // when it names a real intent and invents a token of the right shape.
  const forged = await page.evaluate(
    async (body) => {
      const response = await fetch('/api/v1/manual-trading/paper/orders', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      return { status: response.status, message: (await response.json()).message };
    },
    { intent_id: draft.id, approval_token: FORGED_TOKEN }
  );
  expect(forged.status, forged.message).toBe(403);

  await page.getByRole('button', { name: '取消该待批准订单' }).click();
  await expect(page.getByRole('button', { name: '创建待批准订单' })).toBeVisible();

  const afterCancel = await apiJson(page, '/api/v1/manual-trading/paper/intents');
  expect(afterCancel.intents.find((item: { symbol: string }) => item.symbol === SYMBOL)?.status).toBe('cancelled');

  // Only the deliberate forged probe touched the broker endpoint; the panel never did.
  expect(orderRequests, 'the panel must never reach the broker endpoint without approval').toEqual([
    JSON.stringify({ intent_id: draft.id, approval_token: FORGED_TOKEN }),
  ]);
});
