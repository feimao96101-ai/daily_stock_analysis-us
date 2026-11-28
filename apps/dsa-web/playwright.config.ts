import { defineConfig, devices } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const currentDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(currentDir, '../..');
const shouldRunWebSmoke = !!process.env.DSA_WEB_SMOKE_PASSWORD;
// The page under test is the vite dev server by default; DSA_WEB_SMOKE_BASE_URL
// points the smoke run at an already-built SPA served by the backend itself.
const smokeBase = process.env.DSA_WEB_SMOKE_BASE_URL || 'http://127.0.0.1:4173';
const backendStatusUrl = process.env.DSA_WEB_SMOKE_BACKEND_URL || 'http://127.0.0.1:8000/api/v1/auth/status';
const backendPort = (backendStatusUrl.match(/:(\d+)\//) ?? [])[1] || '8000';

function resolveBackendCommand() {
  if (process.env.DSA_WEB_SMOKE_BACKEND_CMD) {
    return process.env.DSA_WEB_SMOKE_BACKEND_CMD;
  }

  const unixVenvPython = path.join(repoRoot, '.venv', 'bin', 'python');
  if (fs.existsSync(unixVenvPython)) {
    return `${unixVenvPython} main.py --webui-only --host 127.0.0.1 --port ${backendPort}`;
  }

  const windowsVenvPython = path.join(repoRoot, '.venv', 'Scripts', 'python.exe');
  if (fs.existsSync(windowsVenvPython)) {
    return `"${windowsVenvPython}" main.py --webui-only --host 127.0.0.1 --port ${backendPort}`;
  }

  return `python main.py --webui-only --host 127.0.0.1 --port ${backendPort}`;
}

export default defineConfig({
  testDir: './e2e',
  // API-mocked fixtures own their server in playwright.fixture.config.ts.
  testIgnore: '**/fixtures/**',
  fullyParallel: false,
  retries: process.env.CI ? 2 : 0,
  reporter: 'list',
  use: {
    baseURL: smokeBase,
    locale: 'zh-CN',
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
    // Video recording hangs the browser teardown with the headless-shell build, so
    // it is opt-in: DSA_WEB_SMOKE_VIDEO=on keeps the recording on failure.
    video: process.env.DSA_WEB_SMOKE_VIDEO === 'on' ? 'retain-on-failure' : 'off',
  },
  webServer: shouldRunWebSmoke
    ? [
        {
          command: resolveBackendCommand(),
          cwd: repoRoot,
          url: backendStatusUrl,
          reuseExistingServer: !process.env.CI,
          timeout: 120_000,
        },
        ...(smokeBase.includes(':4173')
          ? [
              {
                command: 'npm run dev -- --host 127.0.0.1 --port 4173',
                cwd: currentDir,
                url: 'http://127.0.0.1:4173',
                reuseExistingServer: !process.env.CI,
                timeout: 120_000,
              },
            ]
          : []),
      ]
    : undefined,
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
  ],
});
