'use strict';

const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { parseDotenv, resolveBind, isOwnedBackend, buildChildEnv } = require('../backend');

test('parseDotenv handles quotes, comments and export', () => {
  const env = parseDotenv('# c\nWEBUI_PORT=8100 # note\nexport WEBUI_HOST="0.0.0.0"\nBAD LINE\n');
  assert.strictEqual(env.WEBUI_PORT, '8100');
  assert.strictEqual(env.WEBUI_HOST, '0.0.0.0');
});

test('resolveBind reads .env without writing and maps wildcard host to loopback', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsa-launcher-'));
  fs.writeFileSync(path.join(dir, '.env'), 'WEBUI_HOST=0.0.0.0\nWEBUI_PORT=8123\n');
  const bind = resolveBind(dir, {});
  assert.deepStrictEqual(bind, { host: '0.0.0.0', port: 8123, connectHost: '127.0.0.1' });
});

test('resolveBind falls back to 127.0.0.1:8000', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsa-launcher-'));
  assert.deepStrictEqual(resolveBind(dir, {}), { host: '127.0.0.1', port: 8000, connectHost: '127.0.0.1' });
});

test('isOwnedBackend only matches DSA processes from this repo', () => {
  const repo = '/Users/me/dsa';
  assert.ok(isOwnedBackend({ command: 'python main.py --webui-only', cwd: repo }, repo));
  assert.ok(isOwnedBackend({ command: `${repo}/.venv/bin/python -X utf8 main.py --webui-only`, cwd: '/' }, repo));
  assert.ok(!isOwnedBackend({ command: 'python main.py', cwd: '/other' }, repo));
  assert.ok(!isOwnedBackend({ command: 'node server.js', cwd: '/elsewhere' }, repo));
  assert.ok(!isOwnedBackend({ command: '/usr/bin/some-daemon', cwd: repo }, repo));
});

test('buildChildEnv adds homebrew to PATH and forces unbuffered utf-8', () => {
  const env = buildChildEnv({ PATH: '/usr/bin:/bin' });
  assert.ok(env.PATH.startsWith('/opt/homebrew/bin'));
  assert.strictEqual(env.PYTHONUNBUFFERED, '1');
});
