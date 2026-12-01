'use strict';

// Backend process management for the personal macOS launcher.
// Runs `<repo>/.venv/bin/python main.py --webui-only`, frees the port from
// stale DSA processes, and waits for /api/health.

const fs = require('fs');
const path = require('path');
const http = require('http');
const { spawn, execFile } = require('child_process');

const DEFAULT_HOST = '127.0.0.1';
const DEFAULT_PORT = 8000;
const LOG_MAX_BYTES = 10 * 1024 * 1024;

function parseDotenv(text) {
  const out = {};
  for (const raw of String(text || '').split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const m = line.match(/^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/);
    if (!m) continue;
    let value = m[2].trim();
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    } else {
      value = value.replace(/\s+#.*$/, '');
    }
    out[m[1]] = value;
  }
  return out;
}

// Read-only: the launcher never writes .env.
function resolveBind(repoDir, env = process.env) {
  let fileEnv = {};
  try {
    fileEnv = parseDotenv(fs.readFileSync(path.join(repoDir, '.env'), 'utf8'));
  } catch (_) {
    // no .env: fall back to defaults
  }
  const host = env.WEBUI_HOST || fileEnv.WEBUI_HOST || DEFAULT_HOST;
  const portRaw = env.WEBUI_PORT || fileEnv.WEBUI_PORT;
  const port = Number.parseInt(portRaw, 10) > 0 ? Number.parseInt(portRaw, 10) : DEFAULT_PORT;
  const connectHost = host === '0.0.0.0' || host === '::' || host === '' ? '127.0.0.1' : host;
  return { host, port, connectHost };
}

function run(cmd, args) {
  return new Promise((resolve) => {
    execFile(cmd, args, { timeout: 5000 }, (err, stdout) => {
      resolve(err && !stdout ? '' : String(stdout || ''));
    });
  });
}

async function listListeners(port) {
  const out = await run('/usr/sbin/lsof', ['-nP', `-iTCP:${port}`, '-sTCP:LISTEN', '-t']);
  return [...new Set(out.split(/\s+/).filter(Boolean).map(Number))].filter((p) => p > 0 && p !== process.pid);
}

async function describeProcess(pid) {
  const command = (await run('/bin/ps', ['-o', 'command=', '-p', String(pid)])).trim();
  const cwdOut = await run('/usr/sbin/lsof', ['-a', '-p', String(pid), '-d', 'cwd', '-Fn']);
  const cwdLine = cwdOut.split('\n').find((l) => l.startsWith('n'));
  return { pid, command, cwd: cwdLine ? cwdLine.slice(1) : '' };
}

// A listener counts as a stale DSA backend when it runs main.py/server from this repo.
function isOwnedBackend(proc, repoDir) {
  if (!proc || !proc.command) return false;
  const repo = path.resolve(repoDir);
  const fromRepo = proc.cwd === repo || proc.command.includes(repo);
  const looksLikeDsa = /\bmain\.py\b|\bserver(:app|\.py)\b|uvicorn/.test(proc.command);
  return fromRepo && looksLikeDsa;
}

function isAlive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (_) {
    return false;
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function terminate(pid, { group = false, graceMs = 8000 } = {}) {
  const target = group ? -pid : pid;
  try { process.kill(target, 'SIGTERM'); } catch (_) { /* already gone */ }
  const deadline = Date.now() + graceMs;
  while (Date.now() < deadline) {
    if (!isAlive(pid)) return;
    await sleep(200);
  }
  try { process.kill(target, 'SIGKILL'); } catch (_) { /* already gone */ }
  await sleep(300);
}

async function waitPortFree(port, timeoutMs = 8000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if ((await listListeners(port)).length === 0) return true;
    await sleep(250);
  }
  return false;
}

function checkHealth(host, port, timeoutMs = 2000) {
  return new Promise((resolve) => {
    const req = http.get({ host, port, path: '/api/health', timeout: timeoutMs }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on('timeout', () => { req.destroy(); resolve(false); });
    req.on('error', () => resolve(false));
  });
}

function rotateLog(logFile) {
  try {
    if (fs.statSync(logFile).size > LOG_MAX_BYTES) {
      fs.renameSync(logFile, `${logFile}.1`);
    }
  } catch (_) {
    // missing file is fine
  }
}

function buildChildEnv(base = process.env) {
  // GUI apps launched from Finder get a minimal PATH; add the usual tool dirs.
  const extra = ['/opt/homebrew/bin', '/opt/homebrew/sbin', '/usr/local/bin'];
  const parts = String(base.PATH || '/usr/bin:/bin:/usr/sbin:/sbin').split(':');
  const pathValue = [...extra.filter((p) => !parts.includes(p)), ...parts].join(':');
  return {
    ...base,
    PATH: pathValue,
    PYTHONUNBUFFERED: '1',
    PYTHONIOENCODING: 'utf-8',
    LANG: base.LANG || 'en_US.UTF-8',
  };
}

class Backend {
  constructor({ repoDir, logFile, onStatus, confirmKill }) {
    this.repoDir = repoDir;
    this.logFile = logFile;
    this.onStatus = onStatus || (() => {});
    this.confirmKill = confirmKill || (async () => false);
    this.child = null;
    this.stopping = false;
    this.status = 'stopped';
    this.bind = resolveBind(repoDir);
  }

  get url() {
    return `http://${this.bind.connectHost}:${this.bind.port}/`;
  }

  setStatus(status, detail = '') {
    this.status = status;
    this.onStatus(status, detail);
  }

  log(line) {
    try {
      fs.appendFileSync(this.logFile, `[launcher ${new Date().toISOString()}] ${line}\n`);
    } catch (_) {
      // logging must never break the launcher
    }
  }

  pythonPath() {
    return path.join(this.repoDir, '.venv', 'bin', 'python');
  }

  async freePort() {
    const { port } = this.bind;
    const pids = await listListeners(port);
    for (const pid of pids) {
      const proc = await describeProcess(pid);
      if (isOwnedBackend(proc, this.repoDir)) {
        this.log(`Port ${port} held by stale DSA backend pid=${pid} (${proc.command}); stopping it`);
        await terminate(pid);
      } else {
        const ok = await this.confirmKill(proc, port);
        if (!ok) throw new Error(`端口 ${port} 被其他程序占用：${proc.command || `pid ${pid}`}`);
        this.log(`Port ${port} held by pid=${pid} (${proc.command}); stopping it after user confirmation`);
        await terminate(pid);
      }
    }
    if (pids.length && !(await waitPortFree(port))) {
      throw new Error(`端口 ${port} 释放失败，请稍后重试`);
    }
  }

  async start() {
    if (this.child) return;
    this.bind = resolveBind(this.repoDir);
    const python = this.pythonPath();
    if (!fs.existsSync(python)) {
      throw new Error(`找不到 Python 虚拟环境：${python}`);
    }
    this.setStatus('starting');
    await this.freePort();

    fs.mkdirSync(path.dirname(this.logFile), { recursive: true });
    rotateLog(this.logFile);
    const fd = fs.openSync(this.logFile, 'a');
    const args = ['-X', 'utf8', 'main.py', '--webui-only'];
    this.log(`Starting backend: ${python} ${args.join(' ')} (cwd=${this.repoDir})`);
    const child = spawn(python, args, {
      cwd: this.repoDir,
      env: buildChildEnv(),
      stdio: ['ignore', fd, fd],
      detached: true, // own process group so restart/quit also stops children
    });
    fs.closeSync(fd);
    this.child = child;
    this.stopping = false;

    child.on('exit', (code, signal) => {
      this.log(`Backend exited code=${code} signal=${signal}`);
      if (this.child === child) this.child = null;
      if (!this.stopping) this.setStatus('crashed', `code=${code} signal=${signal}`);
    });

    const ready = await this.waitReady(child);
    if (!ready) {
      if (this.child === child) await this.stop();
      throw new Error('后端启动超时或启动失败，请查看日志');
    }
    this.setStatus('running');
  }

  async waitReady(child, timeoutMs = 180000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (this.child !== child) return false; // exited early
      if (await checkHealth(this.bind.connectHost, this.bind.port)) return true;
      await sleep(500);
    }
    return false;
  }

  async stop() {
    const child = this.child;
    if (!child) {
      this.setStatus('stopped');
      return;
    }
    this.stopping = true;
    this.setStatus('stopping');
    this.log(`Stopping backend pid=${child.pid}`);
    // Wait on the exit event: polling with kill(pid, 0) sees an unreaped zombie as alive.
    const exited = new Promise((resolve) => {
      if (child.exitCode !== null || child.signalCode !== null) resolve();
      else child.once('exit', resolve);
    });
    try { process.kill(-child.pid, 'SIGTERM'); } catch (_) { /* already gone */ }
    const timedOut = await Promise.race([exited.then(() => false), sleep(8000).then(() => true)]);
    if (timedOut) {
      try { process.kill(-child.pid, 'SIGKILL'); } catch (_) { /* already gone */ }
      await exited;
    }
    this.child = null;
    this.setStatus('stopped');
  }

  async restart() {
    await this.stop();
    await this.start();
  }
}

module.exports = {
  Backend,
  parseDotenv,
  resolveBind,
  isOwnedBackend,
  buildChildEnv,
};
