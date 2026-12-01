'use strict';

const fs = require('fs');
const path = require('path');
const { app, BrowserWindow, Menu, Tray, dialog, shell, nativeImage, ipcMain } = require('electron');
const { Backend } = require('./backend');

const APP_NAME = 'DSA';

// Repo location: DSA_REPO_DIR env > launcher-config.json written at build time > dev checkout.
function resolveRepoDir() {
  if (process.env.DSA_REPO_DIR) return path.resolve(process.env.DSA_REPO_DIR);
  try {
    const cfg = JSON.parse(fs.readFileSync(path.join(__dirname, 'launcher-config.json'), 'utf8'));
    if (cfg.repoDir) return cfg.repoDir;
  } catch (_) {
    // dev mode
  }
  return path.resolve(__dirname, '..', '..');
}

const STATUS_TEXT = {
  starting: '后端启动中…',
  running: '后端运行中',
  stopping: '后端停止中…',
  stopped: '后端已停止',
  crashed: '后端已退出',
  error: '后端启动失败',
};

let mainWindow = null;
let tray = null;
let backend = null;
let busy = false;
let quitting = false;
let lastError = '';

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', () => showWindow());
}

app.setName(APP_NAME);

function loadingUrl(message, isError = false) {
  const q = new URLSearchParams({ message, error: isError ? '1' : '0' });
  return `file://${path.join(__dirname, 'loading.html')}?${q.toString()}`;
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 900,
    minHeight: 600,
    title: APP_NAME,
    backgroundColor: '#0a0e17',
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      preload: path.join(__dirname, 'preload.js'),
    },
  });

  // External links go to the default browser; same-origin navigation stays in-app.
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (backend && url.startsWith(backend.url)) return { action: 'allow' };
    shell.openExternal(url);
    return { action: 'deny' };
  });

  // Closing the window hides it; the app keeps running in the menu bar.
  mainWindow.on('close', (event) => {
    if (!quitting) {
      event.preventDefault();
      mainWindow.hide();
    }
  });

  mainWindow.loadURL(loadingUrl(STATUS_TEXT.starting));
}

function showWindow() {
  if (!mainWindow) createWindow();
  if (mainWindow.isMinimized()) mainWindow.restore();
  mainWindow.show();
  mainWindow.focus();
}

function onStatus(status, detail) {
  if (status === 'crashed' && !busy && mainWindow) {
    lastError = `后端意外退出（${detail}），可用“重启后端”重新启动`;
    mainWindow.loadURL(loadingUrl(lastError, true));
  }
  refreshMenus();
}

async function confirmKill(proc, port) {
  const { response } = await dialog.showMessageBox({
    type: 'warning',
    buttons: ['结束该进程并继续', '取消'],
    defaultId: 0,
    cancelId: 1,
    message: `端口 ${port} 已被其他程序占用`,
    detail: `PID ${proc.pid}\n${proc.command || '(未知命令)'}\n\n它看起来不是本仓库的 DSA 后端。要结束它吗？`,
  });
  return response === 0;
}

async function startBackend() {
  if (busy) return;
  busy = true;
  lastError = '';
  refreshMenus();
  try {
    if (mainWindow) mainWindow.loadURL(loadingUrl(STATUS_TEXT.starting));
    await backend.start();
    if (mainWindow) mainWindow.loadURL(backend.url);
  } catch (err) {
    lastError = err.message || String(err);
    backend.setStatus('error', lastError);
    if (mainWindow) mainWindow.loadURL(loadingUrl(lastError, true));
  } finally {
    busy = false;
    refreshMenus();
  }
}

async function restartBackend() {
  if (busy) return;
  busy = true;
  lastError = '';
  refreshMenus();
  try {
    // Return to the page the user was on once the backend is back.
    const current = mainWindow ? mainWindow.webContents.getURL() : '';
    const returnUrl = current.startsWith(backend.url) ? current : backend.url;
    if (mainWindow) mainWindow.loadURL(loadingUrl('正在重启后端…'));
    await backend.restart();
    if (mainWindow) mainWindow.loadURL(returnUrl);
  } catch (err) {
    lastError = err.message || String(err);
    backend.setStatus('error', lastError);
    if (mainWindow) mainWindow.loadURL(loadingUrl(lastError, true));
  } finally {
    busy = false;
    refreshMenus();
  }
}

// Only the bundled loading page and the local backend's own pages may drive the launcher.
function isTrustedSender(event) {
  const url = (event.senderFrame && event.senderFrame.url) || '';
  const loadingPage = `file://${path.join(__dirname, 'loading.html')}`;
  return url.startsWith(loadingPage) || (backend && url.startsWith(backend.url));
}

function openLog() {
  if (!fs.existsSync(backend.logFile)) fs.writeFileSync(backend.logFile, '');
  // Console.app follows the file live.
  shell.openPath(backend.logFile);
}

function openLogFolder() {
  shell.openPath(path.dirname(backend.logFile));
}

function openBackendLogFolder() {
  shell.openPath(path.join(backend.repoDir, 'logs'));
}

function statusLine() {
  const text = STATUS_TEXT[backend.status] || backend.status;
  return backend.status === 'running' ? `${text}（${backend.url}）` : text;
}

function backendMenuItems() {
  return [
    { label: statusLine(), enabled: false },
    { type: 'separator' },
    { label: '重启后端', accelerator: 'CmdOrCtrl+Shift+R', enabled: !busy, click: restartBackend },
    { label: '查看日志', accelerator: 'CmdOrCtrl+Shift+L', click: openLog },
    { label: '打开启动器日志目录', click: openLogFolder },
    { label: '打开后端日志目录（logs/）', click: openBackendLogFolder },
    { type: 'separator' },
    {
      label: '在浏览器中打开',
      enabled: backend.status === 'running',
      click: () => shell.openExternal(backend.url),
    },
  ];
}

function refreshMenus() {
  if (!backend) return;
  const template = [
    { role: 'appMenu' },
    { role: 'editMenu' },
    {
      label: '视图',
      submenu: [
        { label: '刷新页面', accelerator: 'CmdOrCtrl+R', click: () => mainWindow && mainWindow.webContents.reload() },
        { role: 'toggleDevTools' },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
      ],
    },
    { label: '后端', submenu: backendMenuItems() },
    { role: 'windowMenu' },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));

  if (tray) {
    tray.setToolTip(`${APP_NAME} · ${statusLine()}`);
    tray.setContextMenu(Menu.buildFromTemplate([
      { label: '打开 DSA 窗口', click: showWindow },
      { type: 'separator' },
      ...backendMenuItems(),
      { type: 'separator' },
      { label: '退出 DSA（同时停止后端）', click: () => app.quit() },
    ]));
  }
}

function createTray() {
  const icon = nativeImage.createFromPath(path.join(__dirname, 'assets', 'trayTemplate.png'));
  icon.setTemplateImage(true);
  tray = new Tray(icon);
}

app.whenReady().then(() => {
  const logFile = path.join(app.getPath('logs'), 'backend.log');
  backend = new Backend({ repoDir: resolveRepoDir(), logFile, onStatus, confirmKill });
  ipcMain.on('launcher:restart', (event) => { if (isTrustedSender(event)) restartBackend(); });
  ipcMain.on('launcher:open-log', (event) => { if (isTrustedSender(event)) openLog(); });
  createWindow();
  createTray();
  refreshMenus();
  startBackend();
});

app.on('activate', showWindow);

// Keep running in the menu bar when the window is closed.
app.on('window-all-closed', () => {});

app.on('before-quit', (event) => {
  quitting = true;
  if (backend && backend.child) {
    event.preventDefault();
    backend.stop().finally(() => app.quit());
  }
});
