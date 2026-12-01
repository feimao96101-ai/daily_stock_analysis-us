'use strict';

const { contextBridge, ipcRenderer } = require('electron');

// Launcher controls for the local loading page and the local DSA web UI only.
// The main process also checks the sender URL before acting.
const { protocol, hostname } = window.location;
const isLocalPage = protocol === 'file:'
  || (protocol === 'http:' && (hostname === '127.0.0.1' || hostname === 'localhost'));

if (isLocalPage) {
  contextBridge.exposeInMainWorld('dsaLauncher', {
    restartBackend: () => ipcRenderer.send('launcher:restart'),
    openLog: () => ipcRenderer.send('launcher:open-log'),
  });
}
