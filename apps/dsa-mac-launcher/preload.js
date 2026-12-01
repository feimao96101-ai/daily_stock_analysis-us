'use strict';

const { contextBridge, ipcRenderer } = require('electron');

// Only the local loading/error page gets launcher controls, not the DSA web UI.
if (window.location.protocol === 'file:') {
  contextBridge.exposeInMainWorld('launcher', {
    restartBackend: () => ipcRenderer.send('launcher:restart'),
    openLog: () => ipcRenderer.send('launcher:open-log'),
  });
}
