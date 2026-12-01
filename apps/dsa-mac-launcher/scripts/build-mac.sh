#!/usr/bin/env bash
# Build DSA.app (personal launcher, reuses <repo>/.venv; Python is not bundled).
# Usage: bash scripts/build-mac.sh [--install]   (--install copies to /Applications)
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO_DIR="$(cd "$APP_DIR/../.." && pwd)"
cd "$APP_DIR"

[ -x "$REPO_DIR/.venv/bin/python" ] || { echo "missing $REPO_DIR/.venv/bin/python" >&2; exit 1; }

# Bake the repo location into the app so it works when launched from /Applications.
printf '{\n  "repoDir": "%s"\n}\n' "$REPO_DIR" > launcher-config.json

# App icon from the repo's existing iconset.
mkdir -p build
ICONSET_SRC="$REPO_DIR/docs/assets/dsa_vi/darklogo.iconset"
TMP_ICONSET="$(mktemp -d)/icon.iconset"
cp -R "$ICONSET_SRC" "$TMP_ICONSET"
iconutil -c icns "$TMP_ICONSET" -o build/icon.icns

[ -d node_modules ] || npm install --no-audit --no-fund
npx electron-builder --mac dir --config.mac.identity=null

APP_PATH="$(ls -d dist/mac*/DSA.app | head -1)"
# Ad-hoc sign so Gatekeeper on Apple Silicon accepts the modified bundle.
codesign --force --deep --sign - "$APP_PATH"
echo "Built: $APP_DIR/$APP_PATH"

if [ "${1:-}" = "--install" ]; then
  if pgrep -f "/Applications/DSA.app/Contents/MacOS/DSA" >/dev/null; then
    echo "DSA.app is running; quit it first (menu bar icon -> 退出)" >&2
    exit 1
  fi
  rm -rf /Applications/DSA.app
  cp -R "$APP_PATH" /Applications/DSA.app
  echo "Installed: /Applications/DSA.app"
fi
