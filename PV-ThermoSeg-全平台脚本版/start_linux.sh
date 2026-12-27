#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

# Auto-detect local venv or parent workspace venv; create lightweight venv on first run if absent
if [ -n "${PYTHON_BIN:-}" ] && [ -x "$PYTHON_BIN" ]; then
  PY="$PYTHON_BIN"
elif [ -x "$APP_DIR/.venv/bin/python" ]; then
  PY="$APP_DIR/.venv/bin/python"
elif [ -x "$APP_DIR/../.venv/bin/python" ]; then
  PY="$APP_DIR/../.venv/bin/python"
else
  echo "[首次启动] 正在创建本地轻量运行环境 (.venv)..."
  python3 -m venv "$APP_DIR/.venv"
  PY="$APP_DIR/.venv/bin/python"
  echo "[首次启动] 正在安装轻量运行组件（约 90MB，无需安装 PyTorch）..."
  "$PY" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple || true
  "$PY" -m pip install -r "$APP_DIR/requirements-lite.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple \
    || "$PY" -m pip install -r "$APP_DIR/requirements-lite.txt"
fi

exec "$PY" "$APP_DIR/pv_inspector_app.py" "$@"
