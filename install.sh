#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

if command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
elif command -v python >/dev/null 2>&1; then
    PYTHON=python
else
    echo "[错误] 未找到 Python 3.11-3.12，请先安装 Python。" >&2
    exit 1
fi

exec "$PYTHON" tools/install_environment.py "$@"
