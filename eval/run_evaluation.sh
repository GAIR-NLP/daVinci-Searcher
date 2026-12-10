#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../scripts/runtime.sh"
exec "$PYTHON_BIN" -m scripts.launch evaluation "$@"
