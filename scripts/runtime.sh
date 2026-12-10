#!/usr/bin/env bash
# Source this helper from public shell entrypoints.
set -euo pipefail
DAVINCI_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$DAVINCI_ROOT"
# Python's dotenv loader reads .env without overriding explicit shell variables.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
unset all_proxy ALL_PROXY ftp_proxy FTP_PROXY no_proxy NO_PROXY
export PYTHONUNBUFFERED=1
export PYTHON_BIN=${PYTHON_BIN:-python}
