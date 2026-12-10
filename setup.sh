#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/runtime.sh"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), "Python >= 3.10 is required"'
# Probe direct access before installing; never inherit a VPN/Clash proxy.
curl --noproxy '*' --fail --silent --show-error --head --connect-timeout 10 --max-time 30 \
  https://pypi.org/simple/ >/dev/null
"$PYTHON_BIN" -m pip install --index-url https://pypi.org/simple -r requirements.txt
"$PYTHON_BIN" -m pip check
