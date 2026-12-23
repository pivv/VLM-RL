#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=.venv/bin/python
if [[ -x .venv-cuda/bin/python ]]; then python_bin=.venv-cuda/bin/python; fi
args=()
if [[ -f runs/dalmuti-web.pt ]]; then args=(--model runs/dalmuti-web.pt); fi
exec "$python_bin" -m play.dalmuti_server "${args[@]}" "$@"
