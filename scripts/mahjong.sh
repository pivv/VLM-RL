#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x web/mahjong/node_modules/.bin/esbuild ]]; then
    npm --prefix web/mahjong ci
fi
npm --prefix web/mahjong run build
python_bin=.venv/bin/python
if [[ -x .venv-cuda/bin/python ]]; then python_bin=.venv-cuda/bin/python; fi
exec "$python_bin" -m play.mahjong.server "$@"
