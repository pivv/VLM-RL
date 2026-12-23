#!/usr/bin/env bash
# Keep this launcher in the foreground for the lifetime of a temporary share.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
share_dir="$PWD/runs/table-share"
links="$share_dir/links.json"
mkdir -p "$share_dir/home"
case "${1:-start}" in
  status)
    if [[ ! -s "$links" ]]; then echo 'No links saved.'; exit 1; fi
    cat "$links"
    exit ;;
  stop)
    # The local gateway watches this private, generated file.
    .venv/bin/python -c 'from pathlib import Path; Path("runs/table-share/links.json").unlink(missing_ok=True)'
    echo 'External game links revoked.'
    exit ;;
  start) ;;
  *) echo 'Usage: bash scripts/share_tables.sh [start|status|stop]' >&2; exit 2 ;;
esac
if [[ -s "$links" ]]; then
    echo 'Share links already exist. Use stop before replacing them.'
    cat "$links"
    exit
fi
exec 8>"$share_dir/share.lock"
flock -n 8 || { echo 'A share is starting or stopping.' >&2; exit 1; }
bin="$share_dir/cloudflared"
if [[ ! -x "$bin" ]]; then
    bin=$(command -v cloudflared) || { echo 'Install cloudflared first.' >&2; exit 1; }
fi
bash scripts/tables.sh 8>&-
.venv/bin/python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",18765))'
log="$share_dir/quick.log"
HOME="$share_dir/home" "$bin" tunnel --no-autoupdate --protocol http2 --edge-ip-version 4 \
    --url http://127.0.0.1:18765 >"$log" 2>&1 &
tunnel=$!
gateway=''
cleanup() {
    if [[ -n "$gateway" ]]; then kill "$gateway" 2>/dev/null || true; fi
    kill "$tunnel" 2>/dev/null || true
    .venv/bin/python -c 'from pathlib import Path; Path("runs/table-share/links.json").unlink(missing_ok=True)'
}
trap cleanup EXIT
trap 'exit 0' TERM INT
for ((i=0; i<90; i++)); do
    kill -0 "$tunnel" 2>/dev/null || break
    if grep -q 'Registered tunnel connection' "$log"; then
        origin=$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$log" | head -1)
        .venv/bin/python -m play.share "$origin" &
        gateway=$!
        for ((j=0; j<50; j++)); do
            if [[ -s "$links" ]]; then
                cat "$links"
                wait -n "$gateway" "$tunnel"
                exit
            fi
            kill -0 "$gateway" 2>/dev/null || break
            sleep .1
        done
        break
    fi
    sleep .5
done
echo "Share did not start. Check $log" >&2
exit 1
