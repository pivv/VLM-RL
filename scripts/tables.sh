#!/usr/bin/env bash
# Local launcher. Repeated starts preserve running rooms.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
exec 9>runs/tables.lock
flock 9

healthy() {
    curl --max-time 2 -fsS "http://127.0.0.1:$1/api/status" >/dev/null 2>&1
}

start_table() {
    local game=$1 port=$2 log="runs/$1-server.log"
    if ! healthy "$port"; then
        nohup setsid bash "scripts/$game.sh" --port "$port" 9>&- </dev/null >>"$log" 2>&1 &
        local pid=$!
        for ((i=0;i<120;i++)); do
            if healthy "$port"; then break; fi
            if ! kill -0 "$pid" 2>/dev/null; then break; fi
            sleep .5
        done
    fi
    if ! healthy "$port"; then
        echo "$game did not start. Check $log" >&2
        return 1
    fi
    echo "$game  http://127.0.0.1:$port"
}

start_table mahjong 8765
start_table dalmuti 8770
