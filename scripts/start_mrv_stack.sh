#!/usr/bin/env bash
# Production stack for mrv.technonucleus.com's Project Developer workspace.
#
# The MRV service runs on this machine (GPU for relabels, SN498 wallets for live dispatch, local miners,
# R2 credentials). The website on the VPS reaches it through a reverse SSH tunnel bound to the VPS's
# loopback (127.0.0.1:8765 there -> 127.0.0.1:8765 here): nothing is exposed publicly and the validator
# hotkey never leaves this machine. Both processes are supervised and restart on exit.
#
#   scripts/start_mrv_stack.sh      # start (refuses if already running)
#   scripts/stop_mrv_stack.sh       # stop
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
mkdir -p logs
VPS="${MRV_VPS:-root@209.74.66.135}"
PORT="${MRV_PORT:-8765}"

if pgrep -f "canopy_mrv_(service|tunnel)" >/dev/null; then
  echo "MRV stack already running (scripts/stop_mrv_stack.sh first)." >&2
  exit 1
fi
.venv-mrv/bin/python mrv_engine/freeze_chips.py   # fails if any catalog chip lacks verified imagery

setsid bash -c "exec -a canopy_mrv_service bash -c '
while true; do
  echo \"[\$(date -u +%FT%TZ)] starting MRV service (firebase auth) on 127.0.0.1:$PORT\" >> logs/mrv_service.log
  MRV_AUTH_MODE=firebase MRV_PORT=$PORT bash scripts/start_mrv_service.sh >> logs/mrv_service.log 2>&1
  echo \"[\$(date -u +%FT%TZ)] MRV service exited (\$?); restarting in 5 s\" >> logs/mrv_service.log
  sleep 5
done'" </dev/null >/dev/null 2>&1 &

setsid bash -c "exec -a canopy_mrv_tunnel bash -c '
while true; do
  echo \"[\$(date -u +%FT%TZ)] opening reverse tunnel $VPS:127.0.0.1:$PORT -> 127.0.0.1:$PORT\" >> logs/mrv_tunnel.log
  ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 \
      -R 127.0.0.1:$PORT:127.0.0.1:$PORT $VPS >> logs/mrv_tunnel.log 2>&1
  echo \"[\$(date -u +%FT%TZ)] tunnel closed (\$?); reconnecting in 5 s\" >> logs/mrv_tunnel.log
  sleep 5
done'" </dev/null >/dev/null 2>&1 &
echo "MRV service and tunnel started; logs/mrv_service.log, logs/mrv_tunnel.log"
