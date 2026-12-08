#!/usr/bin/env bash
# Supervised reverse tunnel: VPS 127.0.0.1:PORT -> this machine 127.0.0.1:PORT (started by start_mrv_stack.sh).
#
# This machine's public IP switches between WAN links. When it does, the VPS keeps the dead SSH session,
# which still holds the forwarded port, and every reconnect fails with "remote port forwarding failed".
# So before each connect, any listener left on that VPS port is closed: our previous client has exited
# by then, so whatever still holds the port is a stale session of this tunnel.
VPS="$1"; PORT="$2"; LOG="$3"
while true; do
  echo "[$(date -u +%FT%TZ)] opening reverse tunnel $VPS:127.0.0.1:$PORT -> 127.0.0.1:$PORT" >> "$LOG"
  ssh -o BatchMode=yes -o ConnectTimeout=20 "$VPS" "fuser -k -n tcp $PORT >/dev/null 2>&1 && echo 'closed stale listener on VPS port $PORT' || true" >> "$LOG" 2>&1
  ssh -N -o BatchMode=yes -o ConnectTimeout=20 -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
      -R "127.0.0.1:$PORT:127.0.0.1:$PORT" "$VPS" >> "$LOG" 2>&1
  echo "[$(date -u +%FT%TZ)] tunnel closed ($?); reconnecting in 5 s" >> "$LOG"
  sleep 5
done
