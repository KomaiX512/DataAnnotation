#!/usr/bin/env bash
# Supervised reverse tunnel: VPS 127.0.0.1:PORT -> this machine 127.0.0.1:PORT (started by start_mrv_stack.sh).
#
# This machine's public IP switches between WAN links. When it does, the VPS keeps the dead SSH session,
# which still holds the forwarded port, and every reconnect fails with "remote port forwarding failed".
# So before each connect, any listener left on that VPS port is closed: our previous client has exited
# by then, so whatever still holds the port is a stale session of this tunnel.
#
# Watchdog: ServerAlive only proves the SSH session answers, not that forwarded requests reach the service.
# Every 30 s the watchdog asks the VPS to fetch /v1/health through the tunnel port; after 3 failures in a
# row it ends the SSH client, and the loop below reconnects. Every probe failure is logged with its reason.
VPS="$1"; PORT="$2"; LOG="$3"
ts() { date -u +%FT%TZ; }

watchdog() {
  local fails=0 out
  sleep 60
  while true; do
    out=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$VPS" \
          "curl -s -o /dev/null -m 10 -w '%{http_code}' http://127.0.0.1:$PORT/v1/health" 2>&1)
    if [ "$out" = "200" ]; then
      [ "$fails" -gt 0 ] && echo "[$(ts)] watchdog: tunnel healthy again after $fails failed probe(s)" >> "$LOG"
      fails=0
    else
      fails=$((fails + 1))
      echo "[$(ts)] watchdog: probe through VPS port $PORT failed ($fails/3): ${out:-no response}" >> "$LOG"
      if [ "$fails" -ge 3 ]; then
        echo "[$(ts)] watchdog: recycling the tunnel" >> "$LOG"
        pkill -f -- "-R 127.0.0.1:$PORT:127.0.0.1:$PORT" || true
        fails=0; sleep 30
      fi
    fi
    sleep 30
  done
}
watchdog &
trap 'kill $! 2>/dev/null' EXIT

while true; do
  echo "[$(ts)] opening reverse tunnel $VPS:127.0.0.1:$PORT -> 127.0.0.1:$PORT" >> "$LOG"
  ssh -o BatchMode=yes -o ConnectTimeout=20 "$VPS" "fuser -k -n tcp $PORT >/dev/null 2>&1 && echo 'closed stale listener on VPS port $PORT' || true" >> "$LOG" 2>&1
  ssh -N -o BatchMode=yes -o ConnectTimeout=20 -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
      -o TCPKeepAlive=yes -R "127.0.0.1:$PORT:127.0.0.1:$PORT" "$VPS" >> "$LOG" 2>&1
  echo "[$(ts)] tunnel closed ($?); reconnecting in 5 s" >> "$LOG"
  sleep 5
done
