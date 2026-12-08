#!/usr/bin/env bash
# Stop the MRV service + VPS tunnel started by scripts/start_mrv_stack.sh.
pkill -f "canopy_mrv_(service|tunnel)" || true
pkill -f "uvicorn mrv_engine.service.app:app" || true
pkill -f "ssh -N .* -R 127.0.0.1:${MRV_PORT:-8765}:127.0.0.1:${MRV_PORT:-8765}" || true
echo "MRV stack stopped."
