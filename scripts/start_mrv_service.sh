#!/usr/bin/env bash
# Start the Canopy MRV customer API (mrv_engine/service/app.py) on loopback.
# The Next.js dashboard proxies /api/mrv/* to it (MRV_SERVICE_URL, default http://127.0.0.1:8765).
#   MRV_AUTH_MODE=firebase (default) verifies Firebase ID tokens for project FIREBASE_PROJECT_ID.
#   MRV_AUTH_MODE=insecure_dev additionally accepts "dev:<uid>" tokens from loopback (local tests only).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
: "${MRV_PORT:=8765}"
for f in georef_sidecar.json calibration.json catalog_public.json chm/chm_index.json tcd_ref/tcd_reference.json; do
  [ -f "artifacts/mrv_private/$f" ] || { echo "missing artifacts/mrv_private/$f - run scripts/build_mrv_artifacts.sh first" >&2; exit 1; }
done
# --timeout-keep-alive 75: the website's Node fetch reuses idle connections for up to 4 s. With uvicorn's default
# of 5 s, a reverse-SSH-tunnel stall of ~1 s let Node send a request on a connection uvicorn had already closed
# ("fetch failed: other side closed" -> "MRV service is unreachable" on 2026-12-09). The server must always
# outlive the client's idle window; 75 s leaves a wide margin. Reproduced and verified with a laggy relay.
exec .venv-mrv/bin/uvicorn mrv_engine.service.app:app --host 127.0.0.1 --port "$MRV_PORT" --workers 1 --timeout-keep-alive 75
