#!/usr/bin/env bash
# Build the validator-side MRV artifacts from the local commercial dataset and Restor OAM-TCD cache:
# georef sidecar -> TCD reference -> Meta CHM windows -> calibration -> catalog. Idempotent (CHM is cached).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY=.venv-mrv/bin/python
P=artifacts/mrv_private
$PY mrv_engine/georef/recover_chip_georef.py --out $P/georef_sidecar.json
$PY mrv_engine/reference/tcd_reference.py --sidecar $P/georef_sidecar.json --out-dir $P/tcd_ref
$PY mrv_engine/height/meta_chm.py --sidecar $P/georef_sidecar.json --cache-dir $P/chm --workers 16
$PY mrv_engine/evaluate_dataset.py
$PY mrv_engine/catalog.py
$PY mrv_engine/freeze_chips.py   # content-addressed chip store the service reads (validator exports rewrite batch_* dirs)
