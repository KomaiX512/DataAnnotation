#!/usr/bin/env python3
"""Independent rerun of a job revision (spec P5).

Re-derives every chip measurement from the frozen inputs recorded in the revision's
input manifest (frozen subnet/reference-miner record, CHM window, georef sidecar,
calibration), then compares with the stored chip results. It reports:
  * integrity: artifact hashes + Merkle root of the evidence pack;
  * input drift: any frozen input whose current hash differs from the recorded one;
  * output differences: chip results that do not reproduce exactly.
Exit status 0 only if everything matches.

  .venv-mrv/bin/python -m mrv_engine.service.rerun --job job_xxx --revision 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from mrv_engine.science.measure import ChipInputs, SharedShocks, measure_chip
from mrv_engine.service.evidence import canonical_json, sha256_file, verify_pack
from mrv_engine.service.runner import Context


def rerun(job_id: str, revision: int, ctx: Context) -> dict:
    pack = ctx.jobs_dir / job_id / f"rev_{revision:03d}"
    report = {"job_id": job_id, "revision": revision, "integrity": verify_pack(pack), "input_drift": [], "output_diffs": []}
    spec = json.loads((pack / "job_spec.json").read_text())
    inputs = json.loads((pack / "input_manifest.json").read_text())["chips"]
    stored = json.loads((pack / "chip_results.json").read_text())
    calib_sha = sha256_file(ctx.private / "calibration.json")
    for chip in inputs:
        ref, sha, inp = chip["chip_ref"], chip["chip_sha256"], chip.get("inputs") or {}
        rec_path = ctx.jobs_dir / job_id / "records" / f"{chip['provenance']['record_sha256']}.json"
        chm = ctx.private / "chm" / f"{sha}.tif"
        for name, path, want in (("record", rec_path, inp.get("record_sha256")), ("chm", chm, inp.get("chm_sha256"))):
            got = sha256_file(path) if path.exists() else None
            if got != want:
                report["input_drift"].append({"chip_ref": ref, "input": name, "recorded": want, "current": got})
        if inp.get("calibration_sha256") != calib_sha:
            report["input_drift"].append({"chip_ref": ref, "input": "calibration", "recorded": inp.get("calibration_sha256"), "current": calib_sha})
        if any(d["chip_ref"] == ref for d in report["input_drift"]):
            continue
        res = measure_chip(ChipInputs(sha, ctx.georef[sha], json.loads(rec_path.read_text()), chm if chm.exists() else None,
                                      ctx.reference.get(sha), ctx.private / "tcd_ref/masks" / f"{sha}.png",
                                      declared_group=spec.get("declared_functional_group"), conifer_share=spec.get("conifer_share"),
                                      group_source=spec.get("functional_group_source"),
                                      aoi_lonlat=spec["aoi"]["coordinates"][0]),
                           ctx.crown_area_log_sd, seed=0, shocks=SharedShocks.for_seed(job_id), return_draws=True)
        res.pop("_draws_agb_t", None)
        mine = {k: res[k] for k in ("activity_data", "confidence", "measurement", "location")}
        if canonical_json(json.loads(canonical_json(mine))) != canonical_json(stored[ref]):
            diff_keys = [k for k in mine if canonical_json(json.loads(canonical_json(mine[k]))) != canonical_json(stored[ref][k])]
            report["output_diffs"].append({"chip_ref": ref, "sections": diff_keys})
    report["reproduced"] = report["integrity"]["ok"] and not report["input_drift"] and not report["output_diffs"]
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--revision", type=int, required=True)
    args = ap.parse_args()
    ctx = Context.from_env(); ctx.load()
    rep = rerun(args.job, args.revision, ctx)
    print(json.dumps(rep, indent=1))
    return 0 if rep["reproduced"] else 1


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
