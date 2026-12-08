#!/usr/bin/env python3
"""Independent reference labels for commercial chips (Restor OAM-TCD, CC-BY 4.0).

For each chip in the georef sidecar, extract from the matching TCD row:
  * a binary canopy mask (any labelled pixel in the TCD panoptic mask);
  * counts of individually delineated trees (category 2) and canopy regions
    (category 1, iscrowd groups).

These are expert annotations, not field measurements. They let us report the
subnet's crown cover / count agreement against an independent reference
instead of the constant 0.95 "confidence" stored on every object.
Output stays validator-side (artifacts/mrv_private): it is hidden reference data.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mrv_engine.georef.recover_chip_georef import DEFAULT_TCD_GLOB  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tcd-glob", default=DEFAULT_TCD_GLOB)
    args = ap.parse_args()

    sidecar = json.loads(Path(args.sidecar).read_text())
    want = {c["source"]["tcd_image_id"]: sha for sha, c in sidecar["chips"].items() if c["status"] == "matched"}
    out_dir = Path(args.out_dir)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    result = {}
    for path in sorted(glob.glob(args.tcd_glob)):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["image_id", "annotation", "coco_annotations"]):
            for row in batch.to_pylist():
                sha = want.get(row["image_id"])
                if not sha:
                    continue
                mask = np.asarray(Image.open(io.BytesIO(row["annotation"]["bytes"])).convert("RGB")).any(axis=2)
                Image.fromarray(mask.astype(np.uint8) * 255).convert("1").save(out_dir / "masks" / f"{sha}.png")
                coco = json.loads(row["coco_annotations"] or "[]")
                result[sha] = {
                    "tcd_image_id": row["image_id"],
                    "ref_cover_fraction": round(float(mask.mean()), 5),
                    "n_tree_instances": sum(1 for a in coco if a.get("category_id") == 2),
                    "n_canopy_regions": sum(1 for a in coco if a.get("category_id") == 1),
                    "labelled": bool(coco),
                }
    (out_dir / "tcd_reference.json").write_text(json.dumps(
        {"schema": "canopy.tcd_reference.v1", "source": "restor/tcd (CC-BY 4.0) expert annotations",
         "note": "Expert image annotation, not field-measured ground truth.", "chips": result}, indent=1))
    missing = set(want.values()) - set(result)
    print(json.dumps({"extracted": len(result), "missing": len(missing)}))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
