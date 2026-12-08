#!/usr/bin/env python3
"""G1 georeferencing sidecar: recover the source location of commercial chips.

Commercial chips were exported as ``sha256(jpeg_bytes).jpg`` with no spatial
metadata. They were derived from the Restor OAM-TCD dataset (CC-BY 4.0), whose
parquet rows carry ``crs`` and ``bounds`` for every 2048x2048 tile.

Matching method (content, not filenames):
  * every candidate image (TCD row and commercial chip) is reduced to a 32x32
    grayscale thumbnail, mean-centred and L2-normalised;
  * a chip is matched to the TCD row with the highest cosine similarity;
  * the match is accepted only if similarity >= ACCEPT_SIM **and** the margin
    over the second-best row >= ACCEPT_MARGIN. Otherwise the chip is recorded
    as ``unmatched`` -- no location is invented.

Location is derived from ``bounds`` reprojected from the row's ``crs``. The
dataset's ``lat``/``lon`` columns are NOT used: for some rows they are swapped
(e.g. a "Scandinavian and Russian taiga" tile has lat=25.2, lon=60.3 while its
EPSG:3395 bounds place it at 60.3N 25.2E). We record that discrepancy per chip.

Output: a protected validator-side sidecar (JSON), never sent to miners.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from pyproj import Transformer

THUMB = 32
ACCEPT_SIM = 0.98
ACCEPT_MARGIN = 0.02
DEFAULT_TCD_GLOB = str(
    Path.home() / ".cache/huggingface/hub/datasets--restor--tcd/snapshots/*/data/*.parquet"
)


def thumb_vector(img_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(img_bytes)).convert("L")
    im.draft("L", (THUMB * 8, THUMB * 8))  # fast JPEG downscale where supported
    v = np.asarray(im.resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float64).ravel()
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def footprint_wgs84(crs: str, bounds: list[float]) -> dict:
    minx, miny, maxx, maxy = (float(b) for b in bounds)
    tf = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    corners = [(minx, maxy), (maxx, maxy), (maxx, miny), (minx, miny)]  # TL, TR, BR, BL
    ll = [tf.transform(x, y) for x, y in corners]
    cx, cy = tf.transform((minx + maxx) / 2, (miny + maxy) / 2)
    return {"corners_lonlat_tl_tr_br_bl": [[round(a, 7), round(b, 7)] for a, b in ll],
            "centroid_lonlat": [round(cx, 7), round(cy, 7)]}


def ground_sample_distance_m(crs: str, bounds: list[float], width: int, height: int) -> float:
    """True ground metres per pixel. EPSG:3395/3857 units are inflated by 1/cos(lat)."""
    minx, miny, maxx, maxy = (float(b) for b in bounds)
    tf = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    _, lat = tf.transform((minx + maxx) / 2, (miny + maxy) / 2)
    gsd_proj = (maxx - minx) / width
    if crs.upper() in ("EPSG:3395", "EPSG:3857"):
        return gsd_proj * float(np.cos(np.radians(lat)))
    return gsd_proj


def index_tcd(parquet_glob: str) -> tuple[np.ndarray, list[dict]]:
    vecs, meta = [], []
    for path in sorted(glob.glob(parquet_glob)):
        pf = pq.ParquetFile(path)
        cols = ["image_id", "image", "width", "height", "oam_id", "license", "crs", "bounds",
                "biome", "biome_name", "lat", "lon", "meta", "validation_fold"]
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            for row in batch.to_pylist():
                img = (row.get("image") or {}).get("bytes")
                if not img or not row.get("crs") or row.get("bounds") is None:
                    continue
                vecs.append(thumb_vector(img))
                row.pop("image")
                row["parquet"] = Path(path).name
                meta.append(row)
        print(f"  indexed {path.split('/')[-1]} -> {len(meta)} rows", file=sys.stderr)
    return np.vstack(vecs), meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=str(Path(__file__).resolve().parents[2] / "artifacts/commercial_dataset/climate_mrv"))
    ap.add_argument("--tcd-glob", default=DEFAULT_TCD_GLOB)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print("Indexing TCD source rows...", file=sys.stderr)
    tcd_vecs, tcd_meta = index_tcd(args.tcd_glob)

    chips = sorted(Path(args.dataset_root).glob("batch_*/images/*.jpg"))
    print(f"Matching {len(chips)} commercial chips...", file=sys.stderr)
    records, stats = {}, {"matched": 0, "unmatched": 0, "latlon_columns_swapped": 0}
    for chip in chips:
        data = chip.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        sims = tcd_vecs @ thumb_vector(data)
        order = np.argsort(sims)[::-1]
        best, second = float(sims[order[0]]), float(sims[order[1]])
        rec = {"batch_id": chip.parent.parent.name, "image_file": chip.name,
               "content_sha256": sha, "sha256_matches_filename": sha == chip.stem,
               "match": {"method": f"cosine_{THUMB}px_gray", "similarity": round(best, 5),
                         "margin_over_second": round(best - second, 5)}}
        if best < ACCEPT_SIM or (best - second) < ACCEPT_MARGIN:
            rec["status"] = "unmatched"
            stats["unmatched"] += 1
        else:
            m = tcd_meta[int(order[0])]
            fp = footprint_wgs84(m["crs"], m["bounds"])
            clon, clat = fp["centroid_lonlat"]
            # Do the dataset lat/lon columns agree with bounds, or are they swapped?
            d_direct = abs(m["lat"] - clat) + abs(m["lon"] - clon)
            d_swapped = abs(m["lat"] - clon) + abs(m["lon"] - clat)
            col_state = "consistent" if d_direct < 0.05 else ("swapped" if d_swapped < 0.05 else "inconsistent")
            stats["latlon_columns_swapped"] += col_state == "swapped"
            rec.update({
                "status": "matched",
                "source": {"dataset": "restor/tcd", "license": m["license"], "tcd_image_id": m["image_id"],
                           "oam_id": m["oam_id"], "oam_meta_url": m["meta"], "parquet": m["parquet"],
                           "validation_fold": m["validation_fold"]},
                "crs": m["crs"], "bounds": [float(b) for b in m["bounds"]],
                "width": m["width"], "height": m["height"],
                "gsd_m": round(ground_sample_distance_m(m["crs"], m["bounds"], m["width"], m["height"]), 4),
                "biome_id": m["biome"], "biome_name": m["biome_name"] or None,
                "dataset_latlon_columns": col_state,
                **fp,
            })
            stats["matched"] += 1
        records[sha] = rec

    out = {"schema": "canopy.georef_sidecar.v1", "generated_at": datetime.now(timezone.utc).isoformat(),
           "access": "validator-side only; never expose to miners",
           "accept_rule": {"min_similarity": ACCEPT_SIM, "min_margin": ACCEPT_MARGIN},
           "tcd_rows_indexed": len(tcd_meta), "stats": stats, "chips": records}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(stats), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
