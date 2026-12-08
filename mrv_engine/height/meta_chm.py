#!/usr/bin/env python3
"""Co-registered canopy height for each georeferenced chip.

Source: Meta / WRI global 1 m canopy height map ("alsgedi_global_v6_float"),
Tolan et al. 2024, Remote Sensing of Environment 300:113888, doi:10.1016/j.rse.2023.113888.
Reported accuracy on held-out aerial-lidar areas: MAE 2.8 m, mean error 0.6 m
(arXiv:2304.07213v3). Public bucket s3://dataforgood-fb-data (no credentials).

This is a *model product* derived from Maxar imagery (mostly 2018-2020), not
lidar measured at our acquisition date. We therefore record, per chip:
  * the CHM imagery acquisition date sampled from CHM_acquisition_date.tif;
  * the fraction of no-data pixels;
and the measurement step treats CHM error as spatially correlated.

Per chip we cache the CHM window (EPSG:3857 GeoTIFF) so the computation can be
re-run offline (provenance P5). The cache key is the chip content hash.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

BUCKET = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float"
TILES_URL = f"{BUCKET}/tiles.geojson"
DATE_URL = f"{BUCKET}/CHM_acquisition_date.tif"
PRODUCT = {
    "id": "meta_wri_global_chm_1m_v6",
    "reference": "Tolan et al. 2024, Remote Sensing of Environment 300:113888",
    "reported_mae_m": 2.8,
    "reported_mean_error_m": 0.6,
    "units": "m above ground (uint8, integer metres)",
    "native_crs": "EPSG:3857",
}
GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "3", "GDAL_HTTP_RETRY_DELAY": "2"}


def load_tile_index(path: Path) -> tuple[STRtree, list]:
    if not path.exists():
        import urllib.request
        urllib.request.urlretrieve(TILES_URL, path)
    feats = json.loads(path.read_text())["features"]
    geoms = [shape(f["geometry"]) for f in feats]
    return STRtree(geoms), [(g, f["properties"]["tile"]) for g, f in zip(geoms, feats)]


def fetch_chip(sha: str, chip: dict, tree: STRtree, tiles: list, cache: Path) -> dict:
    out_tif = cache / f"{sha}.tif"
    lon, lat = chip["centroid_lonlat"]
    cand = [tiles[i][1] for i in tree.query(Point(lon, lat)) if tiles[i][0].contains(Point(lon, lat))]
    if not cand:
        return {"status": "no_coverage", "reason": "no CHM tile contains chip centroid"}
    rec = {"tile": cand[0]}
    with rasterio.Env(**GDAL_ENV):
        if not out_tif.exists():
            with rasterio.open(f"/vsicurl/{BUCKET}/chm/{cand[0]}.tif") as ds:
                tf = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
                xs, ys = zip(*[tf.transform(*p) for p in chip["corners_lonlat_tl_tr_br_bl"]])
                # one-pixel pad so polygon edges are covered
                pad = ds.res[0]
                win = from_bounds(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad, ds.transform).round_offsets().round_lengths()
                arr = ds.read(1, window=win, boundless=True, fill_value=255)
                prof = ds.profile.copy()
                prof.update(width=arr.shape[1], height=arr.shape[0], transform=ds.window_transform(win),
                            driver="GTiff", compress="deflate", nodata=255, tiled=False)
                prof.pop("blockxsize", None); prof.pop("blockysize", None)
                with rasterio.open(out_tif, "w", **prof) as dst:
                    dst.write(arr, 1)
        with rasterio.open(out_tif) as src:
            a = src.read(1)
        valid = a != 255
        rec.update({
            "status": "ok" if valid.mean() > 0.5 else "mostly_nodata",
            "nodata_fraction": round(1 - float(valid.mean()), 4),
            "max_m": int(a[valid].max()) if valid.any() else None,
            "p95_m": float(np.percentile(a[valid], 95)) if valid.any() else None,
            "cover_gt2m": round(float((a[valid] > 2).mean()), 4) if valid.any() else None,
            "cover_gt5m": round(float((a[valid] > 5).mean()), 4) if valid.any() else None,
        })
        try:
            with rasterio.open(f"/vsicurl/{DATE_URL}") as ds:
                x, y = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(lon, lat)
                rec["chm_acquisition_raw"] = int(next(ds.sample([(x, y)]))[0])
                rec["chm_acquisition_dtype"] = ds.dtypes[0]
        except Exception as exc:  # recorded, never silently replaced
            rec["chm_acquisition_raw"] = None
            rec["chm_acquisition_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tree, tiles = load_tile_index(cache / "tiles.geojson")
    chips = {k: v for k, v in json.loads(Path(args.sidecar).read_text())["chips"].items() if v["status"] == "matched"}
    if args.limit:
        chips = dict(list(chips.items())[: args.limit])
    index_path = cache / "chm_index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    todo = {k: v for k, v in chips.items() if index.get(k, {}).get("status") not in ("ok", "mostly_nodata", "no_coverage")}
    print(f"{len(todo)} chips to fetch ({len(chips) - len(todo)} cached)", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(fetch_chip, k, v, tree, tiles, cache): k for k, v in todo.items()}
        for n, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            try:
                index[k] = fut.result()
            except Exception as exc:
                index[k] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]}
            if n % 20 == 0:
                index_path.write_text(json.dumps(index, indent=1))
                print(f"  {n}/{len(todo)}", file=sys.stderr, flush=True)
    index_path.write_text(json.dumps(index, indent=1))
    (cache / "chm_product.json").write_text(json.dumps(PRODUCT, indent=1))
    from collections import Counter
    print(json.dumps(Counter(v["status"] for v in index.values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())


_INDEX: dict = {}


def fetch_chm_window(rec: dict, cache: Path) -> dict:
    """CHM window for one georeferenced chip (used for chips acquired after the catalog build)."""
    key = str(cache)
    if key not in _INDEX:
        _INDEX[key] = load_tile_index(cache / "tiles.geojson")
    tree, tiles = _INDEX[key]
    return fetch_chip(rec["content_sha256"], rec, tree, tiles, cache)
