"""Acquire high-resolution chips for an arbitrary AOI from Google Earth Engine.

Grid: the AOI's UTM zone, cells of CHIP_M = 204.8 m aligned to multiples of CHIP_M. Fixed alignment means
overlapping contracts hit the same cells, so a cell is downloaded once and reused (content-addressed
chip store + registry) - that is the main cost control, together with MAX_ACQUIRE_CHIPS per job.

Per cell: mosaic of the source collection (most recent image on top) at the source's native GSD via
``ee.data.computePixels``, then bicubic upsampling to the 0.1 m / 2048 px grid the SN498 miner model was
trained on (the "upsampled" setting measured in research/resolution_sensitivity.py). Cells with more than
MAX_NODATA_FRACTION of empty pixels (outside the source's real footprint) are skipped and reported.

Nothing here falls back to other data: an unavailable source, a permission error or an empty cell is
raised or reported as such.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np
from PIL import Image
from pyproj import CRS, Transformer
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform as shp_transform

from mrv_engine.imagery.sources import CHIP_M, CHIP_PX, SOURCE_BY_ID, TARGET_GSD_M, candidates_for_bbox

MAX_ACQUIRE_CHIPS = int(os.getenv("MRV_MAX_ACQUIRE_CHIPS", "24"))   # ~100 ha of 0.1 m imagery per job
MIN_CELL_OVERLAP = 0.02
MAX_NODATA_FRACTION = 0.2
JPEG_QUALITY = 92


class ImageryError(RuntimeError):
    pass


def utm_crs(lon: float, lat: float) -> str:
    zone = int(math.floor((lon + 180) / 6)) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


@dataclass(frozen=True)
class Cell:
    crs: str
    x0: float
    y0: float

    @property
    def key(self) -> str:
        return f"{self.crs}|{self.x0:.1f}|{self.y0:.1f}"

    def box(self) -> Polygon:
        return box(self.x0, self.y0, self.x0 + CHIP_M, self.y0 + CHIP_M)


def plan_cells(aoi_lonlat: Polygon) -> tuple[str, list[tuple[Cell, float]]]:
    """Grid cells covering the AOI with the fraction of each cell inside it (>= MIN_CELL_OVERLAP)."""
    c = aoi_lonlat.centroid
    crs = utm_crs(c.x, c.y)
    fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    a = shp_transform(fwd, aoi_lonlat)
    minx, miny, maxx, maxy = a.bounds
    out = []
    for i in range(int(math.floor(minx / CHIP_M)), int(math.ceil(maxx / CHIP_M))):
        for j in range(int(math.floor(miny / CHIP_M)), int(math.ceil(maxy / CHIP_M))):
            cell = Cell(crs, i * CHIP_M, j * CHIP_M)
            frac = cell.box().intersection(a).area / (CHIP_M * CHIP_M)
            if frac >= MIN_CELL_OVERLAP:
                out.append((cell, round(frac, 4)))
    out.sort(key=lambda t: (-t[1], t[0].y0, t[0].x0))
    return crs, out


class Provider(Protocol):
    def available(self, aoi_lonlat: Polygon, candidates: list[dict]) -> dict: ...
    def fetch(self, source: dict, cell: Cell) -> tuple[np.ndarray, list[str]]: ...


class EarthEngineProvider:
    """Thin wrapper over the Earth Engine Python API (service-account auth)."""

    def __init__(self, key_file: str, project: str):
        self.key_file, self.project = key_file, project
        self._ok = False
        self._lock = threading.Lock()

    def _init(self):
        with self._lock:
            if self._ok:
                return
            import ee
            if not self.key_file or not Path(self.key_file).exists():
                raise ImageryError("Earth Engine key file is not configured (MRV_GEE_KEY_FILE).")
            email = json.loads(Path(self.key_file).read_text())["client_email"]
            try:
                ee.Initialize(ee.ServiceAccountCredentials(email, self.key_file), project=self.project)
                ee.Number(1).getInfo()
            except Exception as exc:
                raise ImageryError(f"Earth Engine refused the service account: {str(exc)[:300]}") from exc
            self._ok = True

    def available(self, aoi_lonlat: Polygon, candidates: list[dict]) -> dict:
        self._init()
        import ee
        g = ee.Geometry(aoi_lonlat.__geo_interface__)
        q = {}
        for s in candidates:
            if s["kind"] == "image":
                img = ee.Image(s["id"])
                q[s["id"]] = ee.Dictionary({"n": ee.Algorithms.If(img.geometry().intersects(g, 1), 1, 0),
                                            "dates": ee.List([img.get("system:time_start")])})
            else:
                coll = _fine_enough(ee.ImageCollection(s["id"]).filterBounds(g), s["gsd_m"])
                q[s["id"]] = ee.Dictionary({"n": coll.size(),
                                            "dates": coll.limit(20, "system:time_start", False).aggregate_array("system:time_start")})
        eco = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").filterBounds(g.centroid(1)).first()
        q["_eco"] = ee.Algorithms.If(eco, ee.Feature(eco).toDictionary(["ECO_NAME", "BIOME_NUM", "BIOME_NAME"]), None)
        # country of the AOI centre (US State Dept. LSIB boundaries), so "not covered" can name the country
        ctry = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filterBounds(g.centroid(1)).first()
        q["_country"] = ee.Algorithms.If(ctry, ee.Feature(ctry).get("country_na"), None)
        res = ee.Dictionary(q).getInfo()
        out = []
        for s in candidates:
            r = res[s["id"]]
            if r["n"]:
                ds = sorted(time.strftime("%Y-%m-%d", time.gmtime(t / 1000)) for t in r["dates"] if t)
                out.append({**{k: s[k] for k in ("id", "label", "country", "gsd_m", "license", "attribution")},
                            "images": r["n"], "latest": ds[-1] if ds else None, "earliest_listed": ds[0] if ds else None})
        e = res.get("_eco") or {}
        return {"sources": out, "ecoregion": e.get("ECO_NAME"), "country": res.get("_country"),
                "biome_id": int(e["BIOME_NUM"]) if e.get("BIOME_NUM") is not None else None, "biome_name": e.get("BIOME_NAME")}

    def fetch(self, source: dict, cell: Cell) -> tuple[np.ndarray, list[str]]:
        self._init()
        import ee
        rect = ee.Geometry.Rectangle([cell.x0, cell.y0, cell.x0 + CHIP_M, cell.y0 + CHIP_M], ee.Projection(cell.crs), False, True)  # planar rectangles must be even/odd
        if source["kind"] == "image":
            img = ee.Image(source["id"])
            dates = ee.List([img.get("system:time_start")])
        else:
            coll = _fine_enough(ee.ImageCollection(source["id"]).filterBounds(rect), source["gsd_m"])
            # one survey: the newest acquisition and anything flown within a year before it (adjacent tiles of
            # the same campaign). Older, often coarser, campaigns never fill gaps; gaps count as nodata instead.
            latest = ee.Date(coll.aggregate_max("system:time_start"))
            coll = coll.filterDate(latest.advance(-1, "year"), latest.advance(1, "day"))
            img = coll.sort("system:time_start").mosaic()   # most recent on top
            dates = coll.aggregate_array("system:time_start")
        dl = dates.getInfo() if source["kind"] != "image" else None
        req_gsd = max(source["gsd_m"], TARGET_GSD_M)
        px = int(round(CHIP_M / req_gsd))
        scale = CHIP_M / px
        if dl is not None and not dl:   # no image at the claimed resolution over this cell: all nodata
            return np.zeros((px, px, 3), np.uint8), []
        img = img.select(source["bands"])
        if source["gsd_m"] < TARGET_GSD_M:
            img = img.resample("bilinear")
        raw = ee.data.computePixels({
            "expression": img, "fileFormat": "NUMPY_NDARRAY",
            "grid": {"dimensions": {"width": px, "height": px}, "crsCode": cell.crs,
                     "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": cell.x0,
                                         "shearY": 0, "scaleY": -scale, "translateY": cell.y0 + CHIP_M}}})
        arr = np.stack([raw[b] for b in source["bands"]], axis=-1)
        ds = sorted({time.strftime("%Y-%m-%d", time.gmtime(t / 1000)) for t in (dl if dl is not None else dates.getInfo()) if t})
        return arr, ds


def _fine_enough(coll, gsd_m: float):
    """Keep only images whose own pixel size is at most the source's stated GSD (+10 %). NAIP, for example,
    mixes 1 m (pre-2016 in most states) and 0.6 m acquisitions in one collection."""
    import ee
    coll = coll.map(lambda i: i.set("_gsd", i.select(0).projection().nominalScale()))
    return coll.filter(ee.Filter.lte("_gsd", gsd_m * 1.1))


def provider_from_env() -> Optional[EarthEngineProvider]:
    kf = os.getenv("MRV_GEE_KEY_FILE", "")
    proj = os.getenv("MRV_GEE_PROJECT", "")
    return EarthEngineProvider(kf, proj) if kf and proj else None


class Registry:
    """Acquired chips: chip_ref -> georef-style record. JSON file, written atomically."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.chips: dict = json.loads(path.read_text())["chips"] if path.exists() else {}

    def put(self, ref: str, rec: dict) -> None:
        with self._lock:
            self.chips[ref] = rec
            tmp = self.path.with_suffix(".tmp")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"schema": "canopy.acquired.v1", "chips": self.chips}, indent=1))
            tmp.replace(self.path)


def chip_ref_for(source_id: str, cell: Cell) -> str:
    return "a_" + hashlib.sha256(f"{source_id}|{cell.key}".encode()).hexdigest()[:14]


def to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float64)
    hi = float(np.nanmax(a)) if a.size else 0
    if hi <= 255:
        return np.clip(a, 0, 255).astype(np.uint8)
    raise ImageryError(f"unexpected pixel range (max {hi:.0f}) for an RGB orthophoto; refusing to rescale silently")


class Acquirer:
    def __init__(self, provider: Provider, chips_dir: Path, registry: Registry):
        self.provider, self.chips_dir, self.registry = provider, chips_dir, registry

    def acquire(self, aoi_lonlat: Polygon, source_id: str, eco: dict, on_event: Callable[[str, str, dict], None]) -> dict:
        source = SOURCE_BY_ID.get(source_id)
        if not source:
            raise ImageryError(f"unknown imagery source {source_id!r}")
        crs, cells = plan_cells(aoi_lonlat)
        if not cells:
            raise ImageryError("the area is too small to hold a single imagery chip")
        if len(cells) > MAX_ACQUIRE_CHIPS:
            raise ImageryError(f"the area needs {len(cells)} chips of {CHIP_M:.0f} m; the per-contract limit is "
                               f"{MAX_ACQUIRE_CHIPS} (about {MAX_ACQUIRE_CHIPS * CHIP_M * CHIP_M / 1e4:.0f} ha). Draw a smaller area.")
        inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
        got, skipped, reused, fetched_bytes = [], [], 0, 0
        for i, (cell, frac) in enumerate(cells, 1):
            ref = chip_ref_for(source_id, cell)
            rec = self.registry.chips.get(ref)
            if rec and (self.chips_dir / f"{rec['content_sha256']}.jpg").exists():
                reused += 1
                got.append((ref, rec, frac))
                on_event("acquire", f"Reused chip {ref} ({i}/{len(cells)}) from the imagery cache", {"chip_ref": ref})
                continue
            t0 = time.time()
            arr, dates = self.provider.fetch(source, cell)
            arr = to_uint8(arr)
            nodata = float((arr.max(axis=-1) == 0).mean())
            if nodata > MAX_NODATA_FRACTION:
                skipped.append({"cell": cell.key, "nodata_fraction": round(nodata, 3)})
                on_event("acquire", f"Skipped cell {i}/{len(cells)}: {nodata:.0%} of it has no {source['label']} coverage",
                         {"cell": cell.key, "nodata_fraction": round(nodata, 3)})
                continue
            im = Image.fromarray(arr, "RGB")
            if im.size != (CHIP_PX, CHIP_PX):
                im = im.resize((CHIP_PX, CHIP_PX), Image.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=JPEG_QUALITY)
            data = buf.getvalue()
            sha = hashlib.sha256(data).hexdigest()
            self.chips_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.chips_dir / f".{sha}.tmp"
            tmp.write_bytes(data)
            tmp.replace(self.chips_dir / f"{sha}.jpg")
            x1, y1 = cell.x0 + CHIP_M, cell.y0 + CHIP_M
            corners = [inv(cell.x0, y1), inv(x1, y1), inv(x1, cell.y0), inv(cell.x0, cell.y0)]
            rec = {"status": "acquired", "content_sha256": sha, "image_file": f"{sha}.jpg", "crs": crs,
                   "bounds": [cell.x0, cell.y0, x1, y1], "width": CHIP_PX, "height": CHIP_PX, "gsd_m": TARGET_GSD_M,
                   "native_gsd_m": source["gsd_m"], "upsampled": source["gsd_m"] > TARGET_GSD_M,
                   "centroid_lonlat": list(inv(cell.x0 + CHIP_M / 2, cell.y0 + CHIP_M / 2)),
                   "corners_lonlat_tl_tr_br_bl": [list(p) for p in corners],
                   "biome_id": eco.get("biome_id"), "biome_name": eco.get("ecoregion"),
                   "source": {"dataset": source_id, "label": source["label"], "license": source["license"],
                              "attribution": source["attribution"], "provider": "Google Earth Engine",
                              "acquisition_dates": dates},
                   "nodata_fraction": round(nodata, 4), "fetched_at": time.time()}
            self.registry.put(ref, rec)
            fetched_bytes += len(data)
            got.append((ref, rec, frac))
            on_event("acquire", f"Fetched chip {ref} ({i}/{len(cells)}) from {source['label']}: native {source['gsd_m']} m, "
                                f"{', '.join(dates[-2:]) or 'date n/a'}, {len(data) / 1e6:.2f} MB in {time.time() - t0:.1f} s",
                     {"chip_ref": ref, "sha256": sha, "dates": dates})
        if not got:
            raise ImageryError(f"{source['label']} has no usable coverage in this area ({len(skipped)} cells empty)")
        return {"chips": got, "skipped": skipped, "reused": reused, "fetched_bytes": fetched_bytes, "crs": crs,
                "cells_planned": len(cells), "source": source_id}


def aoi_polygon(geojson: dict) -> Polygon:
    return shape(geojson)


def sources_for(provider: Optional[Provider], aoi_lonlat: Polygon) -> dict:
    """Earth Engine sources fine enough for SN498 that actually have images over the AOI."""
    cands = candidates_for_bbox(*aoi_lonlat.bounds)
    if provider is None:
        return {"configured": False, "sources": [], "candidates_by_bbox": [c["id"] for c in cands],
                "reason": "Earth Engine is not configured on this server"}
    res = provider.available(aoi_lonlat, cands)  # with no candidates this still returns the ecoregion
    return {"configured": True, **res, "candidates_by_bbox": [c["id"] for c in cands]}
