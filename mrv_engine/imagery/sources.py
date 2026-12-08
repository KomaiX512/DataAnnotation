"""High-resolution imagery sources reachable through Google Earth Engine, and the resolution gate.

Only sources whose native ground sample distance is fine enough for SN498 crown segmentation are
listed. The gate comes from a measurement, not a guess: ``mrv_engine/research/resolution_sensitivity.py``
degraded 24 OAM-TCD chips (6 biomes) and scored restor/tcd-segformer-mit-b2 against the expert masks.
Mean cover IoU after upsampling back to the 0.1 m grid: 0.83 at 0.1 m, 0.77 at 0.3 m, 0.69 at 0.6 m,
0.58 at 1 m (p25 0.25), 0.00 at 3 m and 10 m. Hence MAX_SOURCE_GSD_M = 0.6: Sentinel-2 (10 m) and
Planet NICFI (4.77 m) are deliberately absent, because miners would label noise.

Band names, coverage boxes and terms are from the Earth Engine STAC catalog
(https://storage.googleapis.com/earthengine-stac/catalog/), read 2026-12-08.
"""
from __future__ import annotations

MAX_SOURCE_GSD_M = 0.6
TARGET_GSD_M = 0.1          # grid the miner model was trained on (OAM-TCD, ~0.1 m)
CHIP_PX = 2048              # same chip size as the SN498 dataset
CHIP_M = CHIP_PX * TARGET_GSD_M  # 204.8 m

SOURCES: list[dict] = [
    {"id": "Netherlands/Beeldmateriaal/LUCHTFOTO_RGB", "label": "Netherlands aerial orthophoto (Beeldmateriaal)",
     "country": "Netherlands", "gsd_m": 0.08, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [3.2, 50.75, 7.22, 53.7], "license": "CC-BY-4.0", "attribution": "Beeldmateriaal Nederland"},
    {"id": "Spain/PNOA/PNOA10", "label": "Spain PNOA orthophoto",
     "country": "Spain", "gsd_m": 0.1, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [-9.32, 36.11, 4.7, 43.48], "license": "free use with attribution", "attribution": "PNOA cedido por © Instituto Geográfico Nacional"},
    {"id": "Switzerland/SWISSIMAGE/orthos/10cm", "label": "SWISSIMAGE 10 cm",
     "country": "Switzerland", "gsd_m": 0.1, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [5.9, 45.8, 10.6, 47.8], "license": "free use with attribution", "attribution": "© swisstopo"},
    {"id": "Estonia/Maamet/orthos/rgb_low_flying", "label": "Estonia low-flying orthophoto",
     "country": "Estonia", "gsd_m": 0.1, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [21.5, 57.3, 28.1, 59.5], "license": "free use with attribution", "attribution": "Maa-amet"},
    {"id": "Estonia/Maamet/orthos/rgb", "label": "Estonia orthophoto",
     "country": "Estonia", "gsd_m": 0.2, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [21.5, 57.3, 28.1, 59.5], "license": "free use with attribution", "attribution": "Maa-amet"},
    {"id": "Germany/Brandenburg/orthos/20cm", "label": "Brandenburg orthophoto 20 cm",
     "country": "Germany (Brandenburg)", "gsd_m": 0.2, "bands": ["R", "G", "B"], "kind": "image",
     "bbox": [11.0, 51.28, 15.0, 53.7], "license": "free use with attribution", "attribution": "© GeoBasis-DE/LGB"},
    {"id": "Latvia/Maamet/orthos/rgb", "label": "Latvia orthophoto",
     "country": "Latvia", "gsd_m": 0.25, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [20.5, 55.5, 28.6, 58.5], "license": "CC-BY-4.0", "attribution": "Latvian Geospatial Information Agency"},
    {"id": "Slovakia/orthos/25cm", "label": "Slovakia orthophoto 25 cm",
     "country": "Slovakia", "gsd_m": 0.25, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [16.5, 47.44, 22.33, 49.36], "license": "free use with attribution", "attribution": "© GKÚ Bratislava, NLC"},
    {"id": "USDA/NAIP/DOQQ", "label": "USDA NAIP",
     "country": "United States", "gsd_m": 0.6, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [-124.84, 24.42, -64.82, 49.72], "license": "public domain", "attribution": "USDA Farm Service Agency"},
]
SOURCE_BY_ID = {s["id"]: s for s in SOURCES}
assert all(s["gsd_m"] <= MAX_SOURCE_GSD_M for s in SOURCES)


def candidates_for_bbox(minx: float, miny: float, maxx: float, maxy: float) -> list[dict]:
    """Sources whose published coverage box intersects the AOI box (free; no Earth Engine call)."""
    return [s for s in SOURCES
            if not (maxx < s["bbox"][0] or minx > s["bbox"][2] or maxy < s["bbox"][1] or miny > s["bbox"][3])]
