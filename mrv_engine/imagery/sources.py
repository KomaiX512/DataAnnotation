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
     "country": "Netherlands", "region": "Netherlands", "gsd_m": 0.08, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [3.2, 50.75, 7.22, 53.7], "license": "CC-BY-4.0", "attribution": "Beeldmateriaal Nederland"},
    {"id": "Spain/PNOA/PNOA10", "label": "Spain PNOA orthophoto",
     "country": "Spain", "region": "Spain", "gsd_m": 0.1, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [-9.32, 36.11, 4.7, 43.48], "license": "free use with attribution", "attribution": "PNOA cedido por © Instituto Geográfico Nacional"},
    {"id": "Switzerland/SWISSIMAGE/orthos/10cm", "label": "SWISSIMAGE 10 cm",
     "country": "Switzerland", "region": "Switzerland", "gsd_m": 0.1, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [5.9, 45.8, 10.6, 47.8], "license": "free use with attribution", "attribution": "© swisstopo"},
    {"id": "Estonia/Maamet/orthos/rgb_low_flying", "label": "Estonia low-flying orthophoto",
     "country": "Estonia", "region": "Estonia", "gsd_m": 0.1, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [21.5, 57.3, 28.1, 59.5], "license": "free use with attribution", "attribution": "Maa-amet"},
    {"id": "Estonia/Maamet/orthos/rgb", "label": "Estonia orthophoto",
     "country": "Estonia", "region": "Estonia", "gsd_m": 0.2, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [21.5, 57.3, 28.1, 59.5], "license": "free use with attribution", "attribution": "Maa-amet"},
    {"id": "Germany/Brandenburg/orthos/20cm", "label": "Brandenburg orthophoto 20 cm",
     "country": "Germany", "partial": "Brandenburg only", "region": "Brandenburg (Germany)", "gsd_m": 0.2, "bands": ["R", "G", "B"], "kind": "image",
     "bbox": [11.0, 51.28, 15.0, 53.7], "license": "free use with attribution", "attribution": "© GeoBasis-DE/LGB"},
    {"id": "Latvia/Maamet/orthos/rgb", "label": "Latvia orthophoto",
     "country": "Latvia", "region": "Latvia", "gsd_m": 0.25, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [20.5, 55.5, 28.6, 58.5], "license": "CC-BY-4.0", "attribution": "Latvian Geospatial Information Agency"},
    {"id": "Slovakia/orthos/25cm", "label": "Slovakia orthophoto 25 cm",
     "country": "Slovakia", "region": "Slovakia", "gsd_m": 0.25, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [16.5, 47.44, 22.33, 49.36], "license": "free use with attribution", "attribution": "© GKÚ Bratislava, NLC"},
    {"id": "USDA/NAIP/DOQQ", "label": "USDA NAIP",
     "country": "United States", "partial": "contiguous 48 states only (not Alaska or Hawaii)", "region": "contiguous USA", "gsd_m": 0.6, "bands": ["R", "G", "B"], "kind": "collection",
     "bbox": [-124.84, 24.42, -64.82, 49.72], "license": "public domain", "attribution": "USDA Farm Service Agency"},
]
SOURCE_BY_ID = {s["id"]: s for s in SOURCES}
assert all(s["gsd_m"] <= MAX_SOURCE_GSD_M for s in SOURCES)


def candidates_for_bbox(minx: float, miny: float, maxx: float, maxy: float) -> list[dict]:
    """Sources whose published coverage box intersects the AOI box (free; no Earth Engine call)."""
    return [s for s in SOURCES
            if not (maxx < s["bbox"][0] or minx > s["bbox"][2] or maxy < s["bbox"][1] or miny > s["bbox"][3])]


# Satellite resolutions the gate rejects, with the measured score, for user-facing explanations.
REJECTED_SATELLITE = "Satellite imagery coarser than 0.6 m (Sentinel-2 10 m, Planet NICFI 4.8 m) cannot be used: " \
    "the miners' model scores IoU 0.00 at 3 m and 10 m resolution."


def coverage_regions() -> list[dict]:
    """One entry per region with Earth Engine orthophotos fine enough for SN498, finest source first."""
    out: dict[str, dict] = {}
    for s in SOURCES:
        r = out.setdefault(s["region"], {"region": s["region"], "country": s["country"], "best_gsd_m": s["gsd_m"],
                                         "partial": s.get("partial"), "bbox": s["bbox"], "sources": []})
        r["best_gsd_m"] = min(r["best_gsd_m"], s["gsd_m"])
        r["sources"].append({"id": s["id"], "label": s["label"], "gsd_m": s["gsd_m"]})
    return sorted(out.values(), key=lambda r: r["best_gsd_m"])


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def explain_unavailable(*, country: str | None, lat: float, lon: float, nearest_site_km: float | None,
                        catalog_sites_within_km: int, radius_km: float = 50.0) -> str:
    """Plain-language reason no imagery fine enough for SN498 covers an area (shown before any agent runs)."""
    where = f"{country} " if country else ""
    regions = [{"Netherlands": "the Netherlands", "contiguous USA": "the contiguous USA"}.get(r["region"], r["region"])
               for r in coverage_regions()]
    parts = ["No imagery fine enough for SN498 crown labelling covers this area.",
             f"No suitable high-resolution imagery (<= {MAX_SOURCE_GSD_M} m) is available for this area in {where}(lat {lat:.3f}, lon {lon:.3f})."
             if country else f"No suitable high-resolution imagery (<= {MAX_SOURCE_GSD_M} m) is available for this area (lat {lat:.3f}, lon {lon:.3f})."]
    covered = [s for s in SOURCES if country and s["country"] == country]
    inside = any(s["bbox"][0] <= lon <= s["bbox"][2] and s["bbox"][1] <= lat <= s["bbox"][3] for s in covered)
    if covered and not inside and any(s.get("partial") for s in covered):
        parts.append(f"Google Earth Engine aerial orthophotos cover {country} only in part ({covered[0]['partial']}), and this area is outside it.")
    elif covered:
        parts.append(f"{covered[0]['label']} covers {country}, but has no image at <= {MAX_SOURCE_GSD_M} m over this exact area.")
    else:
        parts.append(f"Google Earth Engine aerial orthophoto sources currently cover {_join(regions)}"
                     + (f", but do not cover {country}." if country else ", and this area is outside all of them."))
    if catalog_sites_within_km:
        parts.append(f"There {'is' if catalog_sites_within_km == 1 else 'are'} {catalog_sites_within_km} Canopy catalog drone site(s) "
                     f"within {radius_km:.0f} km, but none overlaps this area"
                     + (f" (the nearest is {nearest_site_km:.1f} km away)." if nearest_site_km is not None else "."))
    elif nearest_site_km is not None:
        parts.append(f"Additionally, there are no Canopy catalog sites within {radius_km:.0f} km (the nearest catalog site is {nearest_site_km:.1f} km away).")
    parts.append(REJECTED_SATELLITE)
    return " ".join(parts)
