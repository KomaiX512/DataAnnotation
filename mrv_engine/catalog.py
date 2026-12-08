#!/usr/bin/env python3
"""Imagery coverage catalog (G3) for the project-developer map.

Groups georeferenced commercial chips into sites (one OpenAerialMap scene = one site)
and attaches acquisition metadata from the scene's OAM meta JSON. Public output holds
only footprints and opaque chip refs; the chip-hash mapping stays in the private
sidecar. Golden (hidden reference) images are never in the commercial set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from pyproj import Geod
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrv_engine.evaluate_dataset import load_subnet_records  # noqa: E402

GEOD = Geod(ellps="WGS84")
CATALOG_SALT = b"canopy-catalog-v1"


def chip_ref(sha: str) -> str:
    """Opaque, stable public id; not the content hash miners see."""
    return "c_" + hashlib.sha256(CATALOG_SALT + sha.encode()).hexdigest()[:16]


def fetch_oam_meta(oam_id: str, cache: Path) -> dict:
    """Scene metadata from the OpenAerialMap catalog API. Personal fields (contact, user) are dropped."""
    key = cache / f"{oam_id}.json"
    if key.exists():
        return json.loads(key.read_text())
    try:
        with urllib.request.urlopen(f"https://api.openaerialmap.org/meta?_id={oam_id}", timeout=20) as r:
            res = json.loads(r.read().decode()).get("results") or []
        if not res:
            raise LookupError("scene not found in OAM catalog")
        m, props = res[0], res[0].get("properties") or {}
        slim = {"status": "ok", "acquisition_start": m.get("acquisition_start"), "acquisition_end": m.get("acquisition_end"),
                "platform": m.get("platform"), "provider": m.get("provider"), "title": m.get("title"),
                "sensor": props.get("sensor"), "native_resolution_m": props.get("resolution_in_meters"),
                "tms": props.get("tms"), "license": props.get("license")}
    except Exception as exc:
        slim = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"[:160]}
    key.write_text(json.dumps(slim))
    return slim


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", default=str(root / "artifacts/mrv_private"))
    ap.add_argument("--dataset-root", default=str(root / "artifacts/commercial_dataset/climate_mrv"))
    args = ap.parse_args()
    priv = Path(args.private)
    chips = json.loads((priv / "georef_sidecar.json").read_text())["chips"]
    labelled = load_subnet_records(Path(args.dataset_root))
    cache = priv / "oam_meta"; cache.mkdir(exist_ok=True)

    scenes: dict[str, list[tuple[str, dict]]] = {}
    for sha, c in chips.items():
        if c["status"] == "matched":
            scenes.setdefault(c["source"]["oam_id"], []).append((sha, c))
    oids = list(scenes)
    with ThreadPoolExecutor(8) as pool:
        metas = dict(zip(oids, pool.map(lambda o: fetch_oam_meta(o, cache), oids)))

    sites, private_map = [], {}
    for oid, items in scenes.items():
        feats = []
        for sha, c in items:
            ref = chip_ref(sha)
            private_map[ref] = sha
            ring = c["corners_lonlat_tl_tr_br_bl"]
            area_m2 = abs(GEOD.geometry_area_perimeter(Polygon(ring))[0])
            rec = labelled.get(sha)
            feats.append({"chip_ref": ref, "footprint": ring + [ring[0]], "area_ha": round(area_m2 / 1e4, 3),
                          "gsd_m": c["gsd_m"], "subnet_labelled": bool(rec),
                          "subnet_rounds": len(rec) if rec else 0})
        lons = [f["footprint"][0][0] for f in feats]; lats = [f["footprint"][0][1] for f in feats]
        c0 = items[0][1]
        m = metas[oid]
        sites.append({
            "site_id": "s_" + hashlib.sha256(CATALOG_SALT + oid.encode()).hexdigest()[:10],
            "name": f"{c0.get('biome_name') or 'Unclassified ecoregion'}",
            "ecoregion": c0.get("biome_name"), "biome_id": c0.get("biome_id"),
            "center_lonlat": [round(sum(lons) / len(lons), 6), round(sum(lats) / len(lats), 6)],
            "chips": feats, "chip_count": len(feats),
            "labelled_chips": sum(f["subnet_labelled"] for f in feats),
            "total_area_ha": round(sum(f["area_ha"] for f in feats), 2),
            "imagery": {"source": "OpenAerialMap via Restor OAM-TCD", "oam_scene_id": oid,
                        "license": c0["source"]["license"], **m},
        })
    sites.sort(key=lambda s: -s["chip_count"])
    out = {"schema": "canopy.catalog.v1", "generated_at": datetime.now(timezone.utc).isoformat(),
           "sites": sites, "site_count": len(sites), "chip_count": sum(s["chip_count"] for s in sites)}
    (priv / "catalog_public.json").write_text(json.dumps(out))
    (priv / "catalog_private_map.json").write_text(json.dumps(private_map))
    ok = sum(1 for m in metas.values() if m.get("status") == "ok")
    print(json.dumps({"sites": len(sites), "chips": out["chip_count"], "oam_meta_ok": ok, "oam_meta_total": len(metas),
                      "top": [(s["name"], s["chip_count"], s["imagery"].get("acquisition_start")) for s in sites[:8]]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
