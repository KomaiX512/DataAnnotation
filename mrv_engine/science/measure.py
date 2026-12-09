"""Per-chip geospatial activity data and indicative biomass measurement.

Pipeline for one chip (all deterministic given the seed):
  1. G1  pixel polygons -> source CRS (tile affine) -> EPSG:4326 GeoJSON;
         areas in a chip-centred Lambert azimuthal equal-area CRS; invalid
         polygons repaired with make_valid and counted.
  2. G2  visible crown count, crown-cover union area, percent cover.
  3. G6  confidence kept as separate fields: recorded model score, inter-miner
         corroboration, agreement with an independent reference (TCD).
  4. M   individual-tree pathway (Jucker 2017 Eq.7) for single crowns with
         co-registered CHM height; cluster pathway (CHM treetops) reported
         separately; Monte Carlo uncertainty.

Nothing here claims verification. Results carry status="indicative_unvalidated"
until a field-measured site validates the pathway (spec section 4).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from pyproj import CRS, Transformer
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import Polygon, mapping
from shapely.ops import transform as shp_transform, unary_union
from shapely.validation import make_valid

from . import allometry as al

ENGINE_VERSION = "canopy.measure.v1.1.0"
MC_DRAWS = 1000
CHM_SIGMA_M = 2.8 * math.sqrt(math.pi / 2)  # MAE -> sd for a normal error, Tolan et al. 2024
CHM_NODATA = 255

# Functional-group prior from RESOLVE 2017 biome id (Dinerstein et al. 2017), used by OAM-TCD.
# ASSUMPTION (documented, overridable by customer/botanist declaration): probability that a
# crown is a gymnosperm, by biome. Not calibrated; it widens the interval rather than picking one.
P_GYMNOSPERM_BY_BIOME = {
    1: 0.02, 2: 0.02, 14: 0.0,          # tropical/subtropical broadleaf, mangroves
    3: 0.8, 5: 0.8, 6: 0.8,             # tropical conifer, temperate conifer, boreal
    4: 0.3, 12: 0.3,                    # temperate broadleaf & mixed, Mediterranean
    7: 0.05, 8: 0.2, 9: 0.05, 10: 0.3, 13: 0.1, 11: 0.5,
}
P_GYMNOSPERM_UNKNOWN = 0.5


@dataclass
class ChipInputs:
    sha: str
    georef: dict
    record: dict                      # one subnet annotation record (validator export)
    chm_path: Optional[Path]
    reference: Optional[dict] = None  # TCD stats
    reference_mask: Optional[Path] = None
    declared_group: Optional[str] = None  # "angiosperm" | "gymnosperm" | "mixed" | None (biome prior)
    conifer_share: Optional[float] = None  # share of gymnosperm crowns for a "mixed" stand
    group_source: Optional[str] = None     # provenance of a declared group; defaults to customer_declared
    aoi_lonlat: Optional[list] = None     # exterior ring [[lon, lat], ...]; crowns outside are excluded


@dataclass
class SharedShocks:
    """Systematic error draws shared by every chip of one job (common random numbers).

    CHM error comes from one height product and crown-area error from one model family,
    so they are treated as fully correlated across the job -- conservative for totals.
    """
    chm_offsets_m: np.ndarray   # (MC_DRAWS,)
    area_z: np.ndarray          # (MC_DRAWS,) standard normal

    @classmethod
    def for_seed(cls, seed: str) -> "SharedShocks":
        rng = np.random.default_rng(int(hashlib.sha256(f"shared:{seed}".encode()).hexdigest()[:8], 16))
        return cls(rng.normal(0, CHM_SIGMA_M, MC_DRAWS), rng.normal(0, 1, MC_DRAWS))


def _pixel_to_src(georef: dict):
    minx, miny, maxx, maxy = georef["bounds"]
    sx = (maxx - minx) / georef["width"]
    sy = (maxy - miny) / georef["height"]
    return lambda x, y, z=None: (minx + np.asarray(x) * sx, maxy - np.asarray(y) * sy)


def _laea_for(georef: dict) -> CRS:
    lon, lat = georef["centroid_lonlat"]
    return CRS.from_proj4(f"+proj=laea +lat_0={lat:.6f} +lon_0={lon:.6f} +datum=WGS84 +units=m +no_defs")


def _objects_to_polygons(record: dict) -> tuple[list[dict], dict]:
    out, qc = [], {"objects": 0, "invalid_repaired": 0, "degenerate_dropped": 0, "box_only": 0}
    for o in record.get("objects", []):
        qc["objects"] += 1
        pts = o.get("fused_polygon") or o.get("polygon")
        if not pts:
            mv = o.get("miner_votes") or []
            pts = (mv[0] or {}).get("polygon") if mv else None
        if not pts or len(pts) < 3:
            bb = o.get("fused_bounding_box") or o.get("bounding_box")
            if not bb:
                qc["degenerate_dropped"] += 1
                continue
            x1, y1, x2, y2 = bb
            pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            qc["box_only"] += 1
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = make_valid(poly)
            qc["invalid_repaired"] += 1
            polys = [g for g in getattr(poly, "geoms", [poly]) if g.geom_type == "Polygon"]
            poly = max(polys, key=lambda g: g.area) if polys else None
        if poly is None or poly.area <= 0:
            qc["degenerate_dropped"] += 1
            continue
        out.append({"cls": o.get("accepted_hazard_class") or o.get("class_name") or "unknown",
                    "px": poly, "confidence": o.get("confidence")})
    return out, qc


def _reference_agreement(objs: list[dict], georef: dict, ref: Optional[dict], ref_mask: Optional[Path]) -> dict:
    if not ref or not ref_mask or not ref_mask.exists():
        return {"available": False, "reason": "no independent reference for this chip"}
    if not ref.get("labelled"):
        return {"available": False, "reason": "reference tile has no annotations (cannot distinguish 'no trees' from 'not labelled')"}
    w, h = georef["width"], georef["height"]
    canvas = Image.new("1", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    for o in objs:
        for g in getattr(o["px"], "geoms", [o["px"]]):
            draw.polygon([tuple(p) for p in np.asarray(g.exterior.coords)], fill=1)
    pred = np.asarray(canvas, dtype=bool)
    refm = np.asarray(Image.open(ref_mask).convert("1"), dtype=bool)
    inter = float(np.logical_and(pred, refm).sum()); union = float(np.logical_or(pred, refm).sum())
    tp = inter; fp = float(pred.sum()) - inter; fn = float(refm.sum()) - inter
    n_ind = sum(1 for o in objs if o["cls"] == "ordinary_tree")
    return {
        "available": True,
        "reference": "Restor OAM-TCD expert annotation (not field data)",
        "cover_iou": round(inter / union, 4) if union else None,
        "cover_precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "cover_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "pred_cover_fraction": round(float(pred.mean()), 5),
        "ref_cover_fraction": ref["ref_cover_fraction"],
        "pred_individual_crowns": n_ind,
        "ref_individual_trees": ref["n_tree_instances"],
        "ref_canopy_regions": ref["n_canopy_regions"],
        "note": "TCD labels dense canopy as group regions; individual-count comparison is only "
                "meaningful where the reference delineates individual trees.",
    }


def _chm_heights(objs_src: list[tuple[dict, Any]], chm_path: Path, src_crs: str) -> tuple[list[Optional[float]], dict]:
    """Max CHM value inside each crown (treetop height), sampled on the CHM grid."""
    with rasterio.open(chm_path) as ds:
        chm = ds.read(1)
        tf = Transformer.from_crs(src_crs, ds.crs, always_xy=True)
        heights, treetops = [], []
        for o, poly_src in objs_src:
            g = shp_transform(tf.transform, poly_src)
            m = rasterize([(g, 1)], out_shape=chm.shape, transform=ds.transform, all_touched=True, fill=0).astype(bool)
            vals = chm[m & (chm != CHM_NODATA)]
            heights.append(float(vals.max()) if vals.size else None)
            if o["cls"] != "ordinary_tree":
                # cluster pathway: CHM local maxima (3x3 window ~3.6 m) >= 2 m inside the polygon
                local = (chm == ndimage.maximum_filter(chm, size=3)) & m & (chm != CHM_NODATA) & (chm >= 2)
                lab, n = ndimage.label(local)  # merge flat plateaus into one top
                tops = ndimage.maximum(chm, lab, index=range(1, n + 1)) if n else []
                treetops.append([float(t) for t in np.atleast_1d(tops)])
            else:
                treetops.append(None)
        meta = {"chm_pixel_m": float(ds.res[0]), "chm_crs": str(ds.crs)}
    return heights, {"treetops": treetops, **meta}



def _chm_agreement(srcs: list, region_src, chm_path: Optional[Path], src_crs: str, min_height_m: float = 5.0) -> dict:
    """Independent check usable anywhere: crown cover vs the Meta/WRI 1 m canopy height model (trees >= 5 m).

    Different sensor (satellite) and model (lidar-trained) from the miners, so agreement is evidence the
    labels are not hallucinated. It is NOT ground truth: CHM epoch differs from the imagery date, it misses
    trees < 5 m and has ~2.8 m height MAE. Compared on the CHM grid inside the measured region.
    """
    if not chm_path or not Path(chm_path).exists():
        return {"available": False, "reason": "no canopy height window for this chip"}
    with rasterio.open(chm_path) as ds:
        chm = ds.read(1)
        tf = Transformer.from_crs(src_crs, ds.crs, always_xy=True).transform
        reg = rasterize([(shp_transform(tf, region_src), 1)], out_shape=chm.shape, transform=ds.transform, fill=0).astype(bool)
        valid = reg & (chm != CHM_NODATA)
        if valid.sum() < 100:
            return {"available": False, "reason": "canopy height model has no valid pixels over this chip"}
        lab = rasterize([(shp_transform(tf, g), 1) for g in srcs], out_shape=chm.shape, transform=ds.transform,
                        fill=0).astype(bool) if srcs else np.zeros(chm.shape, bool)
        tall = chm >= min_height_m
        a, b = lab & valid, tall & valid
        u = (a | b).sum()
        return {"available": True, "cover_iou": round(float((a & b).sum() / u), 4) if u else None,
                "label_cover": round(float(a.sum() / valid.sum()), 4), "chm_cover": round(float(b.sum() / valid.sum()), 4),
                "min_height_m": min_height_m, "chm_pixel_m": float(ds.res[0]),
                "reference": "Meta/WRI 1 m canopy height (Tolan et al. 2024); independent of SN498, not ground truth"}


def measure_chip(inp: ChipInputs, crown_area_log_sd: float, seed: int = 0,
                 shocks: Optional[SharedShocks] = None, return_draws: bool = False) -> dict:
    georef, record = inp.georef, inp.record
    src_crs = georef["crs"]
    to_src = _pixel_to_src(georef)
    laea = _laea_for(georef)
    to_ll = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True).transform
    to_ea = Transformer.from_crs(src_crs, laea, always_xy=True).transform

    all_objs, qc = _objects_to_polygons(record)
    minx, miny, maxx, maxy = georef["bounds"]
    chip_src = Polygon([(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)])
    if inp.aoi_lonlat:
        aoi_src = make_valid(shp_transform(Transformer.from_crs("EPSG:4326", src_crs, always_xy=True).transform,
                                           Polygon(inp.aoi_lonlat)))
        region_src = chip_src.intersection(aoi_src)
        all_srcs = [shp_transform(to_src, o["px"]) for o in all_objs]
        keep = [i for i, s in enumerate(all_srcs) if aoi_src.contains(s.representative_point())]
        objs = [all_objs[i] for i in keep]; srcs = [all_srcs[i] for i in keep]
        qc["outside_aoi_excluded"] = len(all_objs) - len(objs)
        cover_srcs = all_srcs   # canopy is clipped to the area, not dropped with the crown's centre
    else:
        region_src = chip_src
        objs = all_objs; srcs = [shp_transform(to_src, o["px"]) for o in objs]
        cover_srcs = srcs
    ea = [shp_transform(to_ea, s) for s in srcs]
    areas = [g.area for g in ea]
    chip_ea = shp_transform(to_ea, region_src)
    if chip_ea.area <= 0:
        raise ValueError("AOI does not overlap this chip")
    union = unary_union(ea) if ea else None
    overlap_m2 = sum(areas) - (union.area if union else 0.0)
    # Cover = union of every crown polygon intersected with the measured region. Crowns are counted (and
    # carry biomass) where their centre lies; cover must not lose the part of a crown inside the area just
    # because its centre is outside (or gain the part outside).
    cover_ea = unary_union([shp_transform(to_ea, g) for g in cover_srcs]).intersection(chip_ea) if cover_srcs else None

    activity = {
        "measured_area_ha": round(chip_ea.area / 1e4, 4),
        "aoi_clipped": bool(inp.aoi_lonlat),
        "visible_crowns_individual": sum(1 for o in objs if o["cls"] == "ordinary_tree"),
        "crown_clusters": sum(1 for o in objs if o["cls"] != "ordinary_tree"),
        "crown_cover_union_m2": round(cover_ea.area, 1) if cover_ea else 0.0,
        "crown_cover_percent": round(100 * (cover_ea.area if cover_ea else 0.0) / chip_ea.area, 2),
        "polygon_overlap_m2": round(overlap_m2, 1),
        "stems_per_ha": None,
        "stems_per_ha_note": "Not reported: crowns are not stems and no calibrated stocking model exists yet (spec G2).",
        "geometry_qc": qc,
    }

    contributors = record.get("miner_contribution_scores") or {}
    confs = {round(float(o["confidence"]), 4) for o in objs if o.get("confidence") is not None}
    confidence = {
        "model_score_recorded": sorted(confs)[:5],
        "model_score_informative": len(confs) > 1,
        "model_score_note": None if len(confs) > 1 else "Every object carries the same score; it is not a calibrated probability.",
        "inter_miner_corroboration": {
            "contributing_miners": len(contributors),
            "status": "single_miner_uncorroborated" if len(contributors) < 2 else "multi_miner",
            "aggregation_method": record.get("aggregation_method"),
        },
        "reference_agreement": _reference_agreement(all_objs, georef, inp.reference, inp.reference_mask),
        "canopy_height_agreement": _chm_agreement(cover_srcs, region_src, inp.chm_path, src_crs),
        "calibrated_probability": None,
        "calibrated_probability_note": "Not available: requires calibration on held-out references (spec G6).",
    }

    features = []
    for o, s in zip(objs, srcs):
        g = shp_transform(to_ll, s)
        features.append({"type": "Feature", "geometry": mapping(g),
                         "properties": {"class": o["cls"], "area_m2": round(shp_transform(to_ea, s).area, 2)}})

    shocks = shocks or SharedShocks.for_seed(f"{inp.sha}:{seed}")
    measurement, draws = _measure_biomass(inp, objs, srcs, areas, georef, crown_area_log_sd, seed, shocks)
    out = {
        "engine_version": ENGINE_VERSION,
        "chip_sha256": inp.sha,
        "location": {"centroid_lonlat": georef["centroid_lonlat"], "footprint_lonlat": georef["corners_lonlat_tl_tr_br_bl"],
                     "gsd_m": georef["gsd_m"], "source_crs": src_crs, "area_crs": laea.srs},
        "activity_data": activity,
        "confidence": confidence,
        "measurement": measurement,
        "geojson": {"type": "FeatureCollection", "features": features},
    }
    if return_draws:
        out["_draws_agb_t"] = draws
    return out


def _measure_biomass(inp: ChipInputs, objs, srcs, areas, georef, crown_area_log_sd: float, seed: int,
                     shocks: SharedShocks) -> tuple[dict, Optional[np.ndarray]]:
    base = {"status": "indicative_unvalidated",
            "disclaimer": "Research estimate. Not field-validated, not verified, no credit eligibility implied.",
            "pools_included": ["above-ground live tree biomass"],
            "pools_excluded": ["below-ground", "deadwood", "litter", "soil"],
            "model_cards_used": []}
    if not inp.chm_path or not Path(inp.chm_path).exists():
        return {**base, "status": "insufficient_evidence", "reason": "no co-registered canopy height for this chip"}, None

    heights, chm_meta = _chm_heights(list(zip(objs, srcs)), Path(inp.chm_path), georef["crs"])
    biome = georef.get("biome_id")
    if inp.declared_group in ("angiosperm", "gymnosperm"):
        p_g = 1.0 if inp.declared_group == "gymnosperm" else 0.0
        group_source = inp.group_source or "customer_declared"
    elif inp.declared_group == "mixed" and inp.conifer_share is not None and 0.0 <= inp.conifer_share <= 1.0:
        p_g = float(inp.conifer_share)   # each crown is conifer with this probability in every Monte Carlo draw
        group_source = f"{inp.group_source or 'customer_declared'} (mixed stand, conifer share {p_g:.2f})"
    else:
        p_g = P_GYMNOSPERM_BY_BIOME.get(biome, P_GYMNOSPERM_UNKNOWN)
        group_source = f"biome_prior(biome_id={biome}) -- ASSUMPTION"

    ind_cd, ind_h, abstain = [], [], {}
    clu_cd, clu_h = [], []
    for o, a, h, tops in zip(objs, areas, heights, chm_meta["treetops"]):
        if o["cls"] == "ordinary_tree":
            if h is None:
                abstain["no_chm_pixels_in_crown"] = abstain.get("no_chm_pixels_in_crown", 0) + 1
                continue
            ind_cd.append(al.crown_diameter_from_area(a)); ind_h.append(h)
        else:
            if not tops:
                abstain["cluster_without_chm_treetops"] = abstain.get("cluster_without_chm_treetops", 0) + 1
                continue
            cd = al.crown_diameter_from_area(a / len(tops))  # equal-area allocation -- flagged
            clu_cd += [cd] * len(tops); clu_h += tops

    rng = np.random.default_rng(int(hashlib.sha256(f"{inp.sha}:{seed}".encode()).hexdigest()[:8], 16))

    def simulate(cd: list, h: list) -> tuple[np.ndarray, dict]:
        if not cd:
            return np.zeros(MC_DRAWS), {"trees": 0, "abstained_out_of_domain": 0}
        cd0, h0 = np.asarray(cd), np.asarray(h)
        lo_h, hi_h = al.JUCKER_DOMAIN["H_m"]; lo_c, hi_c = al.JUCKER_DOMAIN["CD_m"]
        in_dom = (h0 >= lo_h) & (h0 <= hi_h) & (cd0 >= lo_c) & (cd0 <= hi_c)
        cd0, h0 = cd0[in_dom], h0[in_dom]
        totals = np.empty(MC_DRAWS)
        for i in range(MC_DRAWS):
            hh = np.clip(h0 + shocks.chm_offsets_m[i], lo_h, hi_h)              # shared across the job
            cc = cd0 * math.exp(shocks.area_z[i] * crown_area_log_sd / 2)       # area error -> CD (sqrt)
            gym = rng.random(len(cd0)) < p_g
            a_ = np.where(gym, 0.016 + 0.093, 0.016); b_ = np.where(gym, 2.013 - 0.223, 2.013)
            agb = a_ * (hh * cc) ** b_ * math.exp(0.204 ** 2 / 2)
            agb *= np.exp(rng.normal(0, 0.69, len(agb)) - 0.69 ** 2 / 2)        # mean-preserving residual
            totals[i] = agb.sum()
        return totals / 1000.0, {"trees": int(in_dom.sum()), "abstained_out_of_domain": int((~in_dom).sum())}

    ind_t, ind_n = simulate(ind_cd, ind_h)
    clu_t, clu_n = simulate(clu_cd, clu_h)

    def summ(t: np.ndarray) -> dict:
        return {"mean": round(float(t.mean()), 3), "p05": round(float(np.percentile(t, 5)), 3),
                "p50": round(float(np.percentile(t, 50)), 3), "p95": round(float(np.percentile(t, 95)), 3)}

    tot = ind_t + clu_t
    return {
        **base,
        "model_cards_used": ["jucker2017_eq7_agb_from_h_cd"],
        "height_source": {"product": "meta_wri_global_chm_1m_v6", "sigma_m_assumed": round(CHM_SIGMA_M, 2),
                  "error_structure": "fully correlated across all chips of a job (conservative)", **{k: v for k, v in chm_meta.items() if k != "treetops"}},
        "functional_group": {"p_gymnosperm": p_g, "source": group_source},
        "crown_area_log_sd": round(crown_area_log_sd, 4),
        "individual_tree_pathway": {**ind_n, "agb_t": summ(ind_t), "abstained": abstain.get("no_chm_pixels_in_crown", 0)},
        "cluster_pathway": {**clu_n, "agb_t": summ(clu_t), "abstained": abstain.get("cluster_without_chm_treetops", 0),
                            "method": "CHM 3x3 local maxima >= 2 m inside cluster polygon; cluster area split equally per treetop",
                            "caveat": "1 m CHM under-resolves treetops in dense canopy; higher uncertainty than individual pathway."},
        "total_agb_t": summ(tot),
        "total_carbon_tC": summ(tot * al.CARBON_FRACTION),
        "total_co2e_t": summ(tot * al.CARBON_FRACTION * al.CO2_PER_C),
        "conversion": {"carbon_fraction": al.CARBON_FRACTION, "carbon_fraction_ref": al.CARBON_FRACTION_REF, "co2_per_c": "44/12"},
        "mc_draws": MC_DRAWS, "seed": seed,
    }, tot
