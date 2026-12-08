"""Unit tests for the MRV engine (geometry, allometry, determinism, failure states).

Run with the geospatial venv:  .venv-mrv/bin/python -m pytest tests/mrv -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
import rasterio  # noqa: E402
from pyproj import Transformer  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mrv_engine.science import allometry as al  # noqa: E402
from mrv_engine.science.measure import ChipInputs, measure_chip  # noqa: E402


# ---------------------------------------------------------------- allometry
def test_jucker_eq7_angiosperm_matches_hand_computation():
    H, CD = 20.0, 8.0
    expected = 0.016 * (H * CD) ** 2.013 * math.exp(0.204 ** 2 / 2)
    assert al.agb_jucker_eq7(H, CD, "angiosperm") == pytest.approx(expected, rel=1e-12)
    # sanity: a 20 m tree with an 8 m crown is O(hundreds of kg) to O(1 t)
    assert 200 < expected < 2000


def test_jucker_eq7_gymnosperm_uses_group_offsets():
    H, CD = 20.0, 8.0
    expected = (0.016 + 0.093) * (H * CD) ** (2.013 - 0.223) * math.exp(0.204 ** 2 / 2)
    assert al.agb_jucker_eq7(H, CD, "gymnosperm") == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("H,CD", [(80.0, 5.0), (1.0, 5.0), (20.0, 45.0), (float("nan"), 3.0)])
def test_allometry_abstains_outside_calibration_domain(H, CD):
    out = al.agb_jucker_eq7(H, CD, "angiosperm")
    assert isinstance(out, al.Abstention)


def test_chave_requires_plausible_wood_density():
    assert isinstance(al.agb_chave2014_eq4(5.0, 30.0, 20.0), al.Abstention)
    v = al.agb_chave2014_eq4(0.6, 30.0, 20.0)
    assert v == pytest.approx(0.0673 * (0.6 * 900 * 20) ** 0.976 * math.exp(0.357 ** 2 / 2))


def test_crown_diameter_equivalent_circle():
    assert al.crown_diameter_from_area(math.pi) == pytest.approx(2.0)


# ---------------------------------------------------------------- fixtures
def _georef(lat: float = 0.5, lon: float = 30.0, px: int = 1000, gsd_ground: float = 0.1) -> dict:
    """A synthetic tile in EPSG:3395 with a known ground sample distance."""
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3395", always_xy=True)
    cx, cy = tf.transform(lon, lat)
    span = px * gsd_ground / math.cos(math.radians(lat))  # Mercator units inflate by 1/cos(lat)
    b = [cx - span / 2, cy - span / 2, cx + span / 2, cy + span / 2]
    inv = Transformer.from_crs("EPSG:3395", "EPSG:4326", always_xy=True)
    corners = [inv.transform(x, y) for x, y in [(b[0], b[3]), (b[2], b[3]), (b[2], b[1]), (b[0], b[1])]]
    return {"crs": "EPSG:3395", "bounds": b, "width": px, "height": px, "gsd_m": gsd_ground,
            "centroid_lonlat": [lon, lat], "corners_lonlat_tl_tr_br_bl": [list(c) for c in corners], "biome_id": 1}


def _record(polys: list[list[list[float]]], cls: str = "ordinary_tree", miners: int = 1) -> dict:
    return {"objects": [{"accepted_hazard_class": cls, "fused_polygon": p, "confidence": 0.95} for p in polys],
            "miner_contribution_scores": {str(i): 1.0 for i in range(miners)},
            "aggregation_method": "test"}


def _square(x: float, y: float, s: float) -> list[list[float]]:
    return [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]


def _chm(tmp_path: Path, georef: dict, height_m: int) -> Path:
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    xs, ys = zip(*[tf.transform(*c) for c in georef["corners_lonlat_tl_tr_br_bl"]])
    res = 1.0
    w = int((max(xs) - min(xs)) / res) + 4
    h = int((max(ys) - min(ys)) / res) + 4
    arr = np.full((h, w), height_m, dtype=np.uint8)
    p = tmp_path / "chm.tif"
    with rasterio.open(p, "w", driver="GTiff", width=w, height=h, count=1, dtype="uint8", crs="EPSG:3857",
                       transform=from_origin(min(xs) - 2, max(ys) + 2, res, res), nodata=255) as ds:
        ds.write(arr, 1)
    return p


# ---------------------------------------------------------------- geometry
@pytest.mark.parametrize("lat", [0.5, 45.0, 60.0])
def test_equal_area_matches_ground_truth_at_any_latitude(tmp_path, lat):
    g = _georef(lat=lat)
    out = measure_chip(ChipInputs("x", g, _record([_square(100, 100, 100)]), None), crown_area_log_sd=0.3)
    # 100 px * 0.1 m = 10 m side -> 100 m2, independent of Mercator distortion
    area = out["geojson"]["features"][0]["properties"]["area_m2"]
    assert area == pytest.approx(100.0, rel=0.01)
    assert out["activity_data"]["measured_area_ha"] == pytest.approx(1.0, rel=0.01)  # 100 m x 100 m


def test_cover_uses_union_not_sum(tmp_path):
    g = _georef()
    rec = _record([_square(0, 0, 100), _square(50, 0, 100)])  # 50% overlap
    out = measure_chip(ChipInputs("x", g, rec, None), crown_area_log_sd=0.3)
    assert out["activity_data"]["crown_cover_union_m2"] == pytest.approx(150.0, rel=0.01)
    assert out["activity_data"]["polygon_overlap_m2"] == pytest.approx(50.0, rel=0.02)


def test_geojson_is_wgs84_and_inside_footprint():
    g = _georef(lat=-4.8, lon=39.6)
    out = measure_chip(ChipInputs("x", g, _record([_square(400, 400, 50)]), None), crown_area_log_sd=0.3)
    lon, lat = out["geojson"]["features"][0]["geometry"]["coordinates"][0][0]
    lons = [c[0] for c in g["corners_lonlat_tl_tr_br_bl"]]; lats = [c[1] for c in g["corners_lonlat_tl_tr_br_bl"]]
    assert min(lons) <= lon <= max(lons) and min(lats) <= lat <= max(lats)


def test_invalid_polygon_is_repaired_and_counted():
    bowtie = [[0, 0], [100, 100], [100, 0], [0, 100]]
    out = measure_chip(ChipInputs("x", _georef(), _record([bowtie]), None), crown_area_log_sd=0.3)
    assert out["activity_data"]["geometry_qc"]["invalid_repaired"] == 1


# ---------------------------------------------------------------- failure states & confidence
def test_no_height_layer_is_insufficient_evidence_not_a_number():
    out = measure_chip(ChipInputs("x", _georef(), _record([_square(0, 0, 50)]), None), crown_area_log_sd=0.3)
    assert out["measurement"]["status"] == "insufficient_evidence"
    assert "total_agb_t" not in out["measurement"]


def test_constant_scores_are_flagged_uninformative_and_single_miner_is_flagged():
    out = measure_chip(ChipInputs("x", _georef(), _record([_square(0, 0, 50), _square(200, 0, 50)]), None), 0.3)
    c = out["confidence"]
    assert c["model_score_informative"] is False
    assert c["inter_miner_corroboration"]["status"] == "single_miner_uncorroborated"
    assert c["calibrated_probability"] is None


def test_stems_per_ha_is_not_invented():
    out = measure_chip(ChipInputs("x", _georef(), _record([_square(0, 0, 50)]), None), 0.3)
    assert out["activity_data"]["stems_per_ha"] is None


# ---------------------------------------------------------------- measurement
def test_measurement_deterministic_and_close_to_point_estimate(tmp_path):
    g = _georef()
    chm = _chm(tmp_path, g, 20)
    side_px = 80  # 8 m x 8 m square crown -> 64 m2 -> CD = 9.03 m
    rec = _record([_square(100, 100, side_px)])
    a = measure_chip(ChipInputs("abc", g, rec, chm, declared_group="angiosperm"), crown_area_log_sd=0.0, seed=7)
    b = measure_chip(ChipInputs("abc", g, rec, chm, declared_group="angiosperm"), crown_area_log_sd=0.0, seed=7)
    assert a["measurement"] == b["measurement"]  # P3: identical inputs -> identical outputs
    cd = al.crown_diameter_from_area(64.0)
    point_t = al.agb_jucker_eq7(20.0, cd, "angiosperm") / 1000
    m = a["measurement"]["individual_tree_pathway"]["agb_t"]
    assert m["p05"] < point_t < m["p95"]
    assert a["measurement"]["status"] == "indicative_unvalidated"
    assert a["measurement"]["total_co2e_t"]["mean"] == pytest.approx(
        a["measurement"]["total_agb_t"]["mean"] * 0.47 * 44 / 12, rel=1e-3)


def test_out_of_domain_heights_abstain(tmp_path):
    g = _georef()
    chm = _chm(tmp_path, g, 1)  # 1 m < 1.3 m calibration floor
    out = measure_chip(ChipInputs("x", g, _record([_square(100, 100, 50)]), chm), crown_area_log_sd=0.0)
    ind = out["measurement"]["individual_tree_pathway"]
    assert ind["trees"] == 0 and ind["abstained_out_of_domain"] == 1


# ---------------------------------------------------------------- AOI clipping & job aggregation
def _aoi_left_half(g: dict) -> list:
    """AOI covering the left half of the tile (pixel x < width/2), in lon/lat."""
    tl, tr, br, bl = g["corners_lonlat_tl_tr_br_bl"]
    mid_top = [(tl[0] + tr[0]) / 2, (tl[1] + tr[1]) / 2]
    mid_bot = [(bl[0] + br[0]) / 2, (bl[1] + br[1]) / 2]
    return [tl, mid_top, mid_bot, bl, tl]


def test_aoi_clips_crowns_and_area():
    g = _georef()
    rec = _record([_square(100, 100, 50), _square(800, 100, 50)])  # one left, one right
    out = measure_chip(ChipInputs("x", g, rec, None, aoi_lonlat=_aoi_left_half(g)), 0.3)
    a = out["activity_data"]
    assert a["visible_crowns_individual"] == 1
    assert a["geometry_qc"]["outside_aoi_excluded"] == 1
    assert a["measured_area_ha"] == pytest.approx(0.5, rel=0.01)
    # label quality is still evaluated on the whole chip (both crowns)
    assert len(out["geojson"]["features"]) == 1


def test_aoi_outside_chip_raises():
    g = _georef()
    far = [[0, 0], [0.001, 0], [0.001, 0.001], [0, 0.001], [0, 0]]
    with pytest.raises(ValueError):
        measure_chip(ChipInputs("x", g, _record([_square(0, 0, 10)]), None, aoi_lonlat=far), 0.3)


def test_shared_shocks_make_chip_totals_correlated(tmp_path):
    from mrv_engine.science.measure import SharedShocks
    g = _georef()
    chm = _chm(tmp_path, g, 15)
    rec = _record([_square(100 + 120 * i, 100, 60) for i in range(6)])
    sh = SharedShocks.for_seed("job-1")
    a = measure_chip(ChipInputs("a", g, rec, chm), 0.13, shocks=sh, return_draws=True)["_draws_agb_t"]
    b = measure_chip(ChipInputs("b", g, rec, chm), 0.13, shocks=sh, return_draws=True)["_draws_agb_t"]
    c = measure_chip(ChipInputs("b", g, rec, chm), 0.13, shocks=SharedShocks.for_seed("job-2"), return_draws=True)["_draws_agb_t"]
    # Common systematic error -> totals move together; independent shocks -> ~uncorrelated.
    # (Not ~1: with few trees the independent per-tree allometric residual, sd 0.69, is large.)
    assert np.corrcoef(a, b)[0, 1] > 0.4
    assert abs(np.corrcoef(a, c)[0, 1]) < 0.15


def test_cover_is_clipped_to_the_area_not_dropped_with_the_crown_centre():
    # Closed canopy: one big canopy polygon spans the chip; the drawn area is its left 40 %. The polygon's
    # centre lies outside the area, but the canopy inside it must still count (regression: NAIP live run
    # reported 0 % cover for fully forested edge chips).
    g = _georef()
    (lon0, lat1), (lon1, _), _, (_, lat0) = g["corners_lonlat_tl_tr_br_bl"]
    lx = lon0 + 0.4 * (lon1 - lon0)
    aoi = [[lon0 - 1e-6, lat0 - 1e-6], [lx, lat0 - 1e-6], [lx, lat1 + 1e-6], [lon0 - 1e-6, lat1 + 1e-6], [lon0 - 1e-6, lat0 - 1e-6]]
    rec = _record([_square(0, 0, 1000), _square(100, 100, 50)], cls="group_of_trees")
    out = measure_chip(ChipInputs("x", g, rec, None, aoi_lonlat=aoi), crown_area_log_sd=0.3)
    a = out["activity_data"]
    assert a["crown_cover_percent"] == pytest.approx(100.0, abs=0.5)
    assert a["measured_area_ha"] == pytest.approx(0.4, rel=0.02)
    assert a["geometry_qc"]["outside_aoi_excluded"] == 1   # the big polygon is not counted as a crown here
    assert a["crown_clusters"] == 1
