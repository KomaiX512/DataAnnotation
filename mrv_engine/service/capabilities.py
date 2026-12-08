"""Capability and methodology registry (spec sections 1, 6, 7).

A product is only accepted if every capability it needs is registered here.
Anything else fails explicitly with the missing capability named -- the service
never fabricates a result for an unsupported request.
"""
from __future__ import annotations

CAPABILITIES = {
    "crown_segmentation_0p1m": {
        "status": "registered",
        "inputs": "RGB aerial chips, ~0.05-0.10 m GSD (OAM-TCD catalog)",
        "outputs": "crown polygons (individual / cluster), GeoJSON EPSG:4326",
        "evaluation": "cover IoU / precision / recall vs Restor OAM-TCD expert labels (held-out test split quoted)",
        "failure_states": ["no_imagery_in_catalog", "chip_not_yet_labelled"],
    },
    "canopy_height_coregistered": {
        "status": "registered",
        "inputs": "Meta/WRI global 1 m CHM (Tolan et al. 2024)",
        "outputs": "per-crown treetop height (m)",
        "evaluation": "published MAE 2.8 m; CHM>2 m cover vs TCD cover r=0.76 on this catalog",
        "failure_states": ["no_chm_coverage"],
    },
    "biomass_indicative": {
        "status": "registered_research_only",
        "inputs": "crown diameter + height",
        "outputs": "AGB / carbon / CO2e with Monte Carlo interval, labelled indicative_unvalidated",
        "evaluation": "NOT field-validated (spec section 4 milestone outstanding)",
        "failure_states": ["out_of_calibration_domain", "insufficient_evidence"],
    },
    "change_detection_sentinel": {"status": "not_registered", "reason": "Sentinel-1/2 change detection (G4) is under development"},
    "land_cover_history": {"status": "not_registered", "reason": "historical land-cover classification (G4) is under development"},
    "feedstock_classification": {"status": "not_registered", "reason": "requires reference data (G5)"},
}

PRODUCTS = {
    "monitor": {"label": "Canopy Monitor - plot inventory & cover", "requires": ["crown_segmentation_0p1m", "canopy_height_coregistered"]},
    "carbon": {"label": "Canopy Carbon - measurement inputs & method evidence",
               "requires": ["crown_segmentation_0p1m", "canopy_height_coregistered", "biomass_indicative"]},
    "timber": {"label": "Canopy Timber - disturbance in a declared concession", "requires": ["change_detection_sentinel"]},
    "eudr": {"label": "Canopy EUDR - post-2020 forest change evidence", "requires": ["change_detection_sentinel", "land_cover_history"]},
    "feedstock": {"label": "Canopy Feedstock - SAF feedstock mapping", "requires": ["feedstock_classification", "land_cover_history"]},
}


def check_product(product: str) -> tuple[bool, list[str]]:
    if product not in PRODUCTS:
        return False, [f"unknown product '{product}'"]
    missing = [f"{c}: {CAPABILITIES[c].get('reason', 'not registered')}"
               for c in PRODUCTS[product]["requires"] if CAPABILITIES[c]["status"] == "not_registered"]
    return not missing, missing


# Requirement lists are those named in the Next-Phase spec section 6 (which cites the method
# documents). Status values: provided / partial / missing. Applicability must be confirmed
# with project experts; this is evidence mapping, not a compliance verdict.
METHODOLOGIES = {
    "none": {"label": "No methodology (activity data only)", "requirements": []},
    "accu_plantings_fullcam_2024": {
        "label": "ACCU Reforestation by environmental or mallee plantings - FullCAM method 2024",
        "reference": "https://cer.gov.au/schemes/australian-carbon-credit-unit-scheme/accu-scheme-methods/reforestation-environmental-or-mallee-plantings-fullcam-method-2024",
        "note": "FullCAM models abatement; Canopy supplies activity data only.",
        "requirements": [
            ("historical_land_cover", "Historical land cover", "missing", "land_cover_history capability not registered"),
            ("planting_geometry_strata", "Planting geometry / strata", "partial", "AOI boundary supplied; strata not supplied"),
            ("crown_cover", "Crown cover (method references 20% threshold)", "provided", "crown-cover union % from subnet polygons"),
            ("stocking_estimates", "Calibrated stocking estimates (800 stems/ha belts, 200 blocks)", "missing",
             "crowns are not stems; no calibrated stocking model"),
            ("disturbance_observations", "Disturbance observations", "missing", "change_detection_sentinel not registered"),
        ],
    },
    "verra_vm0047_v1_1": {
        "label": "Verra VM0047 ARR v1.1 (area-based approach)",
        "reference": "https://verra.org/methodologies/vm0047-afforestation-reforestation-and-revegetation-v1-1/",
        "note": "A stocking index is not a carbon quantity.",
        "requirements": [
            ("stocking_index_timeseries", "Stocking-index time series, 30 m or finer, at least annual", "missing",
             "single-date imagery only"),
            ("seasonal_consistency", "Consistent seasonal windows", "missing", "requires multi-date catalog"),
            ("biomass_relationship", "Documented biomass relationship", "partial",
             "Jucker et al. 2017 Eq.7 documented; not field-calibrated for this site"),
            ("audit_access", "Audit access to evidence", "provided", "versioned evidence manifest with content hashes and rerun inputs"),
        ],
    },
}


def methodology_mapping(method: str, activity: dict) -> dict:
    m = METHODOLOGIES.get(method)
    if m is None:
        return {"status": "unknown_methodology", "method": method}
    reqs = []
    for rid, label, status, basis in m["requirements"]:
        row = {"id": rid, "requirement": label, "status": status, "basis": basis, "review_status": "not_reviewed"}
        if rid == "crown_cover" and activity.get("crown_cover_percent") is not None:
            row["value"] = f"{activity['crown_cover_percent']:.1f}% crown cover (indicative; confirm applicability with project experts)"
        reqs.append(row)
    return {"method": method, "label": m["label"], "reference": m.get("reference"), "note": m.get("note"),
            "requirements": reqs,
            "gaps": [r["id"] for r in reqs if r["status"] != "provided"],
            "verdict": None, "verdict_note": "No eligibility or compliance verdict is issued by Canopy."}
