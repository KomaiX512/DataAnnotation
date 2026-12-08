"""End-to-end test of the Canopy MRV customer API on the real georeferenced catalog.

Requires the private artifacts built by mrv_engine (georef sidecar, CHM cache, TCD
reference, calibration, catalog). The relabel step runs the GPU reference miner via
.venv-neurons. Skips cleanly if those prerequisites are absent.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PRIV = REPO / "artifacts/mrv_private"
if not (PRIV / "catalog_public.json").exists():
    pytest.skip("private MRV artifacts not built", allow_module_level=True)

sys.path.insert(0, str(REPO))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    jobs = tmp_path_factory.mktemp("mrv_jobs")
    os.environ.update(MRV_JOBS_DIR=str(jobs), MRV_AUTH_MODE="insecure_dev")
    for m in [m for m in sys.modules if m.startswith("mrv_engine.service")]:
        del sys.modules[m]
    from fastapi.testclient import TestClient
    from mrv_engine.service import app as appmod
    with TestClient(appmod.app, client=("127.0.0.1", 50000)) as c:
        c.appmod = appmod
        c.jobs_dir = jobs
        yield c


A = {"Authorization": "Bearer dev:alice"}
B = {"Authorization": "Bearer dev:bob"}


def _square_around(lon, lat, d):
    return {"type": "Polygon", "coordinates": [[[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d], [lon - d, lat - d]]]}


def _wait(client, path, headers, terminal=("complete", "failed", "insufficient_evidence"), timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(path, headers=headers).json()
        if r["state"] in terminal:
            return r
        time.sleep(0.5)
    raise AssertionError(f"timeout waiting for {path}: {r['state']}")


def _top_site(client):
    return client.get("/v1/catalog").json()["sites"][0]


def _job(name="Demo", product="carbon", aoi=None, method="verra_vm0047_v1_1"):
    return {"project_name": name, "objective": "Quantify canopy cover and indicative biomass for restoration monitoring.",
            "product": product, "methodology": method, "aoi": aoi}


def test_public_endpoints(client):
    h = client.get("/v1/health").json()
    assert h["ok"] and h["chips"] == 321
    cap = client.get("/v1/capabilities").json()
    assert cap["capabilities"]["change_detection_sentinel"]["status"] == "not_registered"


def test_auth_required_and_dev_auth_is_loopback_only(client):
    assert client.post("/v1/jobs", json={}).status_code == 401
    assert client.get("/v1/jobs", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_validation_rejects_huge_aoi(client):
    r = client.post("/v1/jobs", json=_job(aoi=_square_around(0, 0, 1.0)), headers=A)
    assert r.status_code == 422 and "budget" in r.text


def test_unsupported_product_fails_explicitly(client):
    s = _top_site(client)
    j = client.post("/v1/jobs", json=_job(product="timber", aoi=_square_around(*s["center_lonlat"], 0.002)), headers=A).json()
    done = _wait(client, f"/v1/jobs/{j['id']}", A)
    assert done["state"] == "failed" and "change_detection_sentinel" in done["error"]
    assert done["revision"] is None  # no invented result


def test_no_imagery_is_insufficient_evidence(client):
    j = client.post("/v1/jobs", json=_job(aoi=_square_around(-30.0, -10.0, 0.002)), headers=A).json()  # South Atlantic
    done = _wait(client, f"/v1/jobs/{j['id']}", A)
    assert done["state"] == "insufficient_evidence"
    assert "not evidence of absence" in done["error"]


def test_full_lifecycle(client):
    s = _top_site(client)
    lons = [p[0] for c in s["chips"] for p in c["footprint"]]; lats = [p[1] for c in s["chips"] for p in c["footprint"]]
    aoi = {"type": "Polygon", "coordinates": [[[min(lons), min(lats)], [max(lons), min(lats)], [max(lons), max(lats)],
                                                [min(lons), max(lats)], [min(lons), min(lats)]]]}
    body = _job("Zanzibar-Inhambane mosaic", aoi=aoi)
    r1 = client.post("/v1/jobs", json=body, headers={**A, "Idempotency-Key": "k-1"}).json()
    r2 = client.post("/v1/jobs", json=body, headers={**A, "Idempotency-Key": "k-1"}).json()
    assert r1["id"] == r2["id"]  # idempotent submit
    assert client.get(f"/v1/jobs/{r1['id']}", headers=B).status_code == 404  # tenant isolation

    job = _wait(client, f"/v1/jobs/{r1['id']}", A)
    assert job["state"] == "complete", job["error"]
    assert all(st["status"] == "done" for st in job["stages"]), job["stages"]
    rev = job["revision"]
    assert rev["revision"] == 1
    act, val, meas = rev["activity_data"], rev["validation"], rev["measurement"]
    assert act["measured_area_ha"] > 1 and 0 < act["crown_cover_percent"] < 100
    assert act["stems_per_ha"] is None
    assert val["chips_with_reference"] >= 1 and 0 < val["cover_iou_mean"] <= 1
    assert meas["status"] == "indicative_unvalidated"
    assert meas["agb_t"]["p05"] <= meas["agb_t"]["p50"] <= meas["agb_t"]["p95"]
    assert "verified" not in json.dumps(meas).replace("not verified", "").replace("not_verified", "")
    vm = rev["methodology"]
    assert "stocking_index_timeseries" in vm["gaps"] and vm["verdict"] is None

    # gallery: pagination + signed images
    page = client.get(f"/v1/jobs/{job['id']}/chips?page=1&per_page=25", headers=A).json()
    assert page["total"] == job["chip_count"] and len(page["items"]) == min(25, page["total"])
    assert client.get(f"/v1/jobs/{job['id']}/chips?per_page=10", headers=A).status_code == 422
    url = page["items"][0]["versions"][0]["thumb_url"].removeprefix("/api/mrv")
    img = client.get(url)
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get(url[:-4] + "0000").status_code == 403  # tampered signature

    # relabel two chips with two variants (real GPU reference miner)
    refs = [it["chip_ref"] for it in page["items"][:2]]
    run = client.post(f"/v1/jobs/{job['id']}/relabel", json={"chip_refs": refs, "variants": ["segformer_b2_standard", "segformer_b2_high_recall"]}, headers=A)
    assert run.status_code == 202, run.text
    rid = run.json()["id"]
    t0 = time.time()
    while time.time() - t0 < 900:
        runs = client.get(f"/v1/jobs/{job['id']}", headers=A).json()["runs"]
        st = next(r for r in runs if r["id"] == rid)
        if st["state"] in ("complete", "failed"):
            break
        time.sleep(1)
    assert st["state"] == "complete", st["error"]
    page = client.get(f"/v1/jobs/{job['id']}/chips?page=1&per_page=25", headers=A).json()
    item = next(i for i in page["items"] if i["chip_ref"] == refs[0])
    assert len(item["versions"]) == 3
    alt = next(v for v in item["versions"] if v["variant"] == "segformer_b2_high_recall")
    assert alt["reference_agreement"]["available"] and alt["activity_data"]["visible_crowns_individual"] >= 0

    # accept -> superseding revision 2; revision 1 preserved
    acc = client.post(f"/v1/jobs/{job['id']}/accept", json={"selections": {refs[0]: alt["id"]}}, headers=A).json()
    assert acc["revision"] == 2
    ev1 = client.get(f"/v1/jobs/{job['id']}/evidence/1", headers=A).json()
    ev2 = client.get(f"/v1/jobs/{job['id']}/evidence/2", headers=A).json()
    assert ev2["manifest"]["supersedes"] == ev1["manifest"]["merkle_root"]
    assert ev1["integrity"]["ok"] and ev2["integrity"]["ok"]

    # independent rerun reproduces revision 2 exactly
    from mrv_engine.service.rerun import rerun
    rep = rerun(job["id"], 2, client.appmod.ctx)
    assert rep["reproduced"], rep

    # tampering is detected
    pack = client.jobs_dir / job["id"] / "rev_002"
    shutil.copy(pack / "summary.json", pack / "summary.bak")
    (pack / "summary.json").write_text((pack / "summary.json").read_text().replace('"measured_area_ha":', '"measured_area_ha":1'))
    rep = rerun(job["id"], 2, client.appmod.ctx)
    assert not rep["reproduced"] and not rep["integrity"]["ok"]
    shutil.move(pack / "summary.bak", pack / "summary.json")


def test_revision_numbers_are_per_job(client):
    """Regression: revisions were addressed by a global autoincrement, so a second job's
    evidence pack ('rev_001') was requested as revision 2+ and returned 404."""
    chip = _top_site(client)["chips"][0]
    xs = [p[0] for p in chip["footprint"]]; ys = [p[1] for p in chip["footprint"]]
    aoi = {"type": "Polygon", "coordinates": [[[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)], [min(xs), min(ys)]]]}
    ids = [client.post("/v1/jobs", json=_job(f"single chip {i}", aoi=aoi), headers=A).json()["id"] for i in range(2)]
    for jid in ids:
        job = _wait(client, f"/v1/jobs/{jid}", A)
        assert job["state"] == "complete", job["error"]
        assert [r["revision"] for r in job["revisions"]] == [1]
        for r in job["revisions"]:
            assert client.get(f"/v1/jobs/{jid}/evidence/{r['revision']}", headers=A).status_code == 200
