"""Canopy MRV customer API (spec section 7: submit, status, results, evidence).

Run:  .venv-mrv/bin/uvicorn mrv_engine.service.app:app --host 127.0.0.1 --port 8765

Auth: Firebase ID tokens (Google sign-in) verified against Google's public keys for the
configured project. MRV_AUTH_MODE=insecure_dev accepts "dev:<uid>" tokens; it exists only for
automated local tests and is refused for any request not originating from loopback.
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
import os
import re
import secrets
from pathlib import Path

from dotenv import load_dotenv

# The subnet's .env holds GEMINI_API_KEY / AGENTIC_LLM_MODEL and (when configured) R2_*; values
# already in the process environment win. Never logged.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mrv_engine.science import allometry as al
from mrv_engine.service import capabilities as caps
from mrv_engine.service.evidence import check_signature, sign_url, verify_pack
from mrv_engine.service.render import render_chip
from mrv_engine.service.runner import MAX_RELABEL_CHIPS, Context, Runner, validate_aoi
from mrv_engine.service.store import CONTRACT_STAGES, Store
from mrv_engine.subnet.readiness import Readiness
from mrv_engine.relabel.variants import VARIANTS
from mrv_engine.imagery.acquire import MAX_ACQUIRE_CHIPS, ImageryError, plan_cells, sources_for
from mrv_engine.imagery.sources import CHIP_M, MAX_SOURCE_GSD_M, REJECTED_SATELLITE, coverage_regions, explain_unavailable

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("canopy.api")

FIREBASE_PROJECT = os.getenv("FIREBASE_PROJECT_ID", "canopymrv")
AUTH_MODE = os.getenv("MRV_AUTH_MODE", "firebase")
API_PREFIX = os.getenv("MRV_PUBLIC_PREFIX", "/api/mrv")  # path the browser uses (Next.js proxy)

ctx = Context.from_env()
ctx.load()
store = Store(ctx.jobs_dir / "jobs.db")
_secret_file = ctx.jobs_dir / ".url_secret"
if not _secret_file.exists():
    _secret_file.write_bytes(secrets.token_bytes(32))
    _secret_file.chmod(0o600)
URL_SECRET = _secret_file.read_bytes()
runner = Runner(ctx, store)
readiness = Readiness(ctx.neurons_python, network=os.getenv("MRV_SUBNET_NETWORK", "test"),
                      netuid=int(os.getenv("MRV_SUBNET_NETUID", "498")))
AGENT_DAILY_LIMIT = int(os.getenv("MRV_AGENT_DAILY_LIMIT", "30"))
AGENT_GLOBAL_DAILY_LIMIT = int(os.getenv("MRV_AGENT_GLOBAL_DAILY_LIMIT", "300"))  # all tenants: bounds Gemini, R2 and miner load

@asynccontextmanager
async def lifespan(_app):
    runner.start()
    import threading
    threading.Thread(target=readiness.status, name="readiness-warmup", daemon=True).start()
    log.info("runner started; auth_mode=%s project=%s chips=%d", AUTH_MODE, FIREBASE_PROJECT, len(ctx.ref_to_sha))
    yield
    runner.stop()


app = FastAPI(title="Canopy MRV API", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------- auth
class User(BaseModel):
    uid: str
    email: Optional[str] = None
    name: Optional[str] = None


def current_user(request: Request, authorization: Optional[str] = Header(None)) -> User:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Sign in required")
    token = authorization[7:].strip()
    if AUTH_MODE == "insecure_dev":
        if request.client is None or request.client.host not in ("127.0.0.1", "::1"):
            raise HTTPException(401, "dev auth is loopback-only")
        if token.startswith("dev:") and len(token) > 4:
            return User(uid=token, email=f"{token[4:]}@dev.local")
    try:
        from google.auth.transport import requests as g_requests
        from google.oauth2 import id_token
        claims = id_token.verify_firebase_token(token, g_requests.Request(), audience=FIREBASE_PROJECT)
    except Exception as exc:
        raise HTTPException(401, f"Invalid sign-in token: {type(exc).__name__}")
    if not claims or claims.get("iss") != f"https://securetoken.google.com/{FIREBASE_PROJECT}":
        raise HTTPException(401, "Token not issued for this project")
    return User(uid=claims["sub"], email=claims.get("email"), name=claims.get("name"))


_JOB_ID = re.compile(r"job_[0-9a-f]{20}")


def own_job(job_id: str, user: User) -> dict:
    if not _JOB_ID.fullmatch(job_id):  # ids are also used as directory names; reject anything else early
        raise HTTPException(404, "Project not found")
    job = store.get_job(job_id)
    if not job or job["tenant"] != user.uid:  # tenant isolation: other tenants' jobs do not exist
        raise HTTPException(404, "Project not found")
    return job


# ---------------------------------------------------------------- public catalog
@app.get("/v1/health")
def health():
    return {"ok": True, "auth_mode": AUTH_MODE, "chips": sum(1 for r in ctx.ref_to_sha if not r.startswith("a_")), "acquired_chips": sum(1 for r in ctx.ref_to_sha if r.startswith("a_")), "sites": ctx.catalog["site_count"],
            "agent": {"configured": bool(os.getenv("GEMINI_API_KEY")), "model": os.getenv("MRV_AGENT_MODEL") or os.getenv("AGENTIC_LLM_MODEL") or "gemini-3.5-flash"}}


@app.get("/v1/subnet/readiness")
def subnet_readiness(refresh: bool = False, user: User = Depends(current_user)):
    return readiness.status(force=refresh)


@app.get("/v1/catalog")
def catalog():
    return ctx.catalog


@app.get("/v1/imagery/coverage")
def imagery_coverage():
    """Where SN498 can get imagery fine enough for crown labelling, shown before a developer draws anything."""
    sites = ctx.catalog["sites"]
    return {"max_gsd_m": MAX_SOURCE_GSD_M, "earth_engine_regions": coverage_regions(),
            "catalog": {"sites": len(sites), "labelled_sites": sum(1 for x in sites if x.get("labelled_chips", 0) > 0),
                        "note": "Drone orthophotos (~0.1 m) with expert reference labels, at fixed sites worldwide"},
            "rejected": REJECTED_SATELLITE}


@app.get("/v1/capabilities")
def capabilities():
    return {"products": caps.PRODUCTS, "capabilities": caps.CAPABILITIES,
            "methodologies": {k: {"label": v["label"], "reference": v.get("reference")} for k, v in caps.METHODOLOGIES.items()},
            "relabel_variants": {k: {"model": v["hf_id"], "threshold": v["threshold"]} for k, v in VARIANTS.items()},
            "model_cards": al.model_cards(), "network_calibration": {
                k: ctx.calibration[k] for k in ("subnet_vs_tcd_cover_iou_by_source_split", "cover_log_ratio", "chm_vs_tcd_cover", "headline_note")}}


# ---------------------------------------------------------------- jobs
class JobIn(BaseModel):
    project_name: str = Field(min_length=2, max_length=120)
    objective: str = Field(min_length=10, max_length=2000)
    product: Literal["monitor", "carbon", "timber", "eudr", "feedstock"]
    methodology: Literal["none", "accu_plantings_fullcam_2024", "verra_vm0047_v1_1"] = "none"
    aoi: dict
    declared_functional_group: Optional[Literal["angiosperm", "gymnosperm"]] = None
    species_notes: Optional[str] = Field(default=None, max_length=1000)
    reference_site_id: Optional[str] = None
    data_permissions: dict = Field(default_factory=lambda: {"allow_training_use": False})


def _job_view(job: dict, detail: bool = False) -> dict:
    out = {k: job[k] for k in ("id", "created_at", "updated_at", "state", "stages", "error")}
    out["spec"] = {k: v for k, v in job["spec"].items()}
    revs = store.revisions(job["id"])
    out["revision"] = revs[-1]["summary"] if revs else None
    out["revision_count"] = len(revs)
    if detail:
        out["revisions"] = [{"revision": r["revision"], "created_at": r["created_at"], "reason": r["reason"],
                             "merkle_root": r["manifest"]["merkle_root"]} for r in revs]
        out["runs"] = store.runs(job["id"])
        out["chip_count"] = len(store.job_chips(job["id"]))
    return out


@app.post("/v1/jobs", status_code=201)
def submit_job(body: JobIn, user: User = Depends(current_user), idempotency_key: Optional[str] = Header(None)):
    try:
        validate_aoi(body.aoi)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    spec = body.model_dump()
    spec["submitted_by"] = {"uid": user.uid, "email": user.email}
    job, created = store.create_job(user.uid, spec, idempotency_key)
    if created:
        stages = job["stages"]
        stages[0].update(status="done", started_at=job["created_at"], finished_at=job["created_at"])
        store.set_job(job["id"], stages=stages)
        store.audit(user.uid, "job.submit", job["id"], {"product": body.product})
    return _job_view(store.get_job(job["id"]))


class ContractIn(BaseModel):
    description: str = Field(min_length=20, max_length=4000)
    lat: Optional[float] = Field(default=None, ge=-90, le=90)
    lon: Optional[float] = Field(default=None, ge=-180, le=180)
    product_preference: Optional[Literal["monitor", "carbon"]] = None
    aoi: Optional[dict] = None  # GeoJSON Polygon drawn by the developer on the map
    data_permissions: dict = Field(default_factory=lambda: {"allow_training_use": False})


class ImageryOptionsIn(BaseModel):
    aoi: dict


_IMG_CACHE: dict = {}
_IMG_RATE: dict = {}
IMAGERY_OPTIONS_PER_HOUR = int(os.getenv("MRV_IMAGERY_OPTIONS_PER_HOUR", "120"))


@app.post("/v1/imagery/options")
def imagery_options(body: ImageryOptionsIn, user: User = Depends(current_user)):
    """What imagery could serve an area: catalog chips and Earth Engine orthophotos fine enough for SN498.

    Called when the developer places or reshapes an area on the map. Earth Engine answers are cached per
    area for an hour; each user is limited to IMAGERY_OPTIONS_PER_HOUR lookups.
    """
    try:
        poly = validate_aoi(body.aoi)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    key = tuple(round(v, 5) for v in poly.bounds)
    hit = _IMG_CACHE.get(key)
    if hit and time.time() - hit[0] < 3600:
        return hit[1]
    now = time.time()
    hist = [t for t in _IMG_RATE.get(user.uid, []) if now - t < 3600]
    if len(hist) >= IMAGERY_OPTIONS_PER_HOUR:
        raise HTTPException(429, "Too many imagery lookups this hour; try again shortly.")
    _IMG_RATE[user.uid] = hist + [now]
    from mrv_engine.service.runner import MIN_CHIP_OVERLAP, geodesic_ha
    cat = [(ref, site) for ref, fp, area, site in ctx.chip_index
           if fp.intersects(poly) and geodesic_ha(fp.intersection(poly)) / max(area, 1e-9) >= MIN_CHIP_OVERLAP]
    _, cells = plan_cells(poly)
    try:
        ee_res = sources_for(runner.imagery, poly)
    except ImageryError as exc:
        ee_res = {"configured": True, "sources": [], "error": str(exc)}
    except Exception as exc:  # Earth Engine transport errors are reported, not hidden
        ee_res = {"configured": True, "sources": [], "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    c = poly.centroid
    from mrv_engine.agent.contract_agent import _haversine_km
    dists = sorted((_haversine_km(c.x, c.y, *site["center_lonlat"]), site["site_id"]) for site in ctx.catalog["sites"])
    nearest = {"site_id": dists[0][1], "distance_km": round(dists[0][0], 1)} if dists else None
    within = sum(1 for d, _ in dists if d <= 50.0)
    ee_ok = "error" not in ee_res and ee_res.get("configured", True)
    usable = bool(ee_res.get("sources")) or len(cat) > 0
    verdict = {"usable": usable, "checked": ee_ok or usable, "country": ee_res.get("country"),
               "message": None if usable or not ee_ok else explain_unavailable(
                   country=ee_res.get("country"), lat=c.y, lon=c.x, nearest_site_km=nearest and nearest["distance_km"],
                   catalog_sites_within_km=within)}
    out = {"aoi_ha": round(geodesic_ha(poly), 2),
           "catalog": {"chips": len(cat), "sites": sorted({s for _, s in cat}), "nearest_site": nearest, "sites_within_50km": within},
           "earth_engine": ee_res, "verdict": verdict,
           "acquisition": {"chips_needed": len(cells), "chip_m": CHIP_M, "max_chips": MAX_ACQUIRE_CHIPS,
                           "within_limit": len(cells) <= MAX_ACQUIRE_CHIPS, "max_source_gsd_m": MAX_SOURCE_GSD_M}}
    if "error" not in ee_res:
        if len(_IMG_CACHE) > 500:
            _IMG_CACHE.clear()
        _IMG_CACHE[key] = (time.time(), out)
    return out


@app.post("/v1/contracts", status_code=201)
def submit_contract(body: ContractIn, user: User = Depends(current_user), idempotency_key: Optional[str] = Header(None)):
    if (body.lat is None) != (body.lon is None):
        raise HTTPException(422, "Give both latitude and longitude, or neither")
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(503, "The contract agent is not configured (GEMINI_API_KEY missing on the MRV service).")
    if idempotency_key:
        prior = store.find_by_idempotency(user.uid, idempotency_key)
        if prior:
            return _job_view(prior)
    if store.count_jobs_since(user.uid, time.time() - 86400, "agent") >= AGENT_DAILY_LIMIT:
        raise HTTPException(429, f"Daily limit of {AGENT_DAILY_LIMIT} agent contracts reached; try tomorrow or draw the area manually.")
    if store.count_jobs_since(None, time.time() - 86400, "agent") >= AGENT_GLOBAL_DAILY_LIMIT:
        raise HTTPException(429, "The platform's daily capacity for agent contracts is used up; try tomorrow or draw the area manually.")
    if body.aoi is not None:
        try:
            validate_aoi(body.aoi)
        except ValueError as exc:
            raise HTTPException(422, f"area: {exc}")
    brief = " ".join(body.description.split())
    spec = {"entry": "agent", "brief": brief, "project_name": brief[:60] + ("..." if len(brief) > 60 else ""),
            "objective": brief[:2000], "product": body.product_preference or "monitor", "methodology": "none",
            "location": ({"lat": body.lat, "lon": body.lon, "aoi": body.aoi} if body.lat is not None or body.aoi else None),
            "product_preference": body.product_preference, "data_permissions": body.data_permissions,
            "submitted_by": {"uid": user.uid, "email": user.email}}
    job, created = store.create_job(user.uid, spec, idempotency_key, state="planning", stages=CONTRACT_STAGES)
    if created:
        stages = job["stages"]
        stages[0].update(status="done", started_at=job["created_at"], finished_at=job["created_at"])
        store.set_job(job["id"], stages=stages)
        store.add_event(job["id"], "user_input", "Developer brief received",
                        {"brief": brief, "location": spec["location"], "product_preference": body.product_preference})
        store.audit(user.uid, "contract.submit", job["id"], {"chars": len(brief)})
    return _job_view(store.get_job(job["id"]))


@app.get("/v1/jobs/{job_id}/events")
def job_events(job_id: str, after: int = Query(0, ge=0), user: User = Depends(current_user)):
    own_job(job_id, user)
    return {"events": store.events(job_id, after)}


class ConfirmIn(BaseModel):
    aoi: Optional[dict] = None
    project_name: Optional[str] = Field(default=None, min_length=3, max_length=120)
    product: Optional[Literal["monitor", "carbon"]] = None
    methodology: Optional[Literal["none", "accu_plantings_fullcam_2024", "verra_vm0047_v1_1"]] = None
    declared_functional_group: Optional[Literal["angiosperm", "gymnosperm", "mixed", "unknown"]] = None
    conifer_share: Optional[float] = Field(default=None, ge=0.05, le=0.95)  # only for "mixed"
    subnet_mode: Literal["recorded", "live"]


def _confirmed_composition(prop: dict, body: "ConfirmIn") -> tuple[str, Optional[float], Optional[str]]:
    """Tree type the developer confirmed: (group, conifer share, source recorded in the evidence)."""
    comp = prop.get("forest_composition") or {}
    proposed = prop.get("declared_functional_group") or "unknown"
    proposed_share = comp.get("conifer_share")
    group = body.declared_functional_group or proposed
    if group == "mixed":
        share = body.conifer_share if body.conifer_share is not None else proposed_share
        if share is None or not (0.05 <= share <= 0.95):
            raise HTTPException(422, "A mixed stand needs a conifer share between 5 % and 95 %.")
    else:
        share = {"angiosperm": 0.0, "gymnosperm": 1.0}.get(group)
    if group == "unknown":
        return group, None, None
    unchanged = group == proposed and (group != "mixed" or share == proposed_share)
    basis = comp.get("basis") or ("brief" if prop.get("functional_group_evidence") else None)
    if unchanged and basis == "ecoregion":
        source = f"agent_inferred_from_ecoregion({comp.get('evidence')})_confirmed_by_developer"
    else:
        source = "customer_declared"
    return group, round(float(share), 2), source


@app.post("/v1/jobs/{job_id}/confirm")
def confirm_contract(job_id: str, body: ConfirmIn, user: User = Depends(current_user)):
    job = own_job(job_id, user)
    if job["state"] != "awaiting_confirmation":
        raise HTTPException(409, f"Project is {job['state']}; only a proposal awaiting confirmation can be confirmed")
    if body.subnet_mode == "live":
        rd = readiness.status()
        if not rd["ready"]:
            reasons = [v.get("reason") for k, v in rd.items() if isinstance(v, dict) and not v.get("ok") and v.get("reason")]
            raise HTTPException(409, "Live SN498 dispatch is not available: " + " | ".join(reasons))
    spec, prop = dict(job["spec"]), job["spec"]["proposal"]
    aoi = body.aoi or prop["aoi"]
    try:
        aoi_poly = validate_aoi(aoi)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    imagery = prop.get("imagery") or {"mode": "catalog"}
    if imagery["mode"] == "acquire":
        if body.subnet_mode != "live":
            raise HTTPException(409, "Newly acquired imagery has never been labelled; it can only run with live SN498 dispatch.")
        if body.aoi is not None and body.aoi != prop["aoi"]:
            _, cells = plan_cells(aoi_poly)
            if len(cells) > MAX_ACQUIRE_CHIPS:
                raise HTTPException(422, f"The edited area needs {len(cells)} imagery chips; the limit is {MAX_ACQUIRE_CHIPS}.")
            avail = sources_for(runner.imagery, aoi_poly)
            if imagery["source_id"] not in {s["id"] for s in avail.get("sources", [])}:
                raise HTTPException(422, f"{imagery['label']} does not cover the edited area.")
    spec["imagery"] = imagery
    group, share, group_source = _confirmed_composition(prop, body)
    spec.update(project_name=body.project_name or prop["project_name"], objective=prop["objective"],
                product=body.product or prop["product"], methodology=body.methodology or prop["methodology"],
                declared_functional_group=None if group == "unknown" else group, conifer_share=share,
                functional_group_source=group_source, aoi=aoi, subnet_mode=body.subnet_mode,
                confirmed={"at": time.time(), "aoi_edited": body.aoi is not None and body.aoi != prop["aoi"],
                           "overrides": {k: v for k, v in body.model_dump().items() if v is not None and k not in ("aoi",)}})
    stages = job["stages"]
    for s in stages:
        if s["key"] == "confirmation":
            s.update(status="done", finished_at=time.time(), detail={"aoi_edited": spec["confirmed"]["aoi_edited"], "subnet_mode": body.subnet_mode})
    if not store.set_job(job_id, state="queued", spec=spec, stages=stages, expect_state="awaiting_confirmation"):
        raise HTTPException(409, "Project changed state; reload and try again")
    store.add_event(job_id, "user_input", "Developer confirmed the contract",
                    {"aoi_edited": spec["confirmed"]["aoi_edited"], "subnet_mode": body.subnet_mode, "product": spec["product"],
                     "methodology": spec["methodology"], "declared_functional_group": group, "conifer_share": share,
                     "functional_group_source": group_source})
    store.audit(user.uid, "contract.confirm", job_id, {"subnet_mode": body.subnet_mode})
    return _job_view(store.get_job(job_id), detail=True)


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_contract(job_id: str, user: User = Depends(current_user)):
    job = own_job(job_id, user)
    if job["state"] != "awaiting_confirmation" or not store.set_job(job_id, state="cancelled", expect_state="awaiting_confirmation"):
        raise HTTPException(409, f"Only a proposal awaiting confirmation can be cancelled (state: {job['state']})")
    store.add_event(job_id, "user_input", "Developer cancelled the proposal", None)
    return _job_view(store.get_job(job_id))


@app.delete("/v1/jobs/{job_id}")
def delete_job(job_id: str, user: User = Depends(current_user)):
    """Delete a project and everything stored for it (records, versions, events, evidence packs, renders).

    Only the owner can delete; a project whose pipeline is executing right now is refused (409) so the worker
    never writes into a deleted project. Imagery chips stay in the shared content-addressed store, which other
    projects over the same cells reuse. An audit row (no project content) records the deletion.
    """
    job = own_job(job_id, user)
    if not store.delete_job(job_id, user.uid):
        raise HTTPException(409, f"This project is {job['state'].replace('_', ' ')} right now; wait until the step finishes, then delete it.")
    import shutil
    root = ctx.jobs_dir.resolve()
    d = (ctx.jobs_dir / job_id).resolve()
    if d.parent == root and d.name == job_id and d.is_dir():
        shutil.rmtree(d, ignore_errors=True)
    store.audit(user.uid, "job.delete", job_id, {"state": job["state"], "entry": job["spec"].get("entry", "manual")})
    return {"deleted": job_id}


@app.get("/v1/jobs")
def list_jobs(user: User = Depends(current_user)):
    return {"jobs": [_job_view(j) for j in store.list_jobs(user.uid)]}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, user: User = Depends(current_user)):
    return _job_view(own_job(job_id, user), detail=True)


def _img_url(job_id: str, vid: Optional[str], ref: str, size: int) -> str:
    path = f"{API_PREFIX}/v1/img/{job_id}/{ref}/{vid or 'raw'}/{size}"
    return sign_url(URL_SECRET, path)


@app.get("/v1/jobs/{job_id}/chips")
def job_chips(job_id: str, page: int = Query(1, ge=1), per_page: int = Query(50),
              sort: Literal["order", "fidelity"] = Query("order"), user: User = Depends(current_user)):
    """Gallery page. sort=fidelity puts the least trustworthy labels first (expert reference IoU where it
    exists, otherwise agreement with the canopy height model; chips with neither go last)."""
    if per_page not in (25, 50):
        raise HTTPException(422, "per_page must be 25 or 50")
    own_job(job_id, user)
    rows = store.job_chips(job_id)
    total = len(rows)
    vers_by = {r["chip_ref"]: store.versions(job_id, r["chip_ref"]) for r in rows}

    def fidelity(r) -> dict:
        acc = next((v for v in vers_by[r["chip_ref"]] if v["id"] == r["accepted_version_id"]), None)
        conf = ((acc or {}).get("result") or {}).get("confidence") or {}
        ra, ca = conf.get("reference_agreement") or {}, conf.get("canopy_height_agreement") or {}
        if ra.get("available"):
            return {"value": ra["cover_iou"], "basis": "expert_reference"}
        if ca.get("available") and ca.get("cover_iou") is not None:
            return {"value": ca["cover_iou"], "basis": "canopy_height_model"}
        return {"value": None, "basis": None}

    fid = {r["chip_ref"]: fidelity(r) for r in rows}
    if sort == "fidelity":
        rows = sorted(rows, key=lambda r: (fid[r["chip_ref"]]["value"] is None, fid[r["chip_ref"]]["value"] or 0))
    rows = rows[(page - 1) * per_page: page * per_page]
    items = []
    for r in rows:
        vers = vers_by[r["chip_ref"]]
        g = ctx.georef[r["sha"]]
        items.append({
            "chip_ref": r["chip_ref"], "aoi_fraction": r["aoi_fraction"], "accepted_version_id": r["accepted_version_id"],
            "centroid_lonlat": g["centroid_lonlat"], "gsd_m": g["gsd_m"], "native_gsd_m": g.get("native_gsd_m", g["gsd_m"]),
            "imagery_source": (g.get("source") or {}).get("label") or (g.get("source") or {}).get("dataset"),
            "ecoregion": g.get("biome_name"), "fidelity": fid[r["chip_ref"]],
            "raw_url": _img_url(job_id, None, r["chip_ref"], 768),
            "versions": [{
                "id": v["id"], "source": v["source"], "variant": v["variant"], "run_id": v["run_id"], "created_at": v["created_at"],
                "provenance": v["provenance"],
                "image_url": _img_url(job_id, v["id"], r["chip_ref"], 768),
                "thumb_url": _img_url(job_id, v["id"], r["chip_ref"], 384),
                "activity_data": (v["result"] or {}).get("activity_data"),
                "reference_agreement": ((v["result"] or {}).get("confidence") or {}).get("reference_agreement"),
                "canopy_height_agreement": ((v["result"] or {}).get("confidence") or {}).get("canopy_height_agreement"),
                "measurement": {k: (v["result"] or {}).get("measurement", {}).get(k) for k in ("status", "total_agb_t", "individual_tree_pathway", "cluster_pathway")}
                if v["result"] else None,
            } for v in vers],
        })
    return {"page": page, "per_page": per_page, "total": total, "pages": max(1, (total + per_page - 1) // per_page),
            "sort": sort, "items": items}


class RelabelIn(BaseModel):
    chip_refs: list[str] = Field(min_length=1, max_length=MAX_RELABEL_CHIPS)
    variants: list[str] = Field(min_length=1, max_length=3)


@app.post("/v1/jobs/{job_id}/relabel", status_code=202)
def relabel(job_id: str, body: RelabelIn, user: User = Depends(current_user)):
    job = own_job(job_id, user)
    if job["state"] != "complete":
        raise HTTPException(409, "Relabelling is available once the project is complete")
    known = {r["chip_ref"] for r in store.job_chips(job_id)}
    bad = [c for c in body.chip_refs if c not in known]
    if bad:
        raise HTTPException(422, f"chips not in this project: {bad[:3]}")
    badv = [v for v in body.variants if v not in VARIANTS]
    if badv:
        raise HTTPException(422, f"unknown variants: {badv}")
    run = store.create_run(job_id, user.uid, {"chip_refs": sorted(set(body.chip_refs)), "variants": list(dict.fromkeys(body.variants))})
    store.audit(user.uid, "job.relabel", run["id"], {"job": job_id, "chips": len(body.chip_refs), "variants": body.variants})
    return run


class AcceptIn(BaseModel):
    selections: dict[str, str]  # chip_ref -> version_id


@app.post("/v1/jobs/{job_id}/accept")
def accept_versions(job_id: str, body: AcceptIn, user: User = Depends(current_user)):
    own_job(job_id, user)
    if not body.selections:
        raise HTTPException(422, "no selections")
    changed = []
    for ref, vid in body.selections.items():
        v = store.get_version(vid)
        if not v or v["job_id"] != job_id or v["chip_ref"] != ref or not v["result"]:
            raise HTTPException(422, f"version {vid} is not a measured version of chip {ref}")
        store.accept_version(job_id, ref, vid)
        changed.append(f"{ref}->{v['variant'] or v['source']}")
    summary = runner.build_revision(job_id, "accepted versions: " + ", ".join(changed[:10]) + (" ..." if len(changed) > 10 else ""))
    store.audit(user.uid, "job.accept", job_id, body.selections)
    return summary


@app.get("/v1/jobs/{job_id}/evidence/{revision}")
def evidence(job_id: str, revision: int, user: User = Depends(current_user)):
    own_job(job_id, user)
    pack = ctx.jobs_dir / job_id / f"rev_{revision:03d}"
    if not (pack / "manifest.json").exists():
        raise HTTPException(404, "revision not found")
    import json as _json
    files = {}
    man = _json.loads((pack / "manifest.json").read_text())
    for e in man["artifacts"]:
        files[e["path"]] = _json.loads((pack / e["path"]).read_text())
    return {"manifest": man, "integrity": verify_pack(pack), "files": files}


@app.get("/v1/img/{job_id}/{ref}/{vid}/{size}")
def image(job_id: str, ref: str, vid: str, size: int, exp: int, sig: str):
    path = f"{API_PREFIX}/v1/img/{job_id}/{ref}/{vid}/{size}"
    if size not in (384, 768, 1536) or not check_signature(URL_SECRET, path, exp, sig):
        raise HTTPException(403, "invalid or expired image link")
    chips = {r["chip_ref"]: r for r in store.job_chips(job_id)}
    if ref not in chips:
        raise HTTPException(404)
    sha = chips[ref]["sha"]
    record = None
    if vid != "raw":
        v = store.get_version(vid)
        if not v or v["job_id"] != job_id or v["chip_ref"] != ref:
            raise HTTPException(404)
        import json as _json
        record = _json.loads(Path(v["record_path"]).read_text())
    job = store.get_job(job_id)
    out = ctx.jobs_dir / job_id / "render" / f"{ref}_{vid}_{size}.jpg"
    render_chip(ctx.chip_paths[sha], record, ctx.georef[sha], size, job["spec"]["aoi"]["coordinates"][0], out)
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
