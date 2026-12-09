"""Job orchestrator: a typed plan executed stage by stage, with every state persisted so a
customer can close the tab and return (spec A1, section 7 job lifecycle).

Stages are real work with real timestamps. Nothing is delayed to look busy, and nothing is
skipped silently: a stage that cannot produce evidence ends the job as
insufficient_evidence or failed with the reason recorded.

Subnet stage, two modes chosen by the developer at confirmation:
- recorded: customer chips are matched to crown labels SN498 testnet miners produced in recorded
  validator rounds (round timestamp, validator version, miner UID/hotkey, audit hash).
- live: chips are staged in the subnet's R2 bucket and sent to serving SN498 miners as
  AnnotationTasks by the dispatch gateway (validator hotkey); every miner's label set becomes a
  version and the accepted one is chosen by inter-miner agreement, never by the reference.
Relabel requests run on Canopy reference miners and say so.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from pyproj import Geod
from shapely.geometry import Polygon, shape
from shapely.validation import make_valid

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from mrv_engine.evaluate_dataset import load_subnet_records  # noqa: E402
from mrv_engine.science import allometry as al  # noqa: E402
from mrv_engine.science.measure import ENGINE_VERSION, ChipInputs, SharedShocks, measure_chip  # noqa: E402
from mrv_engine.service import capabilities as caps  # noqa: E402
from mrv_engine.service.evidence import build_manifest, canonical_json, sha256_bytes, sha256_file, write_artifact  # noqa: E402
from mrv_engine.service.store import Store  # noqa: E402
from mrv_engine.agent.contract_agent import AgentError, CatalogTools, agent_config_from_env, run_contract_agent  # noqa: E402
from mrv_engine.subnet.live import miner_record, run_dispatch_worker, select_by_agreement  # noqa: E402
from mrv_engine.subnet.staging import r2_config_from_env, stage_chips  # noqa: E402
from mrv_engine.imagery.acquire import Acquirer, ImageryError, Registry, provider_from_env, sources_for  # noqa: E402
from mrv_engine.imagery.sources import CHIP_M, SOURCE_BY_ID  # noqa: E402
from mrv_engine.height.meta_chm import fetch_chm_window  # noqa: E402

log = logging.getLogger("canopy.runner")
GEOD = Geod(ellps="WGS84")
MAX_AOI_HA = 2000.0
MAX_CHIPS_PER_JOB = 60
MAX_RELABEL_CHIPS = 50
MIN_CHIP_OVERLAP = 0.02  # ignore slivers: < 2% of a chip inside the AOI
LIVE_MAX_MINERS = int(os.getenv("MRV_LIVE_MAX_MINERS", "8"))


def live_miner_timeout_s(n_chips: int) -> float:
    """Per-miner response window: download + SegFormer inference is ~3 s/chip on the reference GPU."""
    return float(min(600, 90 + 8 * n_chips))


@dataclass
class Context:
    private: Path
    dataset_root: Path
    jobs_dir: Path
    neurons_python: str

    @classmethod
    def from_env(cls) -> "Context":
        return cls(
            private=Path(os.getenv("MRV_PRIVATE_DIR", REPO / "artifacts/mrv_private")),
            dataset_root=Path(os.getenv("MRV_DATASET_ROOT", REPO / "artifacts/commercial_dataset/climate_mrv")),
            jobs_dir=Path(os.getenv("MRV_JOBS_DIR", REPO / "artifacts/mrv_jobs")),
            neurons_python=os.getenv("MRV_NEURONS_PYTHON", str(REPO / ".venv-neurons/bin/python")),
        )

    def load(self) -> None:
        self.georef = json.loads((self.private / "georef_sidecar.json").read_text())["chips"]
        self.reference = json.loads((self.private / "tcd_ref/tcd_reference.json").read_text())["chips"]
        self.calibration = json.loads((self.private / "calibration.json").read_text())
        self.catalog = json.loads((self.private / "catalog_public.json").read_text())
        self.ref_to_sha = json.loads((self.private / "catalog_private_map.json").read_text())
        self.subnet_records = load_subnet_records(self.dataset_root)
        self.crown_area_log_sd = float(self.calibration["cover_log_ratio"]["robust_sd"])
        # Imagery comes from the engine's own content-addressed store (mrv_engine/freeze_chips.py), never from
        # the validator's export folders, which are rewritten on every round.
        self.chip_paths = {p.stem: p for p in (self.private / "chips").glob("*.jpg")}
        missing = set(self.ref_to_sha.values()) - set(self.chip_paths)
        if missing:
            raise RuntimeError(f"{len(missing)} catalog chips are missing from {self.private / 'chips'}; "
                               "run mrv_engine/freeze_chips.py")
        self.chip_index = [(f["chip_ref"], Polygon(f["footprint"]), f["area_ha"], s["site_id"])
                           for s in self.catalog["sites"] for f in s["chips"]]
        self.calibration_sha256 = sha256_file(self.private / "calibration.json")
        # Chips acquired from Earth Engine for earlier contracts (same content-addressed store; reused by later ones).
        self.acquired_chips_dir = self.private / "chips"  # same content-addressed store as the catalog
        self.acquired = Registry(self.private / "acquired/registry.json")
        for ref, rec in self.acquired.chips.items():
            self.register_acquired(ref, rec)

    def register_acquired(self, ref: str, rec: dict) -> None:
        sha = rec["content_sha256"]
        path = self.acquired_chips_dir / f"{sha}.jpg"
        if path.exists():
            self.georef[sha] = rec
            self.ref_to_sha[ref] = sha
            self.chip_paths[sha] = path


def geodesic_ha(poly: Polygon) -> float:
    return abs(GEOD.geometry_area_perimeter(poly)[0]) / 1e4


def validate_aoi(geom: dict) -> Polygon:
    if not isinstance(geom, dict) or geom.get("type") != "Polygon":
        raise ValueError("aoi must be a GeoJSON Polygon")
    poly = shape(geom)
    if not poly.is_valid:
        poly = make_valid(poly)
        if poly.geom_type != "Polygon":
            raise ValueError("aoi polygon is self-intersecting and cannot be repaired to a single polygon")
    lon_ok = all(-180 <= x <= 180 and -85 <= y <= 85 for x, y in poly.exterior.coords)
    if not lon_ok:
        raise ValueError("aoi coordinates must be lon/lat (EPSG:4326)")
    ha = geodesic_ha(poly)
    if ha < 0.01:
        raise ValueError("aoi is smaller than 0.01 ha")
    if ha > MAX_AOI_HA:
        raise ValueError(f"aoi is {ha:.0f} ha; the per-job budget limit is {MAX_AOI_HA:.0f} ha")
    return poly


def _stage(stages: list, key: str, status: str, detail=None) -> list:
    now = time.time()
    for s in stages:
        if s["key"] == key:
            if status == "running":
                s["started_at"] = now
            if status in ("done", "failed", "skipped", "insufficient"):
                s["finished_at"] = now
                s["started_at"] = s["started_at"] or now
            s["status"] = status
            if detail is not None:
                s["detail"] = detail
    return stages


class Runner:
    def __init__(self, ctx: Context, store: Store):
        self.ctx, self.store = ctx, store
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._planner: Optional[threading.Thread] = None
        self.imagery = provider_from_env()  # Earth Engine (None when not configured); replaceable in tests
        self.tools = CatalogTools(ctx.catalog, MAX_AOI_HA, geodesic_ha, imagery=lambda poly: sources_for(self.imagery, poly))
        self.agent_runner = run_contract_agent
        self.stager = stage_chips  # replaceable in tests
        self.dispatcher = run_dispatch_worker  # replaceable in tests
        self.chm_fetcher = fetch_chm_window  # replaceable in tests

    # ---------------------------------------------------------------- loop
    def start(self) -> None:
        n = self.store.requeue_interrupted()
        if n:
            log.warning("re-queued %d interrupted jobs/runs", n)
        self._thread = threading.Thread(target=self._loop, name="canopy-runner", daemon=True)
        self._thread.start()
        # Planning (LLM calls, seconds to a minute) runs on its own thread so it never blocks measurement.
        self._planner = threading.Thread(target=self._plan_loop, name="canopy-planner", daemon=True)
        self._planner.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self.store.next_queued_job()
            if job:
                self._safe(self.process_job, job, self.store.set_job)
                continue
            run = self.store.next_queued_run()
            if run:
                self._safe(self.process_run, run, self.store.set_run)
                continue
            self._stop.wait(1.0)

    def _plan_loop(self) -> None:
        while not self._stop.is_set():
            job = self.store.next_planning_job()
            if job:
                self._safe(self.process_planning, job, self.store.set_job)
                continue
            self._stop.wait(0.5)

    def _ev(self, jid: str, kind: str, title: str, body=None) -> None:
        self.store.add_event(jid, kind, title, body)

    # ---------------------------------------------------------------- contract planning (agent)
    def process_planning(self, job: dict) -> None:
        jid, spec, st = job["id"], job["spec"], job["stages"]
        api_key, model = agent_config_from_env()
        self.store.set_job(jid, stages=_stage(st, "agent", "running", {"model": model}))
        self._ev(jid, "stage", "Contract agent started", {"model": model})
        t0 = time.time()
        try:
            res = self.agent_runner(brief=spec["brief"], location=spec.get("location"), product_hint=spec.get("product_preference"),
                                    tools=self.tools, emit=lambda k, t, b=None: self._ev(jid, k, t, b),
                                    api_key=api_key, model=model)
        except AgentError as exc:
            self._ev(jid, "error", "Contract agent failed", {"error": str(exc)})
            self.store.set_job(jid, state="failed", stages=_stage(st, "agent", "failed", {"error": str(exc)}), error=str(exc))
            return
        if res.proposal is None:
            msg = "No imagery fine enough for SN498 crown labelling covers this area. " + (res.no_imagery or "")
            _stage(st, "agent", "done", {"model": res.model, "turns": res.turns, "outcome": "no_suitable_imagery",
                                         "seconds": round(time.time() - t0, 1)})
            self.store.set_job(jid, state="insufficient_evidence", stages=st, error=msg.strip())
            return
        spec = {**spec, "proposal": res.proposal, "agent": {"model": res.model, "turns": res.turns, "usage": res.usage,
                                                            "seconds": round(time.time() - t0, 1)}}
        _stage(st, "agent", "done", {"model": res.model, "turns": res.turns, "sites": res.proposal["site_ids"],
                                     "seconds": round(time.time() - t0, 1)})
        self.store.set_job(jid, state="awaiting_confirmation", spec=spec, stages=_stage(st, "confirmation", "running"))
        self._ev(jid, "stage", "Waiting for you to confirm the area and scope", None)

    def _safe(self, fn, item, setter) -> None:
        try:
            fn(item)
        except Exception as exc:  # recorded on the job; never swallowed
            log.error("%s failed: %s", item["id"], traceback.format_exc())
            stages = item["stages"]
            for s in stages:
                if s["status"] == "running":
                    s["status"] = "failed"; s["finished_at"] = time.time()
            setter(item["id"], state="failed", stages=stages, error=f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- job plan
    def process_job(self, job: dict) -> None:
        jid, spec, st = job["id"], job["spec"], job["stages"]
        ok, missing = caps.check_product(spec["product"])
        if not ok:
            _stage(st, "coverage", "failed", {"unsupported_capabilities": missing})
            self.store.set_job(jid, state="failed", stages=st,
                               error="Unsupported request: " + "; ".join(missing))
            return

        aoi = validate_aoi(spec["aoi"])
        if (spec.get("imagery") or {}).get("mode") == "acquire":
            if not self._acquire(jid, st, aoi, spec):
                return
        elif not self._catalog_coverage(jid, st, aoi):
            return

        # -- staging + subnet labels
        if spec.get("subnet_mode", "recorded") == "live":
            if not self._live_subnet(jid, st):
                return
        elif not self._recorded_subnet(jid, st):
            return
        self._finish(jid, st)

    def _acquire(self, jid: str, st: list, aoi: Polygon, spec: dict) -> bool:
        """Fetch high-resolution chips for the AOI from Earth Engine, then their canopy-height windows."""
        im = spec["imagery"]
        src = SOURCE_BY_ID[im["source_id"]]
        self.store.set_job(jid, stages=_stage(st, "acquisition", "running", {"source": src["id"], "native_gsd_m": src["gsd_m"]}))
        self._ev(jid, "stage", f"Acquiring {src['label']} imagery ({src['gsd_m']} m) from Google Earth Engine", {"source": src["id"]})
        if self.imagery is None:
            return self._fail(jid, st, "acquisition", "Earth Engine is not configured on the MRV service.")
        acq = Acquirer(self.imagery, self.ctx.acquired_chips_dir, self.ctx.acquired)
        try:
            res = acq.acquire(aoi, src["id"], im.get("ecoregion") or {}, lambda k, t, b=None: self._ev(jid, k, t, b))
        except ImageryError as exc:
            return self._fail(jid, st, "acquisition", str(exc), state="insufficient_evidence")
        heights = 0
        for ref, rec, _ in res["chips"]:
            self.ctx.register_acquired(ref, rec)
            out = self.ctx.private / "chm" / f"{rec['content_sha256']}.tif"
            if not out.exists():
                try:
                    h = self.chm_fetcher(rec, self.ctx.private / "chm")
                except Exception as exc:  # recorded per chip; the chip is measured without heights
                    h = {"status": "error", "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}
                self._ev(jid, "acquire", f"Canopy height window for {ref}: {h.get('status')}"
                         + (f", p95 {h['p95_m']:.1f} m" if h.get("p95_m") is not None else ""), {"chip_ref": ref, **h})
            heights += out.exists()
        for ref, rec, frac in res["chips"]:
            self.store.add_job_chip(jid, ref, rec["content_sha256"], frac)
        aoi_ha = geodesic_ha(aoi)
        detail = {"source": src["id"], "source_label": src["label"], "native_gsd_m": src["gsd_m"], "served_gsd_m": 0.1,
                  "chips": len(res["chips"]), "reused_from_cache": res["reused"], "skipped_empty": len(res["skipped"]),
                  "downloaded_mb": round(res["fetched_bytes"] / 1e6, 2), "with_canopy_height": heights,
                  "license": src["license"], "attribution": src["attribution"]}
        self.store.set_job(jid, stages=_stage(st, "acquisition", "done", detail))
        # frac is each grid cell's share inside the AOI on the chip grid; cells skipped as no-data or below the
        # minimum overlap are not counted, so this is the share of the area the measured imagery actually covers.
        covered_ha = sum(frac for _, _, frac in res["chips"]) * CHIP_M * CHIP_M / 1e4
        _stage(st, "coverage", "done", {"chips": len(res["chips"]), "aoi_ha": round(aoi_ha, 2), "source": src["id"],
                                        "imagery_covered_ha": round(covered_ha, 2),
                                        "imagery_coverage_percent": round(min(100.0, 100 * covered_ha / aoi_ha), 1) if aoi_ha else 0.0})
        self.store.set_job(jid, stages=st)
        self._ev(jid, "stage", f"Imagery ready: {len(res['chips'])} chips ({res['reused']} reused, "
                               f"{res['fetched_bytes'] / 1e6:.1f} MB downloaded)", detail)
        return True

    def _fail(self, jid: str, st: list, stage: str, msg: str, state: str = "failed") -> bool:
        self._ev(jid, "error", msg, None)
        self.store.set_job(jid, state=state, stages=_stage(st, stage, "failed" if state == "failed" else "insufficient", {"error": msg}),
                           error=msg)
        return False

    def _catalog_coverage(self, jid: str, st: list, aoi: Polygon) -> bool:
        if any(s["key"] == "acquisition" for s in st):
            _stage(st, "acquisition", "skipped", {"reason": "Imagery comes from the Canopy UAV catalog."})
        self.store.set_job(jid, stages=_stage(st, "coverage", "running"))
        hits = []
        for ref, fp, area_ha, site in self.ctx.chip_index:
            if not fp.intersects(aoi):
                continue
            frac = geodesic_ha(fp.intersection(aoi)) / max(area_ha, 1e-9)
            if frac >= MIN_CHIP_OVERLAP:
                hits.append((ref, frac, site))
        hits.sort(key=lambda h: -h[1])
        if not hits:
            self._ev(jid, "error", "No catalog imagery intersects this area", None)
            _stage(st, "coverage", "insufficient", {"chips": 0, "reason": "No imagery in the Canopy catalog intersects this AOI."})
            self.store.set_job(jid, state="insufficient_evidence", stages=st,
                               error="No imagery available for this area. Missing imagery is not evidence of absence.")
            return False
        if len(hits) > MAX_CHIPS_PER_JOB:
            _stage(st, "coverage", "failed", {"chips": len(hits), "limit": MAX_CHIPS_PER_JOB})
            self.store.set_job(jid, state="failed", stages=st, error=f"AOI covers {len(hits)} chips; limit is {MAX_CHIPS_PER_JOB}.")
            return False
        for ref, frac, _ in hits:
            self.store.add_job_chip(jid, ref, self.ctx.ref_to_sha[ref], round(frac, 4))
        covered = sum(geodesic_ha(fp.intersection(aoi)) for r, fp, _, _ in self.ctx.chip_index if r in {h[0] for h in hits})
        self.store.set_job(jid, stages=_stage(st, "coverage", "done", {
            "chips": len(hits), "aoi_ha": round(geodesic_ha(aoi), 2), "imagery_covered_ha": round(covered, 2),
            "imagery_coverage_percent": round(100 * covered / geodesic_ha(aoi), 1),
            "sites": sorted({h[2] for h in hits})}))
        self._ev(jid, "stage", f"Coverage: {len(hits)} imagery chips intersect the area", {"chips": len(hits), "sites": sorted({h[2] for h in hits})})
        return True

    def _finish(self, jid: str, st: list) -> None:
        # -- validation + measurement (per accepted version)
        self.store.set_job(jid, stages=_stage(st, "validation", "running"))
        self.store.set_job(jid, stages=_stage(st, "measurement", "running"))
        for v in self.store.versions(jid):
            self.measure_version(jid, v)
        self._ev(jid, "stage", "Validating labels (expert reference where it exists, canopy height model everywhere) and measuring", None)
        summary = self.build_revision(jid, "initial evidence pack")
        self._ev(jid, "stage", f"Evidence pack revision {summary['revision']} written", {"merkle_root": summary["merkle_root"]})
        _stage(st, "validation", "done", summary["validation"])
        _stage(st, "measurement", "done" if summary["measurement"]["status"] != "insufficient_evidence" else "insufficient",
               {"status": summary["measurement"]["status"]})
        self.store.set_job(jid, stages=_stage(st, "packaging", "done", {"revision": summary["revision"], "merkle_root": summary["merkle_root"]}))
        self.store.set_job(jid, state="complete")

    def _recorded_subnet(self, jid: str, st: list) -> bool:
        if any(s["key"] == "staging" for s in st):
            _stage(st, "staging", "skipped", {"reason": "Replay of recorded SN498 rounds: miners already labelled these chips; nothing to upload."})
            self.store.set_job(jid, stages=st)
            self._ev(jid, "stage", "Staging skipped: replaying recorded SN498 rounds (no upload needed)", None)
        # -- subnet labels (recorded SN498 rounds)
        self.store.set_job(jid, stages=_stage(st, "subnet", "running"))
        frozen = self.ctx.jobs_dir / jid / "records"
        frozen.mkdir(parents=True, exist_ok=True)
        labelled, pending = 0, []
        for row in self.store.job_chips(jid):
            recs = self.ctx.subnet_records.get(row["sha"])
            if not recs:
                pending.append(row["chip_ref"])
                continue
            rec = recs[-1]
            data = canonical_json(rec)
            rpath = frozen / f"{sha256_bytes(data)}.json"
            rpath.write_bytes(data)
            prov = {"mode": "recorded_testnet_round", "batch_id": rec.get("_batch_id"), "round_timestamp": rec.get("timestamp"),
                    "validator_version": rec.get("validator_version"), "aggregation_method": rec.get("aggregation_method"),
                    "miner_uids": sorted((rec.get("miner_contribution_scores") or {}).keys()),
                    "chosen_uid": rec.get("chosen_uid"), "audit_hash": rec.get("audit_hash"),
                    "source_model_version": rec.get("source_model_version"),
                    "single_miner_fallback": len(rec.get("miner_contribution_scores") or {}) < 2,
                    "record_sha256": sha256_bytes(data), "earlier_rounds": len(recs) - 1}
            vid = self.store.add_version(jid, row["chip_ref"], "subnet_recorded", None, None, str(rpath), prov)
            self.store.accept_version(jid, row["chip_ref"], vid)
            labelled += 1
            self._ev(jid, "subnet_record", f"{row['chip_ref']}: {len(rec.get('objects') or [])} crowns from miner UID {rec.get('chosen_uid')} ({rec.get('_batch_id')})",
                     {"chip_ref": row["chip_ref"], "batch_id": rec.get("_batch_id"), "round_timestamp": rec.get("timestamp"),
                      "chosen_uid": rec.get("chosen_uid"), "single_miner": prov["single_miner_fallback"], "record_sha256": prov["record_sha256"]})
        detail = {"mode": "recorded_testnet_round", "labelled_chips": labelled, "awaiting_subnet": pending,
                  "note": "Crown labels from recorded SN498 testnet validator rounds."}
        if labelled == 0:
            self.store.set_job(jid, state="insufficient_evidence", stages=_stage(st, "subnet", "insufficient", detail),
                               error="No chip in this AOI has been labelled by the subnet yet.")
            return False
        self.store.set_job(jid, stages=_stage(st, "subnet", "done", detail))
        return True

    def _live_subnet(self, jid: str, st: list) -> bool:
        cfg, errs = r2_config_from_env()
        if not cfg:
            raise RuntimeError("live dispatch needs the subnet R2 bucket: " + "; ".join(errs))
        rows = self.store.job_chips(jid)
        footprints = {ref: list(fp.exterior.coords) for ref, fp, _, _ in self.ctx.chip_index}
        chips = [{"chip_ref": r["chip_ref"], "path": str(self.ctx.chip_paths[r["sha"]]), "sha256": r["sha"],
                  "gsd_m": self.ctx.georef[r["sha"]]["gsd_m"], "footprint": footprints.get(r["chip_ref"])} for r in rows]
        self.store.set_job(jid, stages=_stage(st, "staging", "running", {"chips": len(chips), "bucket": cfg.bucket}))
        self._ev(jid, "stage", f"Staging {len(chips)} chips in the subnet bucket for miners", {"bucket": cfg.bucket})
        staged = self.stager(jid, chips, cfg, emit=lambda k, t, b: self._ev(jid, k, t, b))
        man = staged["manifest"]
        self.store.set_job(jid, stages=_stage(st, "staging", "done", {
            "bucket": cfg.bucket, "prefix": man["prefix"], "objects": len(man["chips"]),
            "total_bytes": man["total_bytes"], "manifest_sha256": staged["manifest_sha256"],
            "presigned_ttl_s": man["presigned_ttl_s"]}))

        self.store.set_job(jid, stages=_stage(st, "subnet", "running", {"mode": "live_sn498"}))
        timeout = live_miner_timeout_s(len(chips))
        req = {"job_id": jid, "timeout_s": timeout, "max_miners": LIVE_MAX_MINERS,
               "images": [{"chip_ref": r["chip_ref"], "url": staged["image_urls"][r["chip_ref"]],
                           "width": self.ctx.georef[r["sha"]]["width"], "height": self.ctx.georef[r["sha"]]["height"]}
                          for r in rows]}
        unreachable = []

        def on_event(ev: dict) -> None:
            k = ev.get("event")
            if k == "metagraph":
                self._ev(jid, "stage", f"Synced SN498 metagraph on chain at block {ev['block']}: {ev['serving']} miner axons advertised",
                         {"block": ev["block"], "neurons": ev["neurons"], "gateway_uid": ev["gateway_uid"], "sdk": ev.get("bittensor")})
            elif k == "ping" and not ev.get("reachable"):
                unreachable.append(ev["uid"])
            elif k == "ping":
                self._ev(jid, "subnet_dispatch", f"Miner UID {ev['uid']} is online", {"uid": ev["uid"], "hotkey": ev["hotkey"]})
            elif k == "sent":
                self._ev(jid, "subnet_dispatch", f"Sent {ev['images']} images to miner UID {ev['uid']} (task {ev['task_id']})",
                         {"uid": ev["uid"], "task_id": ev["task_id"]})
            elif k == "response" and ev.get("ok"):
                self._ev(jid, "subnet_record", f"Miner UID {ev['uid']} returned {ev['objects']} crowns for {ev['images']} chips in {ev['elapsed_s']} s; artifact passed validator checks",
                         {k2: ev.get(k2) for k2 in ("uid", "annotations_uri", "model_version", "missing", "elapsed_s")})
            elif k == "response":
                self._ev(jid, "warning", f"Miner UID {ev['uid']} gave no usable labels", {"error": ev.get("error")})

        result = self.dispatcher(self.ctx.neurons_python, req, self.ctx.jobs_dir / jid / "dispatch", on_event, timeout + 240)
        if unreachable:
            self._ev(jid, "stage", f"{len(unreachable)} advertised miner axons did not answer and were skipped", {"uids": sorted(unreachable)})
        ok = [m for m in result["miners"] if m.get("ok")]
        failures = [{"uid": m["uid"], "error": m.get("error")} for m in result["miners"] if not m.get("ok")]
        if not ok:
            raise RuntimeError("No SN498 miner returned a valid label set: " +
                               "; ".join(f"UID {f['uid']}: {f['error']}" for f in failures))

        frozen = self.ctx.jobs_dir / jid / "records"
        frozen.mkdir(parents=True, exist_ok=True)
        labelled, pending, models = 0, [], set()
        for row in rows:
            recs = {m["uid"]: miner_record(row["sha"], result, m, m["records"][row["chip_ref"]]["annotations"])
                    for m in ok if row["chip_ref"] in (m.get("records") or {})}
            if not recs:
                pending.append(row["chip_ref"])
                continue
            best, agree = select_by_agreement(recs)
            for uid, rec in sorted(recs.items()):
                models.add(rec.get("source_model_version"))
                data = canonical_json(rec)
                rpath = frozen / f"{sha256_bytes(data)}.json"
                rpath.write_bytes(data)
                prov = {"mode": "live_sn498", "task_id": result["task_id"], "batch_id": result["batch_id"],
                        "chain_block": result.get("block"), "gateway_uid": result.get("gateway_uid"),
                        "miner_uid": uid, "miner_hotkey": rec["miner_hotkey"], "source_model_version": rec["source_model_version"],
                        "annotations_uri": rec["annotations_uri"], "artifact_sha256": rec["artifact_sha256"],
                        "record_sha256": sha256_bytes(data), "selected_by_agreement": uid == best, "agreement": agree}
                vid = self.store.add_version(jid, row["chip_ref"], "subnet_live", f"uid{uid}", None, str(rpath), prov)
                if uid == best:
                    self.store.accept_version(jid, row["chip_ref"], vid)
            labelled += 1
            why = ("only one miner answered" if agree["miners"] == 1 else
                   f"highest mean agreement with the other {agree['miners'] - 1} miners")
            self._ev(jid, "subnet_record", f"{row['chip_ref']}: using miner UID {best} ({len(recs[best]['objects'])} crowns): {why}",
                     {"chip_ref": row["chip_ref"], "accepted_uid": best, **agree})
        detail = {"mode": "live_sn498", "task_id": result["task_id"], "chain_block": result.get("block"),
                  "miners_dispatched": len(result["miners"]), "miners_valid": len(ok), "failures": failures,
                  "labelled_chips": labelled, "awaiting_subnet": pending, "distinct_models": len(models),
                  "note": None if len(models) > 1 or len(ok) < 2 else
                  "All responding miners ran the same model version: their agreement is not independent corroboration."}
        if labelled == 0:
            self.store.set_job(jid, state="insufficient_evidence", stages=_stage(st, "subnet", "insufficient", detail),
                               error="Miners answered but returned no label for any chip in this area.")
            return False
        self.store.set_job(jid, stages=_stage(st, "subnet", "done", detail))
        return True

    # ---------------------------------------------------------------- measurement of one version
    def measure_version(self, jid: str, v: dict) -> dict:
        job = self.store.get_job(jid)
        spec = job["spec"]
        sha = self.ctx.ref_to_sha[v["chip_ref"]]
        rec = json.loads(Path(v["record_path"]).read_text())
        chm = self.ctx.private / "chm" / f"{sha}.tif"
        inp = ChipInputs(sha, self.ctx.georef[sha], rec, chm if chm.exists() else None,
                         self.ctx.reference.get(sha), self.ctx.private / "tcd_ref/masks" / f"{sha}.png",
                         declared_group=spec.get("declared_functional_group"), conifer_share=spec.get("conifer_share"),
                         group_source=spec.get("functional_group_source"),
                         aoi_lonlat=spec["aoi"]["coordinates"][0])
        res = measure_chip(inp, self.ctx.crown_area_log_sd, seed=0, shocks=SharedShocks.for_seed(jid), return_draws=True)
        draws = res.pop("_draws_agb_t")
        ddir = self.ctx.jobs_dir / jid / "draws"
        ddir.mkdir(parents=True, exist_ok=True)
        if draws is not None:
            np.save(ddir / f"{v['id']}.npy", draws)
        res["inputs"] = {"chm_sha256": sha256_file(chm) if chm.exists() else None,
                         "record_sha256": sha256_file(Path(v["record_path"])),
                         "calibration_sha256": self.ctx.calibration_sha256}
        self.store.set_version_result(v["id"], res)
        return res

    # ---------------------------------------------------------------- aggregation + evidence pack
    def build_revision(self, jid: str, reason: str) -> dict:
        job = self.store.get_job(jid)
        spec = job["spec"]
        chips = self.store.job_chips(jid)
        accepted = {c["chip_ref"]: self.store.get_version(c["accepted_version_id"]) for c in chips if c["accepted_version_id"]}
        results = {ref: v["result"] for ref, v in accepted.items() if v and v["result"]}

        area = sum(r["activity_data"]["measured_area_ha"] for r in results.values())
        cover_m2 = sum(r["activity_data"]["crown_cover_union_m2"] for r in results.values())
        activity = {
            "measured_area_ha": round(area, 3),
            "visible_crowns_individual": sum(r["activity_data"]["visible_crowns_individual"] for r in results.values()),
            "crown_clusters": sum(r["activity_data"]["crown_clusters"] for r in results.values()),
            "crown_cover_union_ha": round(cover_m2 / 1e4, 3),
            "crown_cover_percent": round(100 * cover_m2 / (area * 1e4), 2) if area else None,
            "stems_per_ha": None,
            "stems_per_ha_note": "Not reported: crowns are not stems; no calibrated stocking model.",
        }
        ious = [r["confidence"]["reference_agreement"]["cover_iou"] for r in results.values()
                if r["confidence"]["reference_agreement"].get("available")]
        single = sum(1 for v in accepted.values() if v["provenance"].get("single_miner_fallback"))
        chm_ious = [r["confidence"].get("canopy_height_agreement", {}).get("cover_iou") for r in results.values()]
        chm_ious = [x for x in chm_ious if x is not None]
        validation = {
            "reference": "Restor OAM-TCD expert labels (independent of SN498; not field data)" if ious else
                         "No expert reference exists for this imagery; only the canopy height check below applies",
            "canopy_height_agreement": {
                "chips": len(chm_ious), "cover_iou_mean": round(float(np.mean(chm_ious)), 4) if chm_ious else None,
                "cover_iou_min": round(float(np.min(chm_ious)), 4) if chm_ious else None,
                "reference": "Meta/WRI 1 m canopy height >= 5 m (independent sensor and model; not ground truth)",
                "what_it_predicts": "Spearman 0.52 with expert-reference IoU on 275 catalog chips; chips below 0.2 contain "
                                    "93% of the poorly labelled chips but only 21% of flagged chips are poor. Use it to rank "
                                    "chips for review, not to accept or reject them."},
            "chips_with_reference": len(ious),
            "cover_iou_mean": round(float(np.mean(ious)), 4) if ious else None,
            "cover_iou_min": round(float(np.min(ious)), 4) if ious else None,
            "network_heldout_cover_iou": self.ctx.calibration["subnet_vs_tcd_cover_iou_by_source_split"].get("test"),
            "single_miner_uncorroborated_chips": single,
            "model_score_note": "Recorded per-object confidence is constant (0.95) and is not used as a probability.",
        }

        draws = []
        for ref, v in accepted.items():
            p = self.ctx.jobs_dir / jid / "draws" / f"{v['id']}.npy"
            if p.exists():
                draws.append(np.load(p))
        m_status = "indicative_unvalidated" if draws else "insufficient_evidence"
        measurement: dict = {"status": m_status, "pools_included": ["above-ground live tree biomass"],
                             "pools_excluded": ["below-ground", "deadwood", "litter", "soil"],
                             "disclaimer": "Research estimate. Not field-validated, not verified, no credit eligibility implied."}
        if draws:
            tot = np.sum(draws, axis=0)  # shared shocks -> systematic error stays correlated across chips

            def summ(t):
                return {k: round(float(f(t)), 3) for k, f in
                        (("mean", np.mean), ("p05", lambda a: np.percentile(a, 5)), ("p50", np.median), ("p95", lambda a: np.percentile(a, 95)))}
            measurement.update({
                "agb_t": summ(tot), "agb_t_per_ha": summ(tot / area) if area else None,
                "carbon_tC": summ(tot * al.CARBON_FRACTION),
                "co2e_t": summ(tot * al.CARBON_FRACTION * al.CO2_PER_C),
                "interval": "5th-95th percentile of Monte Carlo draws",
                "uncertainty_sources": ["CHM height error (MAE 2.8 m, shared)", "crown-area error (empirical vs TCD, shared)",
                                        "allometric residual (sd 0.69 log, per tree)", "functional-group uncertainty"],
                "chips_without_height": sum(1 for r in results.values() if r["measurement"]["status"] == "insufficient_evidence"),
                "model_cards": ["jucker2017_eq7_agb_from_h_cd"],
                "carbon_fraction": al.CARBON_FRACTION, "carbon_fraction_ref": al.CARBON_FRACTION_REF,
            })
            if spec["product"] != "carbon":
                for k in ("carbon_tC", "co2e_t"):
                    measurement.pop(k)
                measurement["carbon_note"] = "Carbon conversion is reported only for the Canopy Carbon product."

        methodology = caps.methodology_mapping(spec.get("methodology") or "none", activity)
        revs = self.store.revisions(jid)
        rev_no = len(revs) + 1
        pack = self.ctx.jobs_dir / jid / f"rev_{rev_no:03d}"
        entries = [
            write_artifact(pack, "job_spec.json", {"job_id": jid, **spec}),
            write_artifact(pack, "aoi.geojson", {"type": "Feature", "geometry": spec["aoi"], "properties": {"name": spec.get("project_name")}}),
            write_artifact(pack, "crowns.geojson", {"type": "FeatureCollection", "features": [
                {**f, "properties": {**f["properties"], "chip_ref": ref}} for ref, r in results.items() for f in r["geojson"]["features"]]}),
            write_artifact(pack, "input_manifest.json", {"chips": [{
                "chip_ref": ref, "chip_sha256": self.ctx.ref_to_sha[ref], "version_id": v["id"], "source": v["source"],
                "variant": v["variant"], "provenance": v["provenance"],
                "georef": {k: self.ctx.georef[self.ctx.ref_to_sha[ref]][k] for k in ("crs", "bounds", "gsd_m", "source")},
                "inputs": (v["result"] or {}).get("inputs")} for ref, v in accepted.items()]}),
            write_artifact(pack, "chip_results.json", {ref: {k: r[k] for k in ("activity_data", "confidence", "measurement", "location")}
                                                       for ref, r in results.items()}),
            write_artifact(pack, "summary.json", {"activity_data": activity, "validation": validation, "measurement": measurement}),
            write_artifact(pack, "methodology_mapping.json", methodology),
            write_artifact(pack, "model_cards.json", {"engine_version": ENGINE_VERSION, "cards": al.model_cards(),
                                                      "height_product": json.loads((self.ctx.private / "chm/chm_product.json").read_text())}),
            write_artifact(pack, "limitations.json", {"limitations": LIMITATIONS}),
            write_artifact(pack, "rerun.json", {"command": f".venv-mrv/bin/python -m mrv_engine.service.rerun --job {jid} --revision {rev_no}",
                                                 "deterministic": True, "seed_scheme": "SharedShocks.for_seed(job_id); per-chip rng sha256(chip_sha:0)"}),
        ]
        manifest = build_manifest(entries, {"job_id": jid, "revision": rev_no, "reason": reason, "engine_version": ENGINE_VERSION,
                                            "created_at": time.time(), "supersedes": revs[-1]["manifest"]["merkle_root"] if revs else None})
        (pack / "manifest.json").write_bytes(canonical_json(manifest))
        summary = {"revision": rev_no, "reason": reason, "merkle_root": manifest["merkle_root"], "activity_data": activity,
                   "validation": validation, "measurement": measurement, "methodology": methodology}
        self.store.add_revision(jid, reason, summary, manifest)
        return summary

    # ---------------------------------------------------------------- relabel runs
    def process_run(self, run: dict) -> None:
        rid, jid, spec, st = run["id"], run["job_id"], run["spec"], run["stages"]
        _stage(st, "queued", "done")
        self.store.set_run(rid, stages=_stage(st, "inference", "running"))
        refs = spec["chip_refs"]
        shas = [self.ctx.ref_to_sha[r] for r in refs]
        images = [str(self.ctx.chip_paths[s]) for s in shas]
        gsds = [str(self.ctx.georef[s]["gsd_m"]) for s in shas]
        out_dir = self.ctx.jobs_dir / jid / "runs" / rid
        out_dir.mkdir(parents=True, exist_ok=True)
        made = []
        for i, variant in enumerate(spec["variants"]):
            _stage(st, "inference", "running", {"variant": variant, "variant_index": i + 1, "variants": len(spec["variants"]), "chips": len(refs)})
            self.store.set_run(rid, stages=st)
            out = out_dir / f"{variant}.json"
            proc = subprocess.run([self.ctx.neurons_python, str(REPO / "mrv_engine/relabel/reference_miner.py"),
                                   "--variant", variant, "--images", *images, "--gsd", *gsds, "--out", str(out)],
                                  capture_output=True, text=True, timeout=1800, cwd=str(REPO))
            if proc.returncode != 0:
                raise RuntimeError(f"reference miner {variant} failed: {proc.stderr[-600:]}")
            res = json.loads(out.read_text())
            for ref, sha, rec in zip(refs, shas, res["records"]):
                if rec["image_id"] != sha:
                    raise RuntimeError(f"reference miner returned record for wrong image ({rec['image_id'][:12]} != {sha[:12]})")
                data = canonical_json(rec)
                rpath = self.ctx.jobs_dir / jid / "records" / f"{sha256_bytes(data)}.json"
                rpath.write_bytes(data)
                prov = {"mode": "reference_miner", "variant": variant, "model": res["spec"]["hf_id"],
                        "threshold": res["spec"]["threshold"], "device": res["device"], "torch": res["torch"],
                        "record_sha256": sha256_bytes(data), "inference_seconds": rec.get("inference_seconds"),
                        "note": res["provenance_note"]}
                made.append(self.store.add_version(jid, ref, "reference_miner", variant, rid, str(rpath), prov))
        self.store.set_run(rid, stages=_stage(st, "inference", "done", {"versions_created": len(made)}))
        self.store.set_run(rid, stages=_stage(st, "validation", "running"))
        self.store.set_run(rid, stages=_stage(st, "measurement", "running"))
        for vid in made:
            self.measure_version(jid, self.store.get_version(vid))
        _stage(st, "validation", "done")
        self.store.set_run(rid, state="complete", stages=_stage(st, "measurement", "done", {"versions_measured": len(made)}))


LIMITATIONS = [
    "Crown labels: in recorded-round mode one SN498 miner per chip (single-miner fallback enabled). In live mode each responding "
    "miner's labels are kept and the accepted set is chosen by inter-miner agreement; miners running the same model are not "
    "independent corroboration.",
    "Crown quality is measured against Restor OAM-TCD expert annotations, not field data.",
    "Heights come from the Meta/WRI 1 m canopy-height model (MAE 2.8 m), acquired on a different date than the aerial imagery.",
    "Biomass uses Jucker et al. 2017 Eq.7, a global model; it is not calibrated for this site. Carbon figures are indicative only.",
    "Crown clusters are split using 1 m CHM treetops, which under-resolves dense canopy.",
    "Below-ground biomass, deadwood, litter and soil carbon are not included.",
    "Missing imagery or missing labels are reported as gaps, never as absence of trees or change.",
    "Nothing in this pack is verified. Verification is issued only by an accredited third party.",
]
