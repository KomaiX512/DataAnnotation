"""Live SN498 dispatch from the MRV service: run the dispatch worker, turn miner artifacts into
measurement records, and pick the accepted label set per chip by inter-miner agreement.

The independent expert reference is never used to choose between miners: it is reserved for
measuring label quality afterwards.
"""
from __future__ import annotations

import json
import subprocess
import threading
from itertools import combinations
from pathlib import Path
from typing import Callable

from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid

REPO = Path(__file__).resolve().parents[2]


class DispatchError(RuntimeError):
    pass


def run_dispatch_worker(neurons_python: str, request: dict, workdir: Path,
                        on_event: Callable[[dict], None], timeout_s: float) -> dict:
    """Run ``dispatch_worker dispatch`` and stream its JSON-line events to ``on_event``."""
    workdir.mkdir(parents=True, exist_ok=True)
    req_path = workdir / "dispatch_request.json"
    req_path.write_text(json.dumps(request))
    err_path = workdir / "dispatch_worker.stderr.log"
    with err_path.open("w") as err:
        proc = subprocess.Popen([neurons_python, "-m", "mrv_engine.subnet.dispatch_worker", "dispatch",
                                 "--request", str(req_path)], cwd=str(REPO), stdout=subprocess.PIPE,
                                stderr=err, text=True)
        killer = threading.Timer(timeout_s, proc.kill)
        killer.start()
        result, fatal = None, None
        try:
            for line in proc.stdout:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") == "result":
                    result = ev
                elif ev.get("event") == "fatal":
                    fatal = ev.get("error")
                else:
                    on_event(ev)
            code = proc.wait()
        finally:
            killer.cancel()
    if result is not None:
        return result
    if fatal:
        raise DispatchError(fatal)
    raise DispatchError(f"dispatch worker exited with code {code} and no result "
                        f"(killed after {timeout_s:.0f} s?) - see {err_path.name}")


def miner_record(chip_sha: str, task: dict, miner: dict, annotations: list[dict]) -> dict:
    """A measurement record (same shape the recorded-round and reference-miner paths produce)."""
    objects = []
    for a in annotations:
        o = {"class_name": a.get("hazard_class"), "bounding_box": a.get("bounding_box")}
        if a.get("polygon"):
            o["polygon"] = a["polygon"]
        if a.get("confidence") is not None:
            o["confidence"] = a["confidence"]
        objects.append(o)
    return {"image_id": chip_sha, "objects": objects, "tree_count": len(objects),
            "aggregation_method": "live_sn498_single_miner",
            "miner_contribution_scores": {str(miner["uid"]): 1.0},
            "miner_uid": miner["uid"], "miner_hotkey": miner["hotkey"],
            "source_model_version": miner.get("model_version"), "task_id": task["task_id"],
            "batch_id": task["batch_id"], "annotations_uri": miner.get("annotations_uri"),
            "artifact_sha256": miner.get("artifact_sha256"), "chain_block": task.get("block"),
            "gateway_uid": task.get("gateway_uid")}


def _union(record: dict):
    polys = []
    for o in record.get("objects", []):
        pts = o.get("polygon")
        if pts and len(pts) >= 3:
            g = Polygon(pts)
        elif o.get("bounding_box"):
            g = box(*o["bounding_box"])
        else:
            continue
        if not g.is_valid:
            g = make_valid(g)
        if not g.is_empty:
            polys.append(g)
    return unary_union(polys) if polys else None


def iou(a, b) -> float:
    if a is None and b is None:
        return 1.0
    if a is None or b is None:
        return 0.0
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else 1.0


def select_by_agreement(records: dict[int, dict]) -> tuple[int, dict]:
    """Choose the miner whose crown cover agrees most with the other miners (mean pairwise IoU).

    Returns (uid, detail). With one miner there is nothing to compare and that is stated.
    Ties go to the lowest UID so the choice is deterministic.
    """
    uids = sorted(records)
    if len(uids) == 1:
        return uids[0], {"miners": 1, "method": "single_miner", "pairwise_iou": {}}
    shapes = {u: _union(records[u]) for u in uids}
    pair = {f"{a}-{b}": round(iou(shapes[a], shapes[b]), 4) for a, b in combinations(uids, 2)}
    mean = {u: sum(v for k, v in pair.items() if str(u) in k.split("-")) / (len(uids) - 1) for u in uids}
    best = max(uids, key=lambda u: (round(mean[u], 6), -u))
    models = {records[u].get("source_model_version") for u in uids}
    return best, {"miners": len(uids), "method": "max_mean_pairwise_cover_iou", "pairwise_iou": pair,
                  "mean_iou": {str(u): round(m, 4) for u, m in mean.items()},
                  "distinct_models": len(models),
                  "independent": len(models) > 1,
                  "note": None if len(models) > 1 else
                  "All responding miners ran the same model version, so their agreement is not independent corroboration."}
