#!/usr/bin/env python3
"""Reference miner for customer relabel requests.

Runs the same model family that SN498 miners serve (restor/tcd-segformer, trained on
OAM-TCD) on selected chips and emits records in the validator export schema, so the
MRV engine can measure them exactly like subnet records.

Variants (all explicit; no hidden fallback -- a variant that cannot load fails):
  segformer_b2_standard    restor/tcd-segformer-mit-b2, p(tree) >= 0.50
  segformer_b2_high_recall restor/tcd-segformer-mit-b2, p(tree) >= 0.35, finer crown split
  segformer_b5_standard    restor/tcd-segformer-mit-b5, p(tree) >= 0.50

Instance delineation: semantic tree mask -> Euclidean distance transform -> peak markers
(min distance ~ 2 m on the ground) -> marker-controlled watershed -> polygons. This is the
standard crown-splitting approach for semantic canopy masks; it is an approximation in
dense canopy and its errors are measured against the TCD reference downstream.

Class rule (documented heuristic, mirrors the subnet's two-class output): an instance whose
equivalent-circle crown diameter exceeds 10 m is labelled group_of_trees, else ordinary_tree.

Run with .venv-neurons (torch/transformers/cv2):
  python reference_miner.py --variant segformer_b2_standard --images a.jpg b.jpg --gsd 0.1 0.1 --out out.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mrv_engine.relabel.variants import VARIANTS  # noqa: E402

GROUP_CD_M = 10.0
TILE = 1024  # inference window (pixels); TCD models were trained on 1024 px tiles


def load_model(spec: dict, device: str):
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    proc = AutoImageProcessor.from_pretrained(spec["model"])
    model = SegformerForSemanticSegmentation.from_pretrained(spec["model"]).to(device).eval()
    weights = sum(p.numel() for p in model.parameters())
    return proc, model, weights


@torch.no_grad()
def tree_probability(img: np.ndarray, proc, model, device: str) -> np.ndarray:
    h, w = img.shape[:2]
    prob = np.zeros((h, w), np.float32)
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            tile = img[y:y + TILE, x:x + TILE]
            inp = proc(images=Image.fromarray(tile), return_tensors="pt").to(device)
            logits = model(**inp).logits
            logits = torch.nn.functional.interpolate(logits, size=tile.shape[:2], mode="bilinear", align_corners=False)
            prob[y:y + tile.shape[0], x:x + tile.shape[1]] = torch.softmax(logits, 1)[0, 1].float().cpu().numpy()
    return prob


def delineate(prob: np.ndarray, threshold: float, gsd_m: float, min_peak_m: float) -> list[dict]:
    mask = prob >= threshold
    mask = ndimage.binary_opening(mask, iterations=2)
    min_px = max(3, int(round(min_peak_m / gsd_m)))
    dist = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(dist, min_distance=min_px, labels=ndimage.label(mask)[0], exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-dist, markers, mask=mask)
    min_area_px = (1.0 / gsd_m) ** 2  # drop instances < 1 m2
    objs = []
    for lab in range(1, labels.max() + 1):
        inst = (labels == lab).astype(np.uint8)
        area_px = int(inst.sum())
        if area_px < min_area_px:
            continue
        cnts, _ = cv2.findContours(inst, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.0, True)
        if len(c) < 3:
            continue
        poly = c[:, 0, :].astype(float).tolist()
        cd_m = 2 * math.sqrt(area_px * gsd_m ** 2 / math.pi)
        mean_p = float(prob[inst.astype(bool)].mean())
        ys, xs = np.nonzero(inst)
        objs.append({
            "accepted_hazard_class": "group_of_trees" if cd_m > GROUP_CD_M else "ordinary_tree",
            "fused_polygon": poly,
            "fused_bounding_box": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
            "area": float(area_px),
            # mean per-pixel softmax inside the instance: a real model score, NOT a calibrated probability
            "confidence": round(mean_p, 4),
        })
    return objs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--gsd", nargs="+", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if len(args.gsd) != len(args.images):
        raise SystemExit("--gsd must give one value per image")
    spec = VARIANTS[args.variant]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    proc, model, n_params = load_model(spec, device)
    records = []
    for path, gsd in zip(args.images, args.gsd):
        data = Path(path).read_bytes()
        img = np.asarray(Image.open(path).convert("RGB"))
        t = time.time()
        objs = delineate(tree_probability(img, proc, model, device), spec["threshold"], gsd, spec["min_peak_m"])
        records.append({
            "image_id": hashlib.sha256(data).hexdigest(),
            "objects": objs,
            "tree_count": len(objs),
            "aggregation_method": f"reference_miner:{args.variant}",
            "miner_contribution_scores": {f"reference:{args.variant}": 1.0},
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "inference_seconds": round(time.time() - t, 2),
        })
        print(f"  {Path(path).name[:12]} objects={len(objs)} {time.time() - t:.1f}s", file=sys.stderr, flush=True)
    Path(args.out).write_text(json.dumps({
        "schema": "canopy.reference_miner_output.v1",
        "variant": args.variant, "spec": spec, "device": device, "model_parameters": n_params,
        "torch": torch.__version__, "elapsed_seconds": round(time.time() - t0, 2),
        "provenance_note": "Executed by Canopy reference miner, not dispatched to SN498 testnet miners.",
        "records": records}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
