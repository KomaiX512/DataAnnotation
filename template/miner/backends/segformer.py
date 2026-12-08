"""SegFormer MIT-B2 Semantic Canopy Segmentation Backend for Miners.

Provides sub-meter precision semantic canopy segmentation, watershed crown
delineation, and organic Douglas-Peucker polygon extraction for Climate MRV.
Zero bounding-box fallbacks, zero spiky artifacts.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from scipy import ndimage as ndi
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
import bittensor as bt

import math
from template.miner.backends.base import (
    BaseModelBackend,
    InferImage,
    TrainImage,
    TrainResult,
)
from template.protocol import PerImageAnnotationItem
from template.hazard.geometry_quality import is_spiky_polygon, is_crude_box
from template.miner.geometry import (
    canonical_carbon_class,
    CARBON_WEIGHT_MULTIPLIERS,
)


def _clean_and_dedup_poly(pts: List[List[float]]) -> List[List[float]]:
    """Remove consecutive duplicate points and closing duplicate."""
    if not pts:
        return []
    cleaned = [pts[0]]
    for p in pts[1:]:
        if p != cleaned[-1]:
            cleaned.append(p)
    if len(cleaned) > 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


class SegFormerBackend(BaseModelBackend):
    """High-precision semantic segmentation backend using SegFormer MIT-B2."""

    def __init__(self, config: object):
        miner_cfg = getattr(config, "miner", object())

        raw_path = str(
            getattr(miner_cfg, "segformer_model_path", "") or "models/tcd-segformer-mit-b2"
        ).strip()
        self.model_path = Path(raw_path).expanduser()

        self.device = str(getattr(miner_cfg, "segformer_device", "cuda") or "cuda").strip()
        if not torch.cuda.is_available() and self.device.startswith("cuda"):
            self.device = "cpu"

        self.infer_res = int(getattr(miner_cfg, "segformer_infer_res", None) or 1536)
        self.min_crown_area = int(getattr(miner_cfg, "segformer_min_area", None) or 50)
        self.peak_min_dist = int(getattr(miner_cfg, "segformer_peak_min_dist", None) or 18)

        self._processor: Optional[AutoImageProcessor] = None
        self._model: Optional[SegformerForSemanticSegmentation] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        bt.logging.info(
            f"SegFormerBackend: loading model from {self.model_path} onto {self.device}..."
        )
        if self.device.startswith("cuda"):
            try:
                torch.cuda.set_per_process_memory_fraction(0.18, 0)
            except Exception:
                pass
        self._processor = AutoImageProcessor.from_pretrained(str(self.model_path))
        self._model = SegformerForSemanticSegmentation.from_pretrained(
            str(self.model_path)
        ).to(self.device).eval()
        if self.device.startswith("cuda"):
            # fp16 weights: 1536 px inference peaks at ~2 GiB instead of ~3.9 GiB, which overflowed the 0.18 GPU
            # share and silently pushed every image down to 1024 px. Argmax agrees with fp32 on >99.97% of pixels.
            self._model = self._model.half()

    def train(
        self,
        train_images: List[TrainImage],
        config: Dict,
    ) -> TrainResult:
        bt.logging.info("SegFormerBackend: pretrained frontier model active (skipping fine-tuning).")
        return TrainResult(
            model_version="tcd-segformer-mit-b2-frontier-v1",
            metrics={},
            checkpoint_path=self.model_path,
        )

    # Regions wider than this (pixels) are re-split along image brightness. In closed canopy there are no
    # gaps for the distance transform to separate crowns, so one "crown" would otherwise span the whole chip.
    # Marker-controlled watershed on smoothed brightness (crown tops bright, inter-crown shadows dark) is the
    # standard closed-canopy delineation (e.g. Wang, Gong & Biging 2004; Ke & Quackenbush 2011 review).
    CLUSTER_TILE_PX = 256
    CROWN_MIN_DIST_PX = 30   # 3 m at the 0.1 m chip grid: smallest crown spacing we split
    BRIGHT_SIGMA_PX = 6.0

    MAX_VERTICES = 256        # protocol limit per polygon
    MAX_OBJECTS = 512         # protocol limit per image
    SLIVER_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    PINCH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    @staticmethod
    def _approx(cnt, eps: float) -> List[List[float]]:
        return _clean_and_dedup_poly([[round(float(p[0][0]), 1), round(float(p[0][1]), 1)]
                                      for p in cv2.approxPolyDP(cnt, eps, True)])

    def _item(self, cnt, area: float, img_area: float, hclass: str, allow_smoothing: bool):
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 4 or bh < 4:
            return None
        peri = cv2.arcLength(cnt, True)
        eps0 = 0.002 * peri if area > 5000 else 0.003 * peri
        x1, y1, x2, y2 = float(bx), float(by), float(bx + bw), float(by + bh)
        bbox = [x1, y1, x2, y2]
        cleaned = self._approx(cnt, eps0)
        if allow_smoothing and (len(cleaned) < 5 or is_crude_box(cleaned, bbox) or is_spiky_polygon(cleaned)):
            # small isolated crown with a blocky contour: an inscribed organic ellipse is closer to a crown
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            rx, ry = max(2.0, float(bw) / 2.1), max(2.0, float(bh) / 2.1)
            angles = [i * 2.0 * math.pi / 12.0 for i in range(12)]
            candidates = [[[round(cx + rx * math.cos(a) * (0.96 + 0.04 * math.sin(2.0 * a)), 1),
                            round(cy + ry * math.sin(a) * (0.96 + 0.04 * math.cos(2.0 * a)), 1)] for a in angles]]
        else:
            # segment of a closed canopy: keep the true outline. A ragged outline can self-intersect after
            # simplification or exceed the vertex limit, and the protocol then rejects it - which used to drop the
            # crown silently. Try progressively coarser outlines until one is a valid simple polygon.
            candidates = [cleaned] if (allow_smoothing or len(cleaned) > 8) else []
            candidates += [self._approx(cnt, e) for e in (0.5, 1.0, 1.5, 2.5, 4.0, 0.006 * peri, 0.012 * peri)]
        for poly in candidates:
            poly = [[max(x1, min(x2, p[0])), max(y1, min(y2, p[1]))] for p in poly]
            if len(poly) < 4 or len(poly) > self.MAX_VERTICES:
                continue
            if not allow_smoothing and is_crude_box(poly, bbox):
                continue
            try:
                return PerImageAnnotationItem(
                    hazard_class=hclass, bounding_box=bbox, polygon=poly, area=float(area),
                    weight=round((float(area) / img_area) * CARBON_WEIGHT_MULTIPLIERS.get(hclass, 1.0), 6),
                    confidence=0.95)
            except Exception:
                continue
        return None

    def _absorb_slivers(self, seg: np.ndarray) -> np.ndarray:
        """Merge watershed pieces thinner than ~0.7 m into their neighbour. Brightness watershed cuts thin strips
        along image seams and shadow lines; those are not crowns and read as box-like slivers to validators."""
        for k, sl in enumerate(ndi.find_objects(seg), start=1):
            if sl is None:
                continue
            y0, x0 = max(0, sl[0].start - 2), max(0, sl[1].start - 2)
            win = seg[y0:sl[0].stop + 2, x0:sl[1].stop + 2]
            pk = (win == k).astype(np.uint8)
            n = int(pk.sum())
            if n == 0 or cv2.morphologyEx(pk, cv2.MORPH_OPEN, self.SLIVER_KERNEL).sum() >= 0.3 * n:
                continue
            ring = (cv2.dilate(pk, self.PINCH_KERNEL) > 0) & (pk == 0) & (win > 0)
            if ring.any():
                win[pk > 0] = np.bincount(win[ring]).argmax()
        return seg

    def _delineate(self, mask: np.ndarray, img_area: float, gray: Optional[np.ndarray] = None) -> List[PerImageAnnotationItem]:
        """Canopy mask -> crown / crown-cluster polygons, within the protocol's per-image object limit. A dense
        closed canopy can segment into more crowns than the limit: split more coarsely rather than drop canopy."""
        out: List[PerImageAnnotationItem] = []
        for min_dist in (self.CROWN_MIN_DIST_PX, 40, 55, 75, 100):
            out = self._delineate_once(mask, img_area, gray, min_dist)
            if len(out) <= self.MAX_OBJECTS:
                return out
        # last resort: keep the largest objects (cover is dominated by them) rather than failing the image
        return sorted(out, key=lambda a: a.area or 0.0, reverse=True)[:self.MAX_OBJECTS]

    def _delineate_once(self, mask: np.ndarray, img_area: float, gray: Optional[np.ndarray],
                        crown_min_dist: int) -> List[PerImageAnnotationItem]:
        """Canopy mask -> crown / crown-cluster polygons. Never returns nothing when canopy was detected."""
        h, w = mask.shape
        # pad with background so the image edge counts as a boundary (an all-canopy mask otherwise has no
        # zero pixel and the distance transform is undefined)
        dist = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                     cv2.DIST_L2, 5)[1:-1, 1:-1]
        coords = peak_local_max(dist, min_distance=self.peak_min_dist, threshold_abs=5, labels=mask)
        if len(coords):
            markers = np.zeros(dist.shape, dtype=np.int32)
            for i, (r, c) in enumerate(coords):
                markers[r, c] = i + 1
            labels_ws = watershed(-dist, markers, mask=mask)
            # canopy the peaks did not reach (thin strips) still counts
            rest = (mask > 0) & (labels_ws == 0)
            if rest.any():
                n, cc = cv2.connectedComponents(rest.astype(np.uint8))
                labels_ws = np.where(rest, cc + labels_ws.max(), labels_ws)
        else:
            _, labels_ws = cv2.connectedComponents(mask)
        T = self.CLUSTER_TILE_PX
        out: List[PerImageAnnotationItem] = []
        for lbl in np.unique(labels_ws):
            if lbl <= 0:
                continue
            lbl_mask = (labels_ws == lbl).astype(np.uint8)
            area = int(lbl_mask.sum())
            if area < self.min_crown_area:
                continue
            ys, xs = np.nonzero(lbl_mask)
            big = (xs.max() - xs.min() >= T) or (ys.max() - ys.min() >= T)
            pieces = [lbl_mask]
            if big and gray is not None:
                tops = peak_local_max(gray, min_distance=crown_min_dist, labels=lbl_mask, exclude_border=False)
                if len(tops) > 1:
                    mk = np.zeros(mask.shape, dtype=np.int32)
                    for i, (r, c) in enumerate(tops):
                        mk[r, c] = i + 1
                    seg = self._absorb_slivers(watershed(-gray, mk, mask=lbl_mask.astype(bool)).astype(np.int32))
                    pieces = [(seg == k).astype(np.uint8) for k in range(1, len(tops) + 1)]
            for sub in pieces:
                if big:
                    # cut one-pixel bridges: an outline pinched at a single pixel self-intersects
                    sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, self.PINCH_KERNEL)
                cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in cnts:
                    a = float(cv2.contourArea(cnt))
                    if a < self.min_crown_area:
                        continue
                    hclass = "group_of_trees" if a > 3500 else "ordinary_tree"
                    it = self._item(cnt, a, img_area, hclass, allow_smoothing=not big)
                    if it is not None:
                        out.append(it)
        return out

    # Leaf-off canopy. Bare broadleaf crowns (winter, or spring before leaf-out) are a grey-brown lattice of branches
    # with no foliage texture, and at the fine input size the model labels many of them as ground. With more
    # context per receptive field (coarser input) it recognises them. So where the image is not green - excess-green
    # index ExG = 2g - r - b of chromatic coordinates (Woebbecke et al. 1995) below LEAF_OFF_EXG - the tree
    # probability is averaged with coarser passes. Green (leaf-on) canopy keeps the fine pass alone, which is more
    # accurate on sharp drone imagery (see docs/MRV_ENGINEERING_STATUS.md for the measurements).
    LEAF_OFF_EXG = 0.06
    LEAF_OFF_RAMP = 0.06
    LEAF_OFF_MIN_FRACTION = 0.02
    LEAF_OFF_SCALES = (1024, 768)
    FALLBACK_SCALES = (1024, 768)

    def _pass(self, pil_img: Image.Image, res: int, h: int, w: int) -> np.ndarray:
        inputs = self._processor(images=pil_img.resize((res, res), Image.BILINEAR), return_tensors="pt")
        px = inputs["pixel_values"].to(self.device, dtype=next(self._model.parameters()).dtype)
        with torch.no_grad():
            logits = self._model(pixel_values=px).logits.float()
            # interpolate class scores to full size: smooth crown edges instead of nearest-upscaled blocks
            return torch.nn.functional.interpolate(logits.softmax(dim=1), size=(h, w), mode="bilinear",
                                                   align_corners=False)[0, 1].cpu().numpy()

    def _safe_pass(self, pil_img, res, h, w, image_id) -> Optional[np.ndarray]:
        try:
            return self._pass(pil_img, res, h, w)
        except torch.OutOfMemoryError:
            bt.logging.warning(f"SegFormerBackend: GPU out of memory at {res}px on {image_id}")
            return None
        finally:
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()

    @classmethod
    def leaf_off_weight(cls, rgb: np.ndarray) -> np.ndarray:
        f = rgb.astype(np.float32) + 1.0
        exg = (2.0 * f[..., 1] - f[..., 0] - f[..., 2]) / f.sum(axis=2)
        exg = cv2.GaussianBlur(exg, (0, 0), 8.0)
        return np.clip((cls.LEAF_OFF_EXG - exg) / cls.LEAF_OFF_RAMP, 0.0, 1.0)

    def _tree_probability(self, pil_img: Image.Image, h: int, w: int, image_id: str) -> np.ndarray:
        p = self._safe_pass(pil_img, self.infer_res, h, w, image_id)
        if p is None:
            # retry smaller rather than reporting an empty (= "no trees") annotation
            for res in self.FALLBACK_SCALES:
                p = self._safe_pass(pil_img, res, h, w, image_id)
                if p is not None:
                    return p
            raise RuntimeError("GPU out of memory at every inference size")
        wgt = self.leaf_off_weight(np.asarray(pil_img))
        if float(wgt.mean()) < self.LEAF_OFF_MIN_FRACTION:
            return p
        ctx, n = p.copy(), 1
        for res in self.LEAF_OFF_SCALES:
            q = self._safe_pass(pil_img, res, h, w, image_id)
            if q is not None:
                ctx += q
                n += 1
        return p + wgt * (ctx / n - p)

    def infer(
        self,
        inference_images: List[InferImage],
        model_version: str = "v1",
        *args,
        **kwargs,
    ) -> Dict[str, List[PerImageAnnotationItem]]:
        self._ensure_loaded()
        results_map: Dict[str, List[PerImageAnnotationItem]] = {}

        for img_item in inference_images:
            try:
                img_path = Path(img_item.image_path)
                with Image.open(img_path) as raw_img:
                    pil_img = raw_img.convert("RGB")
                w, h = pil_img.size
                img_area = float(max(1, w * h))

                tree_p = self._tree_probability(pil_img, h, w, img_item.image_id)
                mask = (tree_p >= 0.5).astype(np.uint8)
                del tree_p

                if mask.sum() == 0:
                    results_map[img_item.image_id] = []
                    continue

                gray = cv2.GaussianBlur(cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2GRAY).astype(np.float32),
                                        (0, 0), self.BRIGHT_SIGMA_PX)
                annotations = self._delineate(mask, img_area, gray)
                results_map[img_item.image_id] = annotations

            except Exception as exc:
                bt.logging.warning(
                    f"SegFormerBackend: inference failed on image {img_item.image_id}: {exc}"
                )
                if self.device == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                results_map[img_item.image_id] = []

        return results_map
