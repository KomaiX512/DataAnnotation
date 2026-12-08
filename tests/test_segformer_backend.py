"""Test SegFormer MIT-B2 Frontier Vision Backend for miners."""

from pathlib import Path
from types import SimpleNamespace
from PIL import Image
import pytest

from template.miner.backends.factory import get_backend
from template.miner.backends.base import InferImage
from template.hazard.geometry_quality import audit_annotation_geometry


def test_segformer_backend_inference(tmp_path):
    golden_img = Path("data/climate_mrv/samples/golden/tcd_forestry_golden_015.jpg")
    if not golden_img.exists():
        pytest.skip("Golden sample image not found")
    img_path = golden_img

    config = SimpleNamespace(
        miner=SimpleNamespace(
            model_backend="segformer",
            segformer_model_path="models/tcd-segformer-mit-b2",
            segformer_device="cpu",
            segformer_infer_res=256,
            segformer_min_area=20,
            segformer_peak_min_dist=10,
        )
    )

    backend = get_backend("segformer", config)
    results = backend.infer([InferImage(image_id="test_chip_1", image_path=img_path)])

    assert "test_chip_1" in results
    annos = results["test_chip_1"]
    assert len(annos) > 0

    # Ensure no crude boxes and no spikes
    report = audit_annotation_geometry(annos)
    assert report.box_count == 0
    assert report.spiky_count == 0
    assert report.is_acceptable is True

    # Ensure all polygons have at least 4 vertices (smooth organic)
    for a in annos:
        assert len(a.polygon) >= 4
        assert a.area > 0
        assert a.weight > 0


def _backend():
    from template.miner.backends.segformer import SegFormerBackend
    return SegFormerBackend(SimpleNamespace(miner=SimpleNamespace(segformer_device="cpu")))


def test_leaf_off_weight_is_high_on_bare_crowns_and_zero_on_foliage():
    import numpy as np
    from template.miner.backends.segformer import SegFormerBackend
    bare = np.full((64, 64, 3), (120, 108, 98), np.uint8)    # grey-brown branch lattice (winter broadleaf)
    leafy = np.full((64, 64, 3), (60, 110, 45), np.uint8)    # green crown
    assert SegFormerBackend.leaf_off_weight(bare).min() > 0.9
    assert SegFormerBackend.leaf_off_weight(leafy).max() == 0.0


def test_ragged_closed_canopy_piece_is_not_dropped():
    """A pinched, ragged canopy segment used to fail the protocol's simple-polygon check and vanish."""
    import numpy as np
    import cv2
    m = np.zeros((600, 600), np.uint8)
    cv2.circle(m, (200, 300), 150, 1, -1)
    cv2.circle(m, (451, 300), 100, 1, -1)       # touches the first blob at one pixel: a pinch
    rng = np.random.default_rng(0)
    m[rng.random(m.shape) < 0.02] = 0           # ragged texture
    gray = cv2.GaussianBlur(rng.random(m.shape).astype(np.float32), (0, 0), 6)
    out = _backend()._delineate(m, float(m.size), gray)
    covered = np.zeros_like(m)
    for a in out:
        cv2.fillPoly(covered, [np.round(np.array(a.polygon)).astype(np.int32)], 1)
    assert (covered & m).sum() / m.sum() > 0.9
    assert audit_annotation_geometry(out).is_acceptable


def test_dense_canopy_stays_within_the_object_limit_without_dropping_cover():
    import numpy as np
    import cv2
    m = np.ones((2048, 2048), np.uint8)
    yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
    gray = (np.sin(xx / 6.0) * np.sin(yy / 6.0)).astype(np.float32)   # crown tops every ~3.8 m
    b = _backend()
    out = b._delineate(m, float(m.size), gray)
    assert 0 < len(out) <= b.MAX_OBJECTS
    covered = np.zeros_like(m)
    for a in out:
        cv2.fillPoly(covered, [np.round(np.array(a.polygon)).astype(np.int32)], 1)
    assert covered.mean() > 0.95
