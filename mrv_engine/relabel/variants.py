"""Relabel variants (dependency-free so the API can list them without importing torch)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VARIANTS = {
    "segformer_b2_standard": {"model": str(REPO / "models/tcd-segformer-mit-b2"), "hf_id": "restor/tcd-segformer-mit-b2",
                              "threshold": 0.50, "min_peak_m": 2.0,
                              "label": "SegFormer-B2 standard (same model family as SN498 miners)"},
    "segformer_b2_high_recall": {"model": str(REPO / "models/tcd-segformer-mit-b2"), "hf_id": "restor/tcd-segformer-mit-b2",
                                 "threshold": 0.35, "min_peak_m": 1.5,
                                 "label": "SegFormer-B2 high recall (lower threshold, finer crown split)"},
    "segformer_b5_standard": {"model": "restor/tcd-segformer-mit-b5", "hf_id": "restor/tcd-segformer-mit-b5",
                              "threshold": 0.50, "min_peak_m": 2.0,
                              "label": "SegFormer-B5 standard (larger model)"},
}
