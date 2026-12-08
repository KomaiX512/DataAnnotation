"""Is crown-cover agreement with the Meta/WRI 1 m CHM a usable proxy for label quality?

For every catalog chip with a recorded SN498 label and an OAM-TCD expert reference, compare
  x = cover IoU(SN498 labels, CHM >= 5 m)   [available anywhere]
  y = cover IoU(SN498 labels, TCD expert)  [available only on the catalog]
Reports Spearman rho and how well low x flags low y.
  .venv-mrv/bin/python -m mrv_engine.research.chm_agreement_validity
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from mrv_engine.service.runner import Context
from mrv_engine.science.measure import ChipInputs, measure_chip

ctx = Context.from_env(); ctx.load()
rows = []
for ref, sha in ctx.ref_to_sha.items():
    recs = ctx.subnet_records.get(sha)
    chm = ctx.private / "chm" / f"{sha}.tif"
    if not recs or not chm.exists():
        continue
    inp = ChipInputs(sha, ctx.georef[sha], recs[-1], chm, ctx.reference.get(sha), ctx.private / "tcd_ref/masks" / f"{sha}.png")
    try:
        r = measure_chip(inp, ctx.crown_area_log_sd)
    except Exception as e:
        continue
    ra, ca = r["confidence"]["reference_agreement"], r["confidence"]["canopy_height_agreement"]
    if ra.get("available") and ca.get("available") and ca.get("cover_iou") is not None:
        rows.append((ref, ca["cover_iou"], ra["cover_iou"], ca["chm_cover"], ra.get("reference_cover", None)))
x = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
rho, p = spearmanr(x, y)
out = {"n": len(rows), "spearman_rho": round(float(rho), 3), "p_value": float(p)}
for t in (0.2, 0.3, 0.4):
    flag = x < t; bad = y < 0.5
    out[f"flag_chm_iou_lt_{t}"] = {"flagged": int(flag.sum()), "precision_for_ref_iou_lt_0.5": round(float((flag & bad).sum() / max(flag.sum(), 1)), 3),
                                   "recall_for_ref_iou_lt_0.5": round(float((flag & bad).sum() / max(bad.sum(), 1)), 3)}
out["ref_iou_lt_0.5_total"] = int((y < 0.5).sum())
json.dump({"summary": out, "rows": rows}, open(REPO / "artifacts/mrv_private/chm_agreement_validity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
