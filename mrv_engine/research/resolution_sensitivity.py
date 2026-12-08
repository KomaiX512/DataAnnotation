"""How does the SN498 miner model (restor/tcd-segformer-mit-b2) degrade with ground sample distance?

Ground truth: the independent OAM-TCD expert masks of our chips (~0.1 m UAV). Each chip is box-filtered
down to a coarser GSD (what a coarser sensor records), then fed to the model either
  as_is    - at the coarse pixel size (what you get if you send the raw coarse image), or
  upsampled - bicubic back to the native 0.1 m grid (best case: model sees familiar tree sizes).
Cover IoU vs the reference is measured on the native grid. Run with .venv-neurons:
  python -m mrv_engine.research.resolution_sensitivity --n 24 --out artifacts/mrv_private/resolution_sensitivity.json
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from mrv_engine.relabel.reference_miner import load_model, tree_probability
from mrv_engine.relabel.variants import VARIANTS
P = REPO / "artifacts/mrv_private"
GSDS = [0.1, 0.3, 0.6, 1.0, 3.0, 10.0]

def iou(a, b):
    u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum() / u) if u else 1.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=24); ap.add_argument("--out", required=True); a = ap.parse_args()
    cat = json.load(open(P / "catalog_public.json")); cmap = json.load(open(P / "catalog_private_map.json"))
    chips = [(s["biome_id"], c["chip_ref"], c["gsd_m"]) for s in cat["sites"] for c in s["chips"]
             if (P / "tcd_ref/masks" / f"{cmap[c['chip_ref']]}.png").exists()]
    random.Random(7).shuffle(chips); by = {}
    for b, r, g in chips: by.setdefault(b, []).append((r, g))
    pick = []  # round-robin over biomes so the sample is not one ecosystem
    while len(pick) < a.n and any(by.values()):
        for b in sorted(by):
            if by[b] and len(pick) < a.n: pick.append((b, *by[b].pop()))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    spec = VARIANTS["segformer_b2_standard"]; proc, model, _ = load_model(spec, dev)
    rows = []; t0 = time.time()
    for biome, ref, g0 in pick:
        sha = cmap[ref]; img = Image.open(P / "chips" / f"{sha}.jpg").convert("RGB")
        gt = np.asarray(Image.open(P / "tcd_ref/masks" / f"{sha}.png").convert("L").resize(img.size, Image.NEAREST)) > 0
        W, H = img.size
        for g in GSDS:
            f = max(1.0, g / g0); w, h = max(8, round(W / f)), max(8, round(H / f))
            coarse = img.resize((w, h), Image.BOX)
            for mode in (["as_is", "upsampled"] if f > 1 else ["native"]):
                x = coarse if mode == "as_is" else coarse.resize((W, H), Image.BICUBIC) if mode == "upsampled" else img
                arr = np.asarray(x); hh, ww = arr.shape[:2]
                if min(hh, ww) < 64:  # SegFormer's first patch embed needs >= ~32 px; edge-pad and crop back
                    arr = np.pad(arr, ((0, max(0, 64 - hh)), (0, max(0, 64 - ww)), (0, 0)), mode="edge")
                pr = tree_probability(arr, proc, model, dev)[:hh, :ww] >= spec["threshold"]
                pr = np.asarray(Image.fromarray(pr.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                rows.append({"chip_ref": ref, "biome_id": biome, "gsd_m": g, "mode": mode, "cover_iou": round(iou(pr, gt), 4),
                             "ref_cover": round(float(gt.mean()), 4), "pred_cover": round(float(pr.mean()), 4)})
        print(f"{ref} biome {biome} done ({time.time()-t0:.0f}s)", flush=True)
    summ = {}
    for r in rows:
        summ.setdefault(f"{r['gsd_m']}|{r['mode']}", []).append(r["cover_iou"])
    table = [{"gsd_m": float(k.split("|")[0]), "mode": k.split("|")[1], "n": len(v), "mean_iou": round(float(np.mean(v)), 3),
              "median_iou": round(float(np.median(v)), 3), "p25": round(float(np.percentile(v, 25)), 3)} for k, v in summ.items()]
    table.sort(key=lambda t: (t["gsd_m"], t["mode"]))
    json.dump({"model": spec["hf_id"], "threshold": spec["threshold"], "chips": len(pick), "summary": table, "rows": rows},
              open(a.out, "w"), indent=1)
    for t in table: print(t)
if __name__ == "__main__": main()
