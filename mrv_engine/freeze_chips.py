"""Freeze the MRV engine's chip imagery into a content-addressed store it owns.

The running validator rewrites artifacts/commercial_dataset/*/batch_*/images on every export, so
the MRV service must not read imagery from there at request time. Every catalog chip is copied to
artifacts/mrv_private/chips/<sha256>.jpg from any source whose bytes hash to that sha256; a chip
with no verified source fails the build (no substitutes).

    python mrv_engine/freeze_chips.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PRIVATE = REPO / "artifacts/mrv_private"
SOURCES = [REPO / "artifacts/commercial_dataset/climate_mrv", REPO / "data/flywheel/image_cache"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    want = set(json.loads((PRIVATE / "catalog_private_map.json").read_text()).values())
    dest = PRIVATE / "chips"
    dest.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in dest.glob("*.jpg") if sha256_file(p) == p.stem}
    candidates: dict[str, list[Path]] = {}
    for root in SOURCES:
        for p in root.rglob("*.jpg"):
            if p.stem in want and p.stem not in have and "annotated" not in p.parent.name:
                candidates.setdefault(p.stem, []).append(p)
    copied = 0
    for sha, paths in candidates.items():
        for p in paths:
            if sha256_file(p) == sha:
                tmp = dest / f".{sha}.tmp"
                shutil.copyfile(p, tmp)
                if sha256_file(tmp) != sha:
                    tmp.unlink()
                    continue
                tmp.replace(dest / f"{sha}.jpg")
                have.add(sha)
                copied += 1
                break
    missing = sorted(want - have)
    print(f"chips: {len(want)} wanted, {len(have)} verified in store ({copied} copied now), {len(missing)} missing")
    if missing:
        print("missing (no source whose bytes match the sha256):", *missing[:20], sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
