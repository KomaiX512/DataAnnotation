"""Evidence packaging (spec P1, P4, G7): content-addressed artifacts, a signed-ready manifest
and a Merkle root. A commitment proves integrity, not accuracy; chain commitment is not
yet implemented and is reported as such."""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merkle_root(leaves: list[str]) -> str:
    """Binary Merkle tree over hex sha256 leaves (sorted by artifact path by the caller).
    Odd nodes are promoted unchanged (no duplication), so proofs are unambiguous."""
    if not leaves:
        return sha256_bytes(b"")
    level = [bytes.fromhex(x) for x in leaves]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            nxt.append(hashlib.sha256(level[i] + level[i + 1]).digest() if i + 1 < len(level) else level[i])
        level = nxt
    return level[0].hex()


def write_artifact(dir_: Path, name: str, obj: Any) -> dict:
    data = canonical_json(obj)
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / name).write_bytes(data)
    return {"path": name, "sha256": sha256_bytes(data), "bytes": len(data)}


def build_manifest(entries: list[dict], meta: dict) -> dict:
    entries = sorted(entries, key=lambda e: e["path"])
    return {
        "schema": "canopy.evidence_manifest.v1",
        **meta,
        "artifacts": entries,
        "merkle_root": merkle_root([e["sha256"] for e in entries]),
        "chain_commitment": {"status": "not_committed",
                             "note": "Merkle root is computed; on-chain commitment (spec P4) is not yet implemented."},
        "signature": {"status": "unsigned", "note": "Manifest signing key management not yet provisioned."},
        "verification_status": "not_verified",
        "verification_note": "Verification is an opinion issued by an accredited third party. Subnet outputs are never labelled verified.",
    }


def verify_pack(pack_dir: Path) -> dict:
    """Recompute every artifact hash and the Merkle root; report any tampering."""
    man = json.loads((pack_dir / "manifest.json").read_text())
    bad = []
    for e in man["artifacts"]:
        p = pack_dir / e["path"]
        if not p.exists():
            bad.append({"path": e["path"], "problem": "missing"})
        elif sha256_file(p) != e["sha256"]:
            bad.append({"path": e["path"], "problem": "hash_mismatch"})
    root = merkle_root([e["sha256"] for e in sorted(man["artifacts"], key=lambda e: e["path"])])
    return {"ok": not bad and root == man["merkle_root"], "problems": bad, "merkle_root_matches": root == man["merkle_root"]}


# ---------------------------------------------------------------- signed image URLs
def sign_url(secret: bytes, path: str, ttl_s: int = 3600) -> str:
    exp = int(time.time()) + ttl_s
    sig = hmac.new(secret, f"{path}|{exp}".encode(), hashlib.sha256).hexdigest()[:32]
    sep = "&" if "?" in path else "?"
    return f"{path}{sep}exp={exp}&sig={sig}"


def check_signature(secret: bytes, path: str, exp: int, sig: str) -> bool:
    if exp < time.time():
        return False
    good = hmac.new(secret, f"{path}|{exp}".encode(), hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(good, sig)
