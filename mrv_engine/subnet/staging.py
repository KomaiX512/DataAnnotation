"""Stage a contract's imagery in the subnet's R2 bucket so miners can fetch it.

Layout (prefix defaults to ``contracts/``)::

    contracts/<job_id>/images/<chip_ref>.jpg     image bytes, metadata sha256=<hex>
    contracts/<job_id>/manifest.json             chip_ref, sha256, bytes, gsd, footprint, presigned URL expiry

Every upload is read back (HEAD) and its size and sha256 metadata compared before it counts as
staged. Credentials come only from the environment (R2_* variables, same names the miners and
validator use); nothing is hard-coded and secrets never enter logs, events or manifests.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse


class StagingError(RuntimeError):
    pass


@dataclass(frozen=True)
class R2Config:
    endpoint: str
    bucket: str
    access_key_id: str
    secret_access_key: str
    prefix: str = "contracts/"

    @property
    def public_summary(self) -> dict:
        host = urlparse(self.endpoint).hostname or ""
        return {"bucket": self.bucket, "endpoint_host": host.split(".", 1)[-1] if host.count(".") > 2 else host,
                "prefix": self.prefix}


def r2_config_from_env() -> tuple[Optional[R2Config], list[str]]:
    endpoint = (os.getenv("R2_ENDPOINT_URL") or os.getenv("R2_S3_ENDPOINT") or "").strip()
    vals = {"R2_ENDPOINT_URL": endpoint, "R2_BUCKET_NAME": os.getenv("R2_BUCKET_NAME", "").strip(),
            "R2_ACCESS_KEY_ID": os.getenv("R2_ACCESS_KEY_ID", "").strip(),
            "R2_SECRET_ACCESS_KEY": os.getenv("R2_SECRET_ACCESS_KEY", "").strip()}
    missing = [k for k, v in vals.items() if not v]
    if missing:
        return None, [f"missing {', '.join(missing)}"]
    u = urlparse(endpoint)
    insecure_ok = os.getenv("MRV_R2_ALLOW_INSECURE_ENDPOINT") == "1"  # local S3-compatible test servers only
    if u.scheme != "https" and not (insecure_ok and u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost")):
        return None, ["R2 endpoint must be https"]
    prefix = (os.getenv("MRV_R2_PREFIX") or "contracts/").strip().strip("/") + "/"
    return R2Config(endpoint, vals["R2_BUCKET_NAME"], vals["R2_ACCESS_KEY_ID"], vals["R2_SECRET_ACCESS_KEY"], prefix), []


def _client(cfg: R2Config):
    import boto3
    from botocore.config import Config

    return boto3.client("s3", endpoint_url=cfg.endpoint, aws_access_key_id=cfg.access_key_id,
                        aws_secret_access_key=cfg.secret_access_key, region_name="auto",
                        config=Config(signature_version="s3v4", connect_timeout=10, read_timeout=60,
                                      retries={"max_attempts": 4, "mode": "standard"}))


def check_bucket(cfg: R2Config) -> Optional[str]:
    """None if the bucket is reachable with these credentials, else a short reason."""
    try:
        _client(cfg).head_bucket(Bucket=cfg.bucket)
        return None
    except Exception as exc:  # reported, never swallowed silently
        return f"{type(exc).__name__}: {str(exc)[:160]}"


def stage_chips(job_id: str, chips: list[dict], cfg: R2Config, *, presign_ttl_s: int = 6 * 3600,
                emit: Callable[[str, str, Any], None] = lambda *a: None, client=None) -> dict:
    """Upload chips (dicts with chip_ref, path, gsd_m, footprint) and return the manifest.

    Idempotent: an object already present with the same sha256 metadata is not re-uploaded.
    """
    if not chips:
        raise StagingError("no chips to stage")
    if not (300 <= presign_ttl_s <= 7 * 24 * 3600):
        raise StagingError("presign_ttl_s must be between 5 minutes and 7 days")
    s3 = client or _client(cfg)
    base = f"{cfg.prefix}{job_id}/"
    items, total = [], 0
    for c in chips:
        data = Path(c["path"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if c.get("sha256") and c["sha256"] != digest:
            raise StagingError(f"{c['chip_ref']}: image bytes do not match the catalog sha256 (store corrupted?)")
        key = f"{base}images/{c['chip_ref']}.jpg"
        reused = False
        try:
            head = s3.head_object(Bucket=cfg.bucket, Key=key)
            reused = head.get("Metadata", {}).get("sha256") == digest and int(head["ContentLength"]) == len(data)
        except Exception:
            reused = False
        if not reused:
            s3.put_object(Bucket=cfg.bucket, Key=key, Body=data, ContentType="image/jpeg",
                          Metadata={"sha256": digest, "job": job_id, "chip": c["chip_ref"]})
            head = s3.head_object(Bucket=cfg.bucket, Key=key)
            if int(head["ContentLength"]) != len(data) or head.get("Metadata", {}).get("sha256") != digest:
                raise StagingError(f"read-back mismatch for {c['chip_ref']}")
        url = s3.generate_presigned_url("get_object", Params={"Bucket": cfg.bucket, "Key": key}, ExpiresIn=presign_ttl_s)
        items.append({"chip_ref": c["chip_ref"], "object_key": key, "sha256": digest, "bytes": len(data),
                      "gsd_m": c.get("gsd_m"), "footprint_lonlat": c.get("footprint"), "image_url": url})
        total += len(data)
        emit("upload", f"{'Verified existing' if reused else 'Uploaded'} {c['chip_ref']} ({len(data) / 1e6:.2f} MB)",
             {"object_key": key, "sha256": digest, "bytes": len(data), "reused": reused})
    manifest = {"schema": "canopy.contract_staging.v1", "job_id": job_id, "created_at": time.time(),
                "bucket": cfg.bucket, "prefix": base, "presigned_ttl_s": presign_ttl_s,
                "chips": [{k: v for k, v in it.items() if k != "image_url"} for it in items], "total_bytes": total}
    body = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    s3.put_object(Bucket=cfg.bucket, Key=f"{base}manifest.json", Body=body, ContentType="application/json",
                  Metadata={"sha256": hashlib.sha256(body).hexdigest()})
    emit("upload", f"Wrote manifest.json ({len(items)} chips, {total / 1e6:.1f} MB)",
         {"object_key": f"{base}manifest.json", "sha256": hashlib.sha256(body).hexdigest()})
    return {"manifest": manifest, "image_urls": {it["chip_ref"]: it["image_url"] for it in items},
            "manifest_sha256": hashlib.sha256(body).hexdigest()}
