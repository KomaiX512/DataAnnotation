"""R2 staging against a real S3-compatible server (local MinIO), when MRV_TEST_S3_ENDPOINT is set."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
EP = os.getenv("MRV_TEST_S3_ENDPOINT")
pytestmark = pytest.mark.skipif(not EP, reason="set MRV_TEST_S3_ENDPOINT (+ key/secret/bucket) to run against S3")

from mrv_engine.subnet.staging import R2Config, StagingError, r2_config_from_env, stage_chips  # noqa: E402


@pytest.fixture()
def cfg():
    return R2Config(EP, os.environ["MRV_TEST_S3_BUCKET"], os.environ["MRV_TEST_S3_KEY"], os.environ["MRV_TEST_S3_SECRET"], "contracts/")


@pytest.fixture()
def chips():
    imgs = sorted((REPO / "artifacts/commercial_dataset/climate_mrv").glob("batch_*/images/*.jpg"))[:3]
    assert len(imgs) == 3
    return [{"chip_ref": f"c_test{i}", "path": str(p), "gsd_m": 0.1, "footprint": [[0, 0], [1, 0], [1, 1]]} for i, p in enumerate(imgs)]


def test_stage_uploads_verifies_presigns_and_is_idempotent(cfg, chips):
    ev = []
    out = stage_chips("job_s3test", chips, cfg, presign_ttl_s=600, emit=lambda k, t, b=None: ev.append((k, t, b)))
    man = out["manifest"]
    assert len(man["chips"]) == 3 and "image_url" not in json.dumps(man["chips"])  # no URLs/secrets in manifest
    for c in chips:
        want = Path(c["path"]).read_bytes()
        got = urllib.request.urlopen(out["image_urls"][c["chip_ref"]], timeout=10).read()  # what a miner would fetch
        assert hashlib.sha256(got).hexdigest() == hashlib.sha256(want).hexdigest()
    assert sum(1 for k, t, _ in ev if t.startswith("Uploaded")) == 3
    ev2 = []
    stage_chips("job_s3test", chips, cfg, presign_ttl_s=600, emit=lambda k, t, b=None: ev2.append(t))
    assert sum(1 for t in ev2 if t.startswith("Verified existing")) == 3  # nothing re-uploaded
    assert not any(cfg.secret_access_key in json.dumps(b) for _, _, b in ev)


def test_stage_detects_tampered_object_and_reuploads(cfg, chips):
    import boto3
    s3 = boto3.client("s3", endpoint_url=cfg.endpoint, aws_access_key_id=cfg.access_key_id,
                      aws_secret_access_key=cfg.secret_access_key, region_name="auto")
    stage_chips("job_tamper", chips[:1], cfg, presign_ttl_s=600)
    key = f"contracts/job_tamper/images/{chips[0]['chip_ref']}.jpg"
    s3.put_object(Bucket=cfg.bucket, Key=key, Body=b"not an image", Metadata={"sha256": "0" * 64})
    ev = []
    stage_chips("job_tamper", chips[:1], cfg, presign_ttl_s=600, emit=lambda k, t, b=None: ev.append(t))
    assert ev[0].startswith("Uploaded")
    assert s3.get_object(Bucket=cfg.bucket, Key=key)["Body"].read() == Path(chips[0]["path"]).read_bytes()


def test_stage_rejects_bad_inputs(cfg, chips):
    with pytest.raises(StagingError):
        stage_chips("j", [], cfg)
    with pytest.raises(StagingError):
        stage_chips("j", chips, cfg, presign_ttl_s=10)


def test_env_config_requires_https_unless_local_test(monkeypatch):
    for k in ("R2_ENDPOINT_URL", "R2_S3_ENDPOINT", "R2_BUCKET_NAME", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "MRV_R2_ALLOW_INSECURE_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    cfg, errs = r2_config_from_env()
    assert cfg is None and "missing" in errs[0]
    monkeypatch.setenv("R2_ENDPOINT_URL", "http://evil.example.com"); monkeypatch.setenv("R2_BUCKET_NAME", "b")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "k"); monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s")
    assert r2_config_from_env()[0] is None
    monkeypatch.setenv("MRV_R2_ALLOW_INSECURE_ENDPOINT", "1")
    assert r2_config_from_env()[0] is None  # still refused: not loopback
    monkeypatch.setenv("R2_ENDPOINT_URL", "http://127.0.0.1:9310")
    assert r2_config_from_env()[0] is not None
