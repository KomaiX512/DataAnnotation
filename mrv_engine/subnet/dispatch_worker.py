"""Live SN498 dispatch for Canopy MRV contracts.

Runs inside the neuron environment (bittensor 10.5, .venv-neurons) as a subprocess of the MRV
service, signing requests with the validator hotkey. It never touches validator scoring state:
contract tasks are sent out of band, and responses are checked with the validator's own
artifact download, schema and geometry checks before anything is reported back.

Usage:
    python -m mrv_engine.subnet.dispatch_worker probe
    python -m mrv_engine.subnet.dispatch_worker dispatch --request req.json

Output is JSON lines on stdout ({"event": ...}); diagnostics go to stderr. The last line is
always {"event": "result", ...} or {"event": "fatal", "error": ...}.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

os.environ.setdefault("BT_NO_PARSE_CLI_ARGS", "true")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env", override=False)

import template.compat.bittensor_commit_hotkey  # noqa: E402,F401  (non-interactive wallet)
import bittensor as bt  # noqa: E402

from template.protocol import AnnotationTask, R2AccessCredentials, UnlabeledAnnotationImage  # noqa: E402

NETWORK = os.getenv("MRV_SUBNET_NETWORK", "test")
NETUID = int(os.getenv("MRV_SUBNET_NETUID", "498"))
WALLET_NAME = os.getenv("MRV_GATEWAY_WALLET_NAME", "validator")
WALLET_HOTKEY = os.getenv("MRV_GATEWAY_WALLET_HOTKEY", "valhk")
PING_TIMEOUT_S = 8.0
UNREACHABLE = {408, 503, 0}


def emit(event: str, **fields) -> None:
    print(json.dumps({"event": event, "t": round(time.time(), 3), **fields}, default=str), flush=True)


def _local_hotkeys() -> set[str]:
    """SS58 addresses of hotkeys whose wallets live on this machine (public *pub.txt files only)."""
    root = Path(os.getenv("BT_WALLET_PATH", Path.home() / ".bittensor/wallets")).expanduser()
    out = set()
    for f in root.glob("*/hotkeys/*pub.txt"):
        try:
            out.add(json.loads(f.read_text())["ss58Address"])
        except (OSError, ValueError, KeyError):
            continue
    return out


def _target(axon, hotkey: str, local: set[str]):
    """Miners on this host advertise its public IP (which flips between WAN links); dial them on loopback."""
    if hotkey in local:
        a = axon.model_copy() if hasattr(axon, "model_copy") else __import__("copy").deepcopy(axon)
        a.ip = "127.0.0.1"
        return a
    return axon


class Gateway:
    def __init__(self) -> None:
        self.wallet = bt.Wallet(name=WALLET_NAME, hotkey=WALLET_HOTKEY)
        self.hotkey = self.wallet.hotkey.ss58_address
        self.subtensor = bt.Subtensor(network=NETWORK)
        self.metagraph = self.subtensor.metagraph(NETUID)
        self.block = int(self.metagraph.block)
        if self.hotkey not in self.metagraph.hotkeys:
            raise RuntimeError(f"gateway hotkey {self.hotkey[:10]}... is not registered on netuid {NETUID}")
        self.uid = self.metagraph.hotkeys.index(self.hotkey)
        if not bool(self.metagraph.validator_permit[self.uid]):
            raise RuntimeError(f"gateway hotkey (uid {self.uid}) has no validator permit; miners would blacklist it")
        self.dendrite = bt.Dendrite(wallet=self.wallet)
        self.local = _local_hotkeys()

    def serving(self) -> list[int]:
        out = []
        for uid in range(int(self.metagraph.n)):
            ax = self.metagraph.axons[uid]
            if uid != self.uid and ax.port and ax.ip not in ("0.0.0.0", "0", ""):
                out.append(uid)
        return out

    async def ping(self, uids: list[int]) -> dict[int, dict]:
        axons = [_target(self.metagraph.axons[u], self.metagraph.hotkeys[u], self.local) for u in uids]
        res = await self.dendrite(axons=axons, synapse=bt.Synapse(), timeout=PING_TIMEOUT_S, deserialize=False)
        out = {}
        for uid, ax, r in zip(uids, axons, res):
            code = int(getattr(r.dendrite, "status_code", 0) or 0)
            out[uid] = {"uid": uid, "hotkey": self.metagraph.hotkeys[uid], "endpoint": f"{ax.ip}:{ax.port}",
                        "status_code": code, "reachable": code not in UNREACHABLE,
                        "status_message": (getattr(r.dendrite, "status_message", "") or "")[:160]}
        return out


async def probe() -> dict:
    gw = Gateway()
    serving = gw.serving()
    pings = await gw.ping(serving) if serving else {}
    reachable = [p for p in pings.values() if p["reachable"]]
    return {"network": NETWORK, "netuid": NETUID, "block": gw.block, "neurons": int(gw.metagraph.n),
            "gateway_uid": gw.uid, "gateway_hotkey": gw.hotkey, "serving_axons": len(serving),
            "reachable_miners": [{k: p[k] for k in ("uid", "hotkey", "endpoint")} for p in reachable],
            "unreachable": [{k: p[k] for k in ("uid", "endpoint", "status_code")} for p in pings.values() if not p["reachable"]],
            "bittensor": bt.__version__}


def _creds(resp) -> R2AccessCredentials | None:
    creds = getattr(resp, "miner_r2_credentials", None)
    if creds is None and getattr(resp, "miner_r2_credentials_json", None):
        creds = R2AccessCredentials.model_validate_json(resp.miner_r2_credentials_json)
    if creds is None and (resp.annotations_uri or "").startswith("r2://"):
        from template.hazard.r2_storage import load_r2_credentials_from_env
        env = load_r2_credentials_from_env()
        if env and f"r2://{env.bucket_name}/" in resp.annotations_uri:
            creds = env
    return creds


async def dispatch(req: dict) -> dict:
    # The validator's own checks: artifact retrieval, schema limits, task/nonce/image-id binding, geometry.
    from template.validator.dual_forward import (
        _download_miner_artifact_bytes, _parse_annotations_payload, _validate_response_shape)

    images = req["images"]
    if not images:
        raise ValueError("no images to dispatch")
    timeout_s = float(req.get("timeout_s", 300))
    max_miners = int(req.get("max_miners", 8))
    gw = Gateway()
    serving = gw.serving()
    emit("metagraph", block=gw.block, neurons=int(gw.metagraph.n), serving=len(serving), gateway_uid=gw.uid,
         bittensor=bt.__version__)
    pings = await gw.ping(serving) if serving else {}
    for p in pings.values():
        emit("ping", **p)
    targets = sorted((u for u, p in pings.items() if p["reachable"]),
                     key=lambda u: (-float(gw.metagraph.I[u]), -float(gw.metagraph.S[u]), u))[:max_miners]
    if not targets:
        raise RuntimeError(f"no reachable SN498 miners ({len(serving)} serving axons on chain, none answered)")

    task_id = f"mrv_{req['job_id'][:16]}_{secrets.token_hex(4)}"
    batch_id = f"contract_{req['job_id'][:16]}"
    dims = {im["chip_ref"]: (int(im["width"]), int(im["height"])) for im in images}

    async def one(uid: int) -> dict:
        tokens = {secrets.token_hex(12): im for im in images}  # opaque, per-miner image ids
        nonce = hashlib.sha256(f"{task_id}:{uid}:{secrets.token_hex(8)}".encode()).hexdigest()[:16]
        syn = AnnotationTask(task_id=task_id, batch_id=batch_id, round_num=1, challenge_nonce=nonce,
                             annotation_images=[UnlabeledAnnotationImage(image_url=im["url"], image_id=t) for t, im in tokens.items()])
        token_to_ref = {t: im["chip_ref"] for t, im in tokens.items()}
        out = {"uid": uid, "hotkey": gw.metagraph.hotkeys[uid], "ok": False}
        emit("sent", uid=uid, images=len(images), task_id=task_id)
        t0 = time.monotonic()
        try:
            resp = (await gw.dendrite(axons=[_target(gw.metagraph.axons[uid], gw.metagraph.hotkeys[uid], gw.local)], synapse=syn,
                                      timeout=timeout_s, deserialize=False))[0]
            out["elapsed_s"] = round(time.monotonic() - t0, 2)
            code = int(getattr(resp.dendrite, "status_code", 0) or 0)
            if code != 200:
                raise RuntimeError(f"axon status {code}: {(resp.dendrite.status_message or '')[:200]}")
            _validate_response_shape(resp, expected_task_id=task_id, expected_nonce=nonce)
            raw = await asyncio.to_thread(_download_miner_artifact_bytes, resp.annotations_uri,
                                          miner_r2_credentials=_creds(resp), allow_file=False)
            payload = await asyncio.to_thread(_parse_annotations_payload, raw)
            _validate_response_shape(resp, expected_task_id=task_id, expected_nonce=nonce, expected_batch_id=batch_id,
                                     annotations_payload=payload, image_dimensions=dims, token_to_real_id=token_to_ref)
            records = {}
            for rec in payload.records:
                ref = token_to_ref[rec.image_id]
                records[ref] = {"model_version": rec.model_version,
                                "annotations": [a.model_dump(exclude_none=True) for a in rec.annotations]}
            missing = sorted(set(token_to_ref.values()) - set(records))
            out.update(ok=True, annotations_uri=resp.annotations_uri, artifact_sha256=hashlib.sha256(raw).hexdigest(),
                       artifact_bytes=len(raw), records=records, missing_images=missing,
                       model_version=next(iter(records.values()))["model_version"] if records else None)
            emit("response", uid=uid, ok=True, elapsed_s=out["elapsed_s"], images=len(records), missing=missing,
                 objects=sum(len(r["annotations"]) for r in records.values()), annotations_uri=resp.annotations_uri,
                 model_version=out["model_version"])
        except Exception as exc:
            out.setdefault("elapsed_s", round(time.monotonic() - t0, 2))
            out["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            emit("response", uid=uid, ok=False, elapsed_s=out["elapsed_s"], error=out["error"])
        return out

    results = await asyncio.gather(*(one(u) for u in targets))
    return {"task_id": task_id, "batch_id": batch_id, "block": gw.block, "gateway_uid": gw.uid,
            "gateway_hotkey": gw.hotkey, "bittensor": bt.__version__, "miners": results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "dispatch"])
    ap.add_argument("--request")
    args = ap.parse_args()
    try:
        if args.mode == "probe":
            emit("result", **asyncio.run(probe()))
        else:
            req = json.loads(Path(args.request).read_text())
            emit("result", **asyncio.run(dispatch(req)))
        return 0
    except Exception as exc:
        emit("fatal", error=f"{type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
