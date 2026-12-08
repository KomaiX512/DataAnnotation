"""Is live dispatch to SN498 possible right now? Every requirement is checked for real and
the reasons are shown to the developer; live mode is refused (409) until all pass.

Checks
- r2: R2_* credentials present and the bucket answers HEAD.
- chain: the subnet's own environment (bittensor 10.5) syncs the SN498 metagraph and the gateway
  hotkey is registered with a validator permit.
- gateway: at least one SN498 miner axon answers a signed request from the gateway hotkey.

The chain and gateway checks run the dispatch worker's ``probe`` mode in a subprocess with a
timeout; the result is cached for CACHE_TTL_S.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from mrv_engine.subnet.staging import check_bucket, r2_config_from_env

REPO = Path(__file__).resolve().parents[2]
CACHE_TTL_S = 300
PROBE_TIMEOUT_S = 150


def run_worker_probe(neurons_python: str) -> dict:
    """Run ``dispatch_worker probe``; returns its result dict or {"fatal": reason}."""
    try:
        p = subprocess.run([neurons_python, "-m", "mrv_engine.subnet.dispatch_worker", "probe"], cwd=str(REPO),
                           capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"fatal": f"probe timed out after {PROBE_TIMEOUT_S} s"}
    except OSError as e:
        return {"fatal": f"cannot start the subnet environment ({neurons_python}): {e}"}
    for line in reversed(p.stdout.strip().splitlines()):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") == "result":
            return ev
        if ev.get("event") == "fatal":
            return {"fatal": ev.get("error")}
    return {"fatal": f"probe produced no result (exit {p.returncode}): {p.stderr.strip()[-300:]}"}


class Readiness:
    def __init__(self, neurons_python: str, network: str = "test", netuid: int = 498, probe=None):
        self.neurons_python, self.network, self.netuid = neurons_python, network, netuid
        self.probe = probe or (lambda: run_worker_probe(self.neurons_python))
        self._lock = threading.Lock()
        self._cached: tuple[float, dict] | None = None

    def status(self, force: bool = False) -> dict:
        with self._lock:
            if self._cached and not force and time.time() - self._cached[0] < CACHE_TTL_S:
                return self._cached[1]
        cfg, errs = r2_config_from_env()
        r2 = {"ok": False, "reason": "; ".join(errs)} if not cfg else {"ok": True, **cfg.public_summary}
        if cfg:
            why = check_bucket(cfg)
            if why:
                r2 = {"ok": False, "reason": f"bucket check failed: {why}", **cfg.public_summary}
        if os.getenv("MRV_SKIP_CHAIN_PROBE") == "1":
            pr = {"fatal": "chain probe disabled on this server (MRV_SKIP_CHAIN_PROBE=1)"}
        else:
            pr = self.probe()
        if "fatal" in pr:
            chain = {"ok": False, "network": self.network, "netuid": self.netuid,
                     "reason": f"Cannot reach SN498 on {self.network}: {pr['fatal']}"}
            gateway = {"ok": False, "reason": "Not checked: the chain check failed."}
        else:
            chain = {"ok": True, "network": self.network, "netuid": self.netuid, "block": pr.get("block"),
                     "neurons": pr.get("neurons"), "serving_axons": pr.get("serving_axons"), "sdk": pr.get("bittensor"),
                     "gateway_uid": pr.get("gateway_uid")}
            miners = pr.get("reachable_miners") or []
            gateway = {"ok": bool(miners), "reachable_miners": [m["uid"] for m in miners],
                       "unreachable_miners": [m["uid"] for m in pr.get("unreachable") or []]}
            if not miners:
                gateway["reason"] = (f"No SN498 miner answered the gateway ({pr.get('serving_axons', 0)} axons advertised "
                                     "on chain). Live dispatch needs at least one running miner.")
        st = {"ready": bool(r2["ok"] and chain["ok"] and gateway["ok"]), "checked_at": time.time(),
              "r2": r2, "chain": chain, "gateway": gateway}
        with self._lock:
            self._cached = (time.time(), st)
        return st
