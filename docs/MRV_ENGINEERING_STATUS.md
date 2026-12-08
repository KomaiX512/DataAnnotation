# Canopy MRV project-developer flow: engineering status

Status as of 2026-12-08. "Done" means implemented **and** exercised by an automated test or the headless browser walkthrough.

## Components

| Piece | Where | Status |
|---|---|---|
| Chip georeferencing (content match to OAM-TCD) | `mrv_engine/georef/` | Done: 338/338 records, 321 chips, 133 scenes |
| Independent reference masks | `mrv_engine/reference/` | Done: 321 chips (3 unlabelled in TCD) |
| Canopy height windows (Meta/WRI CHM) | `mrv_engine/height/` | Done: 321/321 cached |
| Subnet label-quality calibration | `mrv_engine/evaluate_dataset.py` | Done: held-out IoU 0.695 |
| Allometry + Monte Carlo measurement | `mrv_engine/science/` | Done: indicative, unvalidated |
| Customer API (jobs, gallery, relabel, accept, evidence) | `mrv_engine/service/` | Done, local only |
| Reference-miner relabel (3 variants) | `mrv_engine/relabel/` | Done (GPU) |
| Evidence packs (Merkle root, supersedes chain, rerun) | `service/evidence.py`, `service/rerun.py` | Done; unsigned, not on-chain |
| Dashboard: Google sign-in, project wizard, AOI editor, status, results, gallery, compare | `data-annotation-web/src/components/developer/` | Done |
| Google Maps terrain + area picker | `AreaPicker.tsx`, `AoiMap.tsx` | Done: click to drop an area, drag corners, "Run MRV for this area?" popup with imagery options. Key from `GOOGLE_CLOUD_PROJECT_API` (browser key; Gemini rejects it) |
| Earth Engine acquisition (0.08-0.6 m orthophotos) | `mrv_engine/imagery/` | Code + fake-EE tests done. **Blocked: the service account lacks Earth Engine permission** (`earthengine.computations.create` denied on `gen-lang-client-0856496110`) |
| Resolution gate | `research/resolution_sensitivity.py` | Measured: IoU 0.83 @0.1 m, 0.77 @0.3 m, 0.69 @0.6 m, 0.58 @1 m, 0.00 @3 m and 10 m. Only sources <= 0.6 m go to miners |
| Canopy-height check (fidelity without a reference) | `science/measure.py::_chm_agreement` | Spearman 0.52 vs expert IoU (n=275); ranks chips for review, does not accept or reject |
| Contract agent (Gemini, read-only catalog tools, server-validated proposal, live thinking thread) | `mrv_engine/agent/`, `AgentThread.tsx`, `ContractComposer.tsx`, `ProposalReview.tsx` | Done; tested with scripted and real Gemini |
| Developer confirmation step (edit area/scope before anything runs) | `POST /v1/jobs/{id}/confirm` | Done (compare-and-set; one of 8 racing confirms wins) |
| R2 staging of contract imagery for miners | `mrv_engine/subnet/staging.py` | Done; verified on the real `subnet` bucket (self-test objects removed) |
| Live dispatch of contract chips to SN498 miners | `mrv_engine/subnet/dispatch_worker.py`, `live.py`, `readiness.py` | Done on testnet: chips staged in R2, AnnotationTasks signed by the validator hotkey, artifacts checked with the validator's own code, one version per miner, accepted by inter-miner agreement |
| Frozen chip store (validator exports rewrite `batch_*`) | `mrv_engine/freeze_chips.py` | Done: 321/321 chips, sha256-verified |
| Deployment to mrv.technonucleus.com | `scripts/start_mrv_stack.sh` | See "Production layout" |

## Running locally

```bash
scripts/build_mrv_artifacts.sh             # one-off; CHM windows are cached
scripts/start_mrv_service.sh               # API on 127.0.0.1:8765 (Firebase auth)
cd ~/data-annotation-web && npm run dev    # dashboard proxies /api/mrv -> :8765
```

Tests: `.venv-mrv/bin/python -m pytest tests/mrv -q -p no:cacheprovider -c /dev/null` (56 pass, plus 4 S3 tests that run when `MRV_TEST_S3_*` is set; `MRV_LIVE_GEMINI=1` adds a real-Gemini prompt-injection test).

## Production layout

- Website: Next.js on the VPS (`/var/www/canopymrv`, pm2 `canopymrv`, port 3005). `/api/mrv/*` is proxied
  to `MRV_SERVICE_URL` (default `http://127.0.0.1:8765`).
- MRV service: runs on the GPU workstation next to the SN498 nodes (`scripts/start_mrv_stack.sh`), with
  Firebase auth (project `canopymrv`; `mrv.technonucleus.com` is an authorised domain). A supervised reverse
  SSH tunnel publishes it on the VPS loopback only. If the workstation is down, the workspace shows the
  service as unavailable; nothing falls back.
- Tunnel self-repair (`scripts/mrv_tunnel_loop.sh`): this machine's public IP switches between WAN links, and the VPS
  then keeps the dead SSH session holding port 8765, so the site returned 504 and every reconnect failed. Before
  each connect the loop now closes any listener left on that VPS port. Tested by leaving a stale session holding the port.
- Limits: 30 agent contracts per user per day, 300 across all users (`MRV_AGENT_DAILY_LIMIT`,
  `MRV_AGENT_GLOBAL_DAILY_LIMIT`).

## Subnet SDK: bittensor 10.5 (upgraded 2026-12-08)

bittensor 9.12.2 could no longer decode the testnet runtime (NetUid, stake and consensus are now
newtypes). The neurons now run on bittensor 10.5.0 with async-substrate-interface 2.2 and cyscale.
bittensor 11.x was not used: it replaces Axon, Dendrite and Synapse, which the SN498 protocol is
built on. Port changes: lowercase SDK aliases renamed (`bt.Wallet`, `bt.Subtensor`, ...), CLI parsing
switched on explicitly (`BT_NO_PARSE_CLI_ARGS=false`, off by default in 10.x), and the 9.x
monkeypatch shim (which swallowed metagraph errors) replaced by a password-wallet subclass only.
Checked on testnet: miners sync and serve axons, the validator completed a round and exported to R2,
and the main suite has the same 22 pre-existing failures as before (191 pass). The old environment
is kept as `.venv-neurons-bt9`.

Live dispatch run (2026-12-08, job via API): 19 chips (18.2 MB) staged and verified in `r2://subnet/contracts/<job>/`,
3 miners (UIDs 9, 10, 12) returned 3,215 crowns each in 50-64 s, all artifacts passed the validator's
checks, evidence pack written 172 s after the brief was submitted. All three miners run the same
SegFormer model, so their agreement is reported as *not* independent corroboration.

## What the miners actually label (visual QA, 2026-12-08)

Contact sheets of 8 chips at IoU quantiles (0 to 1) comparing SN498 labels to the TCD reference showed:
- Canopy extent is good where trees contrast with the background (IoU 0.64-0.98).
- Dense, low coastal thicket is missed almost entirely (IoU 0.00 on a coral-rag thicket chip).
- Large single crowns are labelled `group_of_trees`: `template/miner/backends/segformer.py:209` uses a fixed
  3500-pixel cutoff, which is 35 m² at 0.10 m GSD and only 9 m² at 0.05 m. Individual-tree counts are therefore unreliable.
- Closed forest returns a few huge polygons with straight seam cuts, so there is no per-tree delineation.
  (Fixed in c39c137: closed canopy is split along brightness, so crowns are brightness segments, not verified stems.)

## Leaf-off and leaf-out canopy (fixed 2026-12-08)

Measured against the Meta/WRI 1 m canopy height model (trees >= 5 m, cover IoU on the CHM grid). The benchmark is
13 NAIP chips (Great Smoky Mountains, flown 2023-05-04 during leaf-out) and 9 SWISSIMAGE chips (leafless winter
broadleaf). Precision is guarded by mask IoU against expert TCD masks on 24 catalog drone chips.

| | catalog expert IoU | NAIP CHM IoU | Swiss CHM IoU | Swiss audit acceptable |
|---|---|---|---|---|
| before (as the live GPU miners really ran) | 0.743 | 0.653 | 0.917 | 3/9 |
| after | 0.818 | 0.692 | 0.940 | 9/9 |

Causes and fixes (`template/miner/backends/segformer.py`):
1. **1536 px inference never ran on GPU.** It needs ~3.9 GiB, above the 0.18 GPU share, so every image fell back to
   1024 px (`out of memory` was logged 78-96 times per miner log). The model now runs in fp16 (~2 GiB; argmax agrees
   with fp32 on >99.97% of pixels).
2. **Bare crowns are labelled as ground at the fine scale.** Where the image is not green (excess-green index
   < 0.06, Woebbecke et al. 1995), the tree probability is averaged with 1024 and 768 px passes. These have more
   context per receptive field and recognise leafless crowns. Green canopy keeps the 1536 px pass alone: averaging
   everywhere cost 0.02-0.07 IoU on the sharp drone catalog.
3. **Ragged segments were dropped silently.** Outlines pinched at one pixel self-intersect, and the protocol
   rejected them. Pieces are now opened by 3x3 before tracing, and coarser outlines are retried before giving up.
4. **Brightness-watershed slivers along image seams** (5 px strips) failed the box-gaming audit. Pieces thinner
   than ~0.7 m are merged into their neighbour.
5. **Protocol limit of 512 objects per image.** Dense canopy is re-split more coarsely instead of truncated.

Still weak: on the leaf-out NAIP chip a75a7c68, labels cover 0.80 against 0.53 of trees >= 5 m. This is
low regrowth labelled as tree, and CHM IoU there fell from 0.69 to 0.63. The CHM benchmark mostly measures
recall on near-closed forest, so the expert catalog is the precision check.

## Defects found in the existing system (not fixed: they need owner decisions)

1. `FALLBACK_SINGLE_MINER_ENABLED=1` lets single-miner results through consensus. All 338 records are single-miner.
2. The validator's `_on_run_completion` publishes a random pre-labelled batch as the "current round" (`labeled_images: 27`).
3. `batch_1` was script-generated but is attributed to miner UID 7.
4. The miner's Qwen scene analysis silently falls back to a hard-coded default.
5. Per-object confidence is a constant 0.95.
6. The dashboard Overview shows hard-coded "live" figures ("1,083 satellite chips … Baikal Basin", "100% Operational Consensus", fallback "63,510 Canopies Mapped"), and `SignInModal` offers demo wallets with invented balances.
7. The marketing copy says "0.3 m satellite / WorldView-3". The chips are actually ~0.1 m UAV imagery (OpenAerialMap, 2016–2021).
8. The TCD lat/lon columns are swapped in every record.
9. The miner fetches `file://` image URLs (`training_engine._fetch_url_bytes`), so any caller can make a miner read its local files.
10. If an image download fails, the miner returns an empty record, which looks the same as "no trees".
11. `template/api/dummy.py` imports `bittensor.subnets`, which bittensor 10 removed. Nothing imports it.
12. There are 22 pre-existing test failures in the main suite (stale box-only fixtures; `.env` leaking into tests).
