# Canopy MRV: research notes behind the measurement engine

These notes record what each number in `mrv_engine/science` rests on, what was verified against a primary source, and what was not. When a claim could not be checked against a primary source, it says so.

## 1. What 2D imagery can and cannot give you

| Quantity | Possible from RGB imagery alone? | What we do |
|---|---|---|
| Crown outlines, crown area, canopy cover | Yes. This is what the SN498 miners label. | Measured in an equal-area (chip-centred LAEA) projection; reported in ha and %. |
| Tree height | No. An RGB orthophoto has no height signal. | Sampled from an external canopy height model (section 2). |
| Stem diameter (DBH) | No. Stems are hidden under crowns. | Not reported as a measurement. Jucker Eq. 6 can predict it from H x CD, but it is used only internally. |
| Biomass / carbon | Only through allometry: H + crown diameter, then AGB. | Jucker et al. 2017 Eq. 7 with Monte Carlo uncertainty; always labelled "indicative, not field-validated". |
| Species | Not reliably at these resolutions without local training data. | Not inferred. The customer may *declare* a functional group (angiosperm/gymnosperm), and the declaration is recorded as such. |
| Stems per hectare | No. Crowns are not stems (clusters, multi-stem trees). | Explicitly `null`. |

## 2. Height: Meta/WRI global 1 m canopy height map

- Tolan et al. 2024, *Remote Sensing of Environment* 300:113888. The global 1 m CHM is derived from Maxar imagery with a self-supervised DINOv2 encoder, trained on aerial lidar.
- Reported accuracy: MAE 2.8 m, mean error 0.6 m.
- Data: public S3 bucket `dataforgood-fb-data`. The tiles are EPSG:3857, uint8 metres, and **not internally tiled**, so a windowed read takes about 14 s. We cache the windows per chip.
- How we use the error: we treat CHM error as roughly half-normal-equivalent, σ = MAE·√(π/2) = 3.51 m. One offset is **shared across a whole job** (systematic), not drawn per tree; drawing it per tree would shrink the uncertainty artificially.
- Known problem (observed, not hypothetical): on the coastal Tanzanian chips, 22–78% of subnet crowns have a CHM height < 1.3 m. The causes are a temporal mismatch (UAV imagery from 2016–2021 against a CHM built from different-date Maxar imagery) and the CHM's weakness on small, sparse trees. Crowns below Jucker's calibration domain are **abstained on**, not extrapolated.
- `CHM_acquisition_date` raw values (e.g. 19, 20) were not interpreted; they are stored raw and flagged as unverified.

## 3. Allometry: Jucker et al. 2017

Jucker, T. et al. (2017) *Allometric equations for integrating remote sensing imagery into forest monitoring programmes.* Global Change Biology 23:177–190. doi:10.1111/gcb.13388. Equations were checked against the author manuscript text (pdftotext of the repository copy).

- **Eq. 7 (used):** AGB (kg) = (0.016 + a_G) · (H · CD)^(2.013 + b_G) · exp(σ²/2) with σ = 0.204.
  - Gymnosperms: a_G = 0.093, b_G = −0.223. Angiosperms: a_G = b_G = 0.
  - Paper-reported performance: residual σ_v = 0.69 (log scale), bias −4.3%, RMSE 1.70 Mg.
- **Eq. 6 (D from H·CD):** D (cm) = 0.557 · (H · CD)^0.809 · exp(0.056²/2); σ_v = 0.45, bias −1.2%.
- **Calibration domain:** H 1.3–72.5 m, CD 0.1–41 m. Outside this range the engine abstains.
- **Why not Chave 2014:** Chave et al. 2014 Eq. 4, AGB = 0.0673·(ρD²H)^0.976, needs wood density ρ and measured D. Jucker reports a +30.1% bias when Chave is fed D predicted from crowns. The function exists (`agb_chave2014_eq4`) for cases where field ρ and D are supplied, but the pipeline does not use it.
- **Functional group:** if the customer does not declare one, it is drawn per Monte Carlo draw from an ecoregion prior (`P_GYMNOSPERM_BY_BIOME`). Those priors are **assumptions, not literature values**, and are labelled as such in code and output.

## 4. Biomass to carbon to CO2e

- Carbon fraction 0.47: the IPCC 2006 Guidelines, Vol. 4 Ch. 4, Table 4.3 default. **Caveat:** the IPCC PDF returned HTTP 403 from this environment, so the value was confirmed through a secondary source that cites the table, not from the PDF itself.
- CO2e = C × 44/12.
- Pools: **above-ground live trees only.** Below-ground biomass, deadwood, litter and soil are excluded and listed as excluded in every output.

## 5. Uncertainty model (1000 Monte Carlo draws)

| Source | Distribution | Scope |
|---|---|---|
| CHM height error | Normal, σ = 3.51 m | Shared across the job |
| Crown-area error | Log-normal, sd = 0.1279 | Shared; this is the empirical robust sd of subnet vs TCD cover log-ratio (n = 275) |
| Allometric residual | Log-normal, σ = 0.69, mean-preserving | Independent per tree |
| Functional group | Bernoulli from ecoregion prior (unless declared) | Per draw |

Outputs are reported as p05 / p50 / p95 plus the mean. The interval is wide on purpose: it is the honest result of combining a ±2.8 m-class height source with a log-σ 0.69 allometry.

## 6. Label quality of the subnet (measured, not claimed)

The reference is the Restor OAM-TCD expert crown annotations (CC-BY 4.0). These are expert image labels, **not field data**. Chips were matched to TCD images by content (32-px grayscale cosine ≥ 0.98 with margin ≥ 0.02, then full-resolution MAD ≤ 2.08/255). All 338 records matched, giving 321 unique chips.

| Metric (subnet vs TCD cover) | n | mean | median |
|---|---|---|---|
| IoU, all chips | 316 | 0.710 | 0.764 |
| IoU, TCD **test** split (headline) | 84 | **0.695** | 0.781 |
| IoU, TCD train split | 232 | 0.715 | 0.760 |
| Precision | 316 | 0.884 | 0.911 |
| Recall | 316 | 0.782 | 0.862 |

- Quote the test-split figure. The miners' SegFormer weights were trained on the TCD train split, so train-split agreement is optimistic.
- The cover bias factor (subnet / reference) is 0.943: the subnet under-segments slightly.
- `batch_1` is excluded: it was script-generated (`deploy_clean_commercial_batch.py`) and mislabelled as miner UID 7.
- Every remaining record comes from a single miner. No chip has a second independent labelling, so inter-miner corroboration is reported as zero, not inferred.
- Per-object confidence in the records is constant (0.95), so it is not used as a probability.

## 7. Not done: what the request asked for that the evidence does not support yet

- **Carbon uptake (sequestration) rates by tree category.** This needs growth-rate tables (e.g. IPCC 2019 Refinement Vol. 4 Ch. 4 Tables 4.9/4.10). They could not be retrieved, so no rate is shipped. A single-date image gives a stock, not a rate; a rate also needs a time series.
- **Wood-density defaults by species.** Not shipped, for the same retrieval reason, and they are only needed for the Chave pathway.
- **Species identification.** Not attempted from RGB. The customer's declaration is recorded as a declaration.

## Sources

- Jucker et al. 2017, GCB: https://doi.org/10.1111/gcb.13388 (manuscript: repository.cam.ac.uk; HAL hal-01824479)
- Tolan et al. 2024, RSE (Meta/WRI 1 m CHM): arXiv 2304.07213; ai.meta.com publication page
- Chave et al. 2014, GCB: forestgeo.si.edu publication page
- IPCC 2006 Guidelines Vol. 4 Ch. 4 (Forest Land): ipcc-nggip.iges.or.jp, V4_04_Ch4_Forest_Land (primary PDF 403 here; value via secondary source)
- Restor OAM-TCD dataset: huggingface.co/datasets/restor/tcd
- Background on remote-sensing allometry use: Carbon Balance and Management, s13021-024-00272-2
