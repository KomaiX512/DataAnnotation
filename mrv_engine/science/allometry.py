"""Scientific model registry: tree allometry for remotely sensed crowns.

Every coefficient below was transcribed from the primary text of

    Jucker T. et al. (2017) Allometric equations for integrating remote sensing
    imagery into forest monitoring programmes. Global Change Biology 23:177-190.
    doi:10.1111/gcb.13388  (accepted manuscript, Cambridge Apollo repository)

Line references ("ms l.NNN") point into that manuscript. Chave et al. (2014)
Eq. 4 is recorded as quoted verbatim by Jucker et al. (ms l.328); Chave is a
co-author of Jucker et al.

Rules (per the Next-Phase spec, section 4):
  * no default equation is authoritative -- every result carries the model id,
    reference and the validity domain it was evaluated against;
  * inputs outside the calibration domain -> abstain (return None + reason),
    never extrapolate silently;
  * models needing an input we do not have (e.g. wood density) are not run.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

FunctionalGroup = Literal["angiosperm", "gymnosperm"]

JUCKER_REF = "Jucker et al. 2017, Global Change Biology 23:177-190, doi:10.1111/gcb.13388"
CHAVE_REF = "Chave et al. 2014, Global Change Biology 20:3177-3190, doi:10.1111/gcb.12629"

# Calibration database ranges, ms l.196-197: "D: ...-293.0 cm; H: 1.3-72.5 m; CD: 0.1-41.0 m;
# AGB: 0.1-76063.5 kg"
JUCKER_DOMAIN = {"H_m": (1.3, 72.5), "CD_m": (0.1, 41.0)}


@dataclass(frozen=True)
class ModelCard:
    model_id: str
    reference: str
    equation: str
    units: dict
    inputs: tuple
    validity: dict
    prediction_sigma_log: float  # sd of ln(obs) - ln(pred) on independent validation trees
    reported_bias_pct: Optional[float]
    notes: str = ""
    source_lines: str = ""
    extra: dict = field(default_factory=dict)


REGISTRY: dict[str, ModelCard] = {
    "jucker2017_eq7_agb_from_h_cd": ModelCard(
        model_id="jucker2017_eq7_agb_from_h_cd",
        reference=JUCKER_REF,
        equation="AGB = (0.016 + aG) * (H*CD)^(2.013 + bG) * exp(0.204^2/2); "
                 "gymnosperm aG=0.093 bG=-0.223, angiosperm aG=bG=0",
        units={"AGB": "kg dry mass", "H": "m", "CD": "m"},
        inputs=("H_m", "CD_m", "functional_group"),
        validity=JUCKER_DOMAIN,
        prediction_sigma_log=0.69,  # ms l.396 "The estimated sigma_v of the model was 0.69"
        reported_bias_pct=-4.3,     # ms l.408 "bias = -4.3%"
        notes="Approach 2 of Jucker et al.: AGB directly from crown architecture; no wood density "
              "needed. Validated against 2,395 harvested trees; RMSE 1.70 Mg (ms l.410).",
        source_lines="ms l.386-396, 407-410",
    ),
    "jucker2017_eq6_d_from_h_cd": ModelCard(
        model_id="jucker2017_eq6_d_from_h_cd",
        reference=JUCKER_REF,
        equation="D = 0.557 * (H*CD)^0.809 * exp(0.056^2/2)",
        units={"D": "cm", "H": "m", "CD": "m"},
        inputs=("H_m", "CD_m"),
        validity=JUCKER_DOMAIN,
        prediction_sigma_log=0.45,  # ms l.373-374
        reported_bias_pct=-1.2,     # ms l.370
        notes="Global stem-diameter model; RMSE 9.7 cm (ms l.370). Diameter is reported as a "
              "derived attribute only -- crowns are not necessarily stems.",
        source_lines="ms l.366-374",
    ),
    "chave2014_eq4_agb_from_rho_d_h": ModelCard(
        model_id="chave2014_eq4_agb_from_rho_d_h",
        reference=CHAVE_REF + " (as quoted in " + JUCKER_REF + ", ms l.328)",
        equation="AGB = 0.0673 * (rho*D^2*H)^0.976 * exp(0.357^2/2)",
        units={"AGB": "kg", "rho": "g cm-3", "D": "cm", "H": "m"},
        inputs=("rho_g_cm3", "D_cm", "H_m"),
        validity={"D_cm": (5.0, 212.0)},
        prediction_sigma_log=0.357,
        reported_bias_pct=30.1,  # ms l.403-404: +30.1% when fed Eq.6-predicted D
        notes="Requires wood density. Not run unless a wood density is supplied with a source; "
              "Jucker et al. found +27.7% to +30.1% overestimation in their harvested set.",
        source_lines="ms l.325-334, 398-405",
    ),
}

# Carbon conversion. CF=0.47: IPCC 2006 GL Vol.4 Ch.4 Table 4.3 default (confirmed via
# secondary source, Carbon Balance & Management 2024 doi:10.1186/s13021-024-00272-2; the
# primary PDF could not be retrieved from this environment -- see docs/MRV_RESEARCH_NOTES.md).
CARBON_FRACTION = 0.47
CARBON_FRACTION_REF = "IPCC 2006 Guidelines Vol.4 Ch.4 Table 4.3 (default 0.47)"
CO2_PER_C = 44.0 / 12.0  # molecular mass ratio CO2/C


@dataclass
class Abstention:
    reason: str


def _in_domain(card: ModelCard, **vals: float) -> Optional[Abstention]:
    for key, (lo, hi) in card.validity.items():
        v = vals.get(key)
        if v is None or not math.isfinite(v):
            return Abstention(f"missing {key}")
        if not (lo <= v <= hi):
            return Abstention(f"{key}={v:.2f} outside calibration range [{lo}, {hi}] of {card.model_id}")
    return None


def agb_jucker_eq7(H_m: float, CD_m: float, group: FunctionalGroup) -> float | Abstention:
    card = REGISTRY["jucker2017_eq7_agb_from_h_cd"]
    bad = _in_domain(card, H_m=H_m, CD_m=CD_m)
    if bad:
        return bad
    aG, bG = (0.093, -0.223) if group == "gymnosperm" else (0.0, 0.0)
    return (0.016 + aG) * (H_m * CD_m) ** (2.013 + bG) * math.exp(0.204 ** 2 / 2)


def dbh_jucker_eq6(H_m: float, CD_m: float) -> float | Abstention:
    card = REGISTRY["jucker2017_eq6_d_from_h_cd"]
    bad = _in_domain(card, H_m=H_m, CD_m=CD_m)
    if bad:
        return bad
    return 0.557 * (H_m * CD_m) ** 0.809 * math.exp(0.056 ** 2 / 2)


def agb_chave2014_eq4(rho_g_cm3: float, D_cm: float, H_m: float) -> float | Abstention:
    card = REGISTRY["chave2014_eq4_agb_from_rho_d_h"]
    bad = _in_domain(card, D_cm=D_cm)
    if bad:
        return bad
    if not (0.1 <= rho_g_cm3 <= 1.5):
        return Abstention(f"wood density {rho_g_cm3} g/cm3 implausible")
    return 0.0673 * (rho_g_cm3 * D_cm ** 2 * H_m) ** 0.976 * math.exp(0.357 ** 2 / 2)


def crown_diameter_from_area(area_m2: float) -> float:
    """Equivalent-circle crown diameter, the convention for CD from crown polygons."""
    return 2.0 * math.sqrt(max(area_m2, 0.0) / math.pi)


def model_cards() -> list[dict]:
    return [card.__dict__ for card in REGISTRY.values()]
