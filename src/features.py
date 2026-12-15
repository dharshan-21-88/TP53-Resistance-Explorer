"""Independent sequence, domain, and physicochemical feature engineering for TP53.

All features are derived strictly from (wt_aa, position, mut_aa) and canonical
amino-acid constants, without using experimental assays or third-party scores.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

import pandas as pd
from Bio.Align import substitution_matrices

CANONICAL_AAS = tuple("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_AA_SET = set(CANONICAL_AAS)
MISSENSE_PATTERN = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")

# Load BLOSUM62 once at module import for deterministic lookups
_BLOSUM62 = substitution_matrices.load("BLOSUM62")

# Canonical TP53 protein domain intervals (UniProt P04637, residues 1-393)
TP53_DOMAINS: List[Tuple[int, int, str]] = [
    (1, 61, "TAD"),
    (62, 93, "PRD"),
    (94, 292, "DBD"),
    (293, 324, "NLS_Linker"),
    (325, 356, "OD"),
    (357, 363, "Linker"),
    (364, 393, "CTD"),
]

# Amino-acid properties:
# mw: average amino-acid molecular weight (Da)
# kd: Kyte-Doolittle (1982) hydropathy index
# pol: Grantham (1974) polarity
# comp: Grantham (1974) side-chain atomic composition
# vol: Grantham (1974) molecular volume
# charge: approximate physiological net charge at pH 7.4
AA_PROPERTIES: Dict[str, Dict[str, float]] = {
    "A": {"mw": 89.09, "kd": 1.8, "pol": 8.1, "comp": 0.00, "vol": 31.0, "charge": 0.0},
    "R": {"mw": 174.20, "kd": -4.5, "pol": 10.5, "comp": 0.65, "vol": 124.0, "charge": 1.0},
    "N": {"mw": 132.12, "kd": -3.5, "pol": 11.6, "comp": 1.33, "vol": 56.0, "charge": 0.0},
    "D": {"mw": 133.10, "kd": -3.5, "pol": 13.0, "comp": 1.38, "vol": 54.0, "charge": -1.0},
    "C": {"mw": 121.16, "kd": 2.5, "pol": 5.5, "comp": 2.75, "vol": 55.0, "charge": 0.0},
    "Q": {"mw": 146.15, "kd": -3.5, "pol": 10.5, "comp": 0.89, "vol": 85.0, "charge": 0.0},
    "E": {"mw": 147.13, "kd": -3.5, "pol": 12.3, "comp": 0.92, "vol": 83.0, "charge": -1.0},
    "G": {"mw": 75.07, "kd": -0.4, "pol": 9.0, "comp": 0.74, "vol": 3.0, "charge": 0.0},
    "H": {"mw": 155.16, "kd": -3.2, "pol": 10.4, "comp": 0.58, "vol": 96.0, "charge": 0.1},
    "I": {"mw": 131.17, "kd": 4.5, "pol": 5.2, "comp": 0.00, "vol": 111.0, "charge": 0.0},
    "L": {"mw": 131.17, "kd": 3.8, "pol": 4.9, "comp": 0.00, "vol": 111.0, "charge": 0.0},
    "K": {"mw": 146.19, "kd": -3.9, "pol": 11.3, "comp": 0.33, "vol": 119.0, "charge": 1.0},
    "M": {"mw": 149.21, "kd": 1.9, "pol": 5.7, "comp": 0.00, "vol": 105.0, "charge": 0.0},
    "F": {"mw": 165.19, "kd": 2.8, "pol": 5.2, "comp": 0.00, "vol": 132.0, "charge": 0.0},
    "P": {"mw": 115.13, "kd": -1.6, "pol": 8.0, "comp": 0.39, "vol": 32.5, "charge": 0.0},
    "S": {"mw": 105.09, "kd": -0.8, "pol": 9.2, "comp": 1.42, "vol": 32.0, "charge": 0.0},
    "T": {"mw": 119.12, "kd": -0.7, "pol": 8.6, "comp": 0.71, "vol": 61.0, "charge": 0.0},
    "W": {"mw": 204.23, "kd": -0.9, "pol": 5.4, "comp": 0.13, "vol": 170.0, "charge": 0.0},
    "Y": {"mw": 181.19, "kd": -1.3, "pol": 6.2, "comp": 0.20, "vol": 136.0, "charge": 0.0},
    "V": {"mw": 117.15, "kd": 4.2, "pol": 5.9, "comp": 0.00, "vol": 84.0, "charge": 0.0},
}

CATEGORICAL_FEATURES = ["wt_aa", "mut_aa", "domain"]

NUMERIC_FEATURES = [
    "position",
    "blosum62",
    "grantham_distance",
    "wt_mw",
    "mut_mw",
    "delta_mw",
    "abs_delta_mw",
    "wt_hydrophobicity",
    "mut_hydrophobicity",
    "delta_hydrophobicity",
    "abs_delta_hydrophobicity",
    "wt_polarity",
    "mut_polarity",
    "delta_polarity",
    "abs_delta_polarity",
    "wt_volume",
    "mut_volume",
    "delta_volume",
    "abs_delta_volume",
    "wt_charge",
    "mut_charge",
    "delta_charge",
    "abs_delta_charge",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def parse_aachange(raw_value: object) -> Tuple[str, int, str]:
    """Validate and parse a canonical TP53 single-residue missense variant (e.g. 'Y220C')."""
    if raw_value is None or (isinstance(raw_value, float) and math.isnan(raw_value)):
        raise ValueError("Mutation identifier is empty.")

    text = str(raw_value).strip().upper()
    if not text:
        raise ValueError("Mutation identifier is empty.")

    match = MISSENSE_PATTERN.fullmatch(text)
    if not match:
        raise ValueError(
            f"Invalid missense format '{raw_value}'. Expected single-letter canonical format "
            "such as Y220C or V147L (stop codons 'X', frameshifts, and indels are excluded)."
        )

    wt_aa, pos_str, mut_aa = match.groups()
    position = int(pos_str)

    if position < 1 or position > 393:
        raise ValueError(
            f"Residue position {position} is outside human TP53 length (1–393)."
        )
    if wt_aa == mut_aa:
        raise ValueError(
            f"'{text}' is synonymous (wild-type and mutant amino acids are both {wt_aa})."
        )

    return wt_aa, position, mut_aa


def get_tp53_domain(position: int) -> str:
    """Return the canonical TP53 domain label for residue position 1–393."""
    for start, end, label in TP53_DOMAINS:
        if start <= position <= end:
            return label
    raise ValueError(f"Position {position} is outside TP53 residue range 1–393.")


def compute_grantham_distance(wt_aa: str, mut_aa: str) -> float:
    """Compute Grantham (1974) physicochemical distance between two canonical amino acids."""
    a = AA_PROPERTIES[wt_aa]
    b = AA_PROPERTIES[mut_aa]
    d_comp = a["comp"] - b["comp"]
    d_pol = a["pol"] - b["pol"]
    d_vol = a["vol"] - b["vol"]
    raw_dist = math.sqrt(1.833 * d_comp**2 + 0.1018 * d_pol**2 + 0.000399 * d_vol**2)
    return round(50.723 * raw_dist, 2)


def compute_blosum62(wt_aa: str, mut_aa: str) -> float:
    """Return BLOSUM62 substitution score for wt_aa -> mut_aa."""
    return float(_BLOSUM62[wt_aa, mut_aa])


def featurize_variant(aa_change: object) -> Dict[str, object]:
    """Parse a canonical missense AAchange string and compute all independent features."""
    wt_aa, position, mut_aa = parse_aachange(aa_change)
    wt = AA_PROPERTIES[wt_aa]
    mut = AA_PROPERTIES[mut_aa]

    delta_mw = round(mut["mw"] - wt["mw"], 3)
    delta_kd = round(mut["kd"] - wt["kd"], 3)
    delta_pol = round(mut["pol"] - wt["pol"], 3)
    delta_vol = round(mut["vol"] - wt["vol"], 3)
    delta_chg = round(mut["charge"] - wt["charge"], 3)

    return {
        "AAchange": f"{wt_aa}{position}{mut_aa}",
        "wt_aa": wt_aa,
        "mut_aa": mut_aa,
        "position": position,
        "domain": get_tp53_domain(position),
        "blosum62": compute_blosum62(wt_aa, mut_aa),
        "grantham_distance": compute_grantham_distance(wt_aa, mut_aa),
        "wt_mw": wt["mw"],
        "mut_mw": mut["mw"],
        "delta_mw": delta_mw,
        "abs_delta_mw": round(abs(delta_mw), 3),
        "wt_hydrophobicity": wt["kd"],
        "mut_hydrophobicity": mut["kd"],
        "delta_hydrophobicity": delta_kd,
        "abs_delta_hydrophobicity": round(abs(delta_kd), 3),
        "wt_polarity": wt["pol"],
        "mut_polarity": mut["pol"],
        "delta_polarity": delta_pol,
        "abs_delta_polarity": round(abs(delta_pol), 3),
        "wt_volume": wt["vol"],
        "mut_volume": mut["vol"],
        "delta_volume": delta_vol,
        "abs_delta_volume": round(abs(delta_vol), 3),
        "wt_charge": wt["charge"],
        "mut_charge": mut["charge"],
        "delta_charge": delta_chg,
        "abs_delta_charge": round(abs(delta_chg), 3),
    }


def featurize_variants(aa_changes: pd.Series) -> pd.DataFrame:
    """Compute independent feature DataFrame for a Series of valid canonical AAchange strings."""
    records = [featurize_variant(val) for val in aa_changes]
    return pd.DataFrame(records)
