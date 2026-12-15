"""Interactive residue-level structural explorer backed by audited 4HJE features."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.features import get_tp53_domain, parse_aachange
from src.predictor import AMINO_ACID_NAMES, DOMAIN_PLAIN_DESCRIPTIONS, search_mutations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCTURE_4HJE_PATH = PROJECT_ROOT / "data" / "processed" / "tp53_4hje_structural_features.csv"

MEASUREMENT_DEFINITIONS = [
    {
        "key": "rsa_isolated_chain_a",
        "label": "Relative Solvent Accessibility (RSA, Isolated Chain A)",
        "unit": "fraction (0–1)",
        "format": "float4",
        "explanation": (
            "Measures how exposed the wild-type residue is to water/solvent in isolated "
            "Chain A of 4HJE (Shrake-Rupley SASA divided by Tien et al. maximum ASA). "
            "Values near 0 indicate a buried core residue; higher values indicate a "
            "surface-exposed residue."
        ),
    },
    {
        "key": "rsa_dna_bound_chain_a",
        "label": "Relative Solvent Accessibility (RSA, DNA-Bound Context)",
        "unit": "fraction (0–1)",
        "format": "float4",
        "explanation": (
            "Same RSA calculation computed with the co-crystallized DNA duplex present. "
            "If lower than isolated Chain A RSA, the bound DNA partially shields this "
            "residue from solvent."
        ),
    },
    {
        "key": "protein_contact_count_5a",
        "label": "Protein Contact Count (within 5.0 Å)",
        "unit": "residues",
        "format": "int",
        "explanation": (
            "Number of other wild-type TP53 amino-acid residues within 5.0 Å (heavy-atom "
            "distance). Higher counts reflect denser local packing inside the domain."
        ),
    },
    {
        "key": "protein_dna_contact_count_5a",
        "label": "Protein–DNA Contact Count (within 5.0 Å)",
        "unit": "nucleotides",
        "format": "int",
        "explanation": (
            "Number of DNA nucleotides within 5.0 Å of this residue in the 4HJE "
            "DNA-bound complex. Zero means the residue is modelled in 4HJE without direct "
            "DNA contact; unmapped positions outside 92–291 remain NaN, never zero."
        ),
    },
    {
        "key": "dist_to_dna",
        "label": "Minimum Distance to DNA",
        "unit": "Å",
        "format": "float2",
        "explanation": (
            "Shortest heavy-atom distance (in Ångströms) from this wild-type residue "
            "to any atom of the bound DNA strands in 4HJE."
        ),
    },
    {
        "key": "dist_to_zn",
        "label": "Minimum Distance to Structural Zinc (Zn²⁺)",
        "unit": "Å",
        "format": "float2",
        "explanation": (
            "Shortest heavy-atom distance (in Ångströms) to the structural zinc ion "
            "coordinated by C176, H179, C238, and C242."
        ),
    },
]

PDB_9BR4_CONTEXT = {
    "pdb_id": "9BR4",
    "chain": "B",
    "title": "p53 Y220C DNA-binding domain complexed with small-molecule reactivator PC-9859",
    "method": "X-ray crystallography (1.70 Å)",
    "ligand": "PC-9859 (chemical component A1ARZ), plus Zn²⁺ and Cl⁻",
    "coverage": "Residues 93–292 (200 modelled residues; 92 missing from full 1–393 TP53)",
    "engineered_background": (
        "Thermostabilized construct carrying four background stabilizing mutations "
        "(M133L, V203A, N239Y, N268D) and N-terminal expression substitutions (P92G, L93S), "
        "plus 8 altloc residues and 8 residues with incomplete side-chain heavy atoms."
    ),
    "citation": "Vu et al. (2025), ACS Medicinal Chemistry Letters, DOI: 10.1021/acsmedchemlett.4c00379",
    "caveat": (
        "PDB 9BR4 is shown strictly as separate Y220C structural context. PC-9859 is not "
        "identical to clinical rezatapopt (PC14586), 9BR4 measurements are never mixed with "
        "wild-type 4HJE features, and structural proximity to the Y220C pocket does not "
        "prove altered drug binding or clinical resistance."
    ),
}


@lru_cache(maxsize=1)
def _load_4hje_table() -> Dict[int, Dict[str, object]]:
    """Load audited 4HJE canonical-position structural features keyed by canonical position."""
    if not STRUCTURE_4HJE_PATH.exists():
        return {}
    df = pd.read_csv(STRUCTURE_4HJE_PATH)
    records: Dict[int, Dict[str, object]] = {}
    for row in df.to_dict(orient="records"):
        pos = int(row["position"])
        records[pos] = row
    return records


def _build_plain_summary(
    position: int,
    canon_wt: str,
    has_structure: bool,
    row: Dict[str, object],
) -> Dict[str, str]:
    """Generate beginner-friendly explanations of exposure, DNA proximity, and zinc proximity."""
    wt_name = AMINO_ACID_NAMES.get(canon_wt, canon_wt)
    domain = get_tp53_domain(position)
    domain_desc = DOMAIN_PLAIN_DESCRIPTIONS.get(domain, domain)

    if not has_structure:
        return {
            "wt_name": wt_name,
            "domain_plain": domain_desc,
            "exposure_label": "Outside 4HJE Coverage",
            "exposure_summary": (
                f"Residue {position} ({wt_name}) lies outside the crystallized PDB 4HJE fragment "
                "(residues 92–291), so 3D surface exposure cannot be read from this structure."
            ),
            "dna_label": "Outside 4HJE Coverage",
            "dna_summary": (
                "No 4HJE crystal coordinates exist for this position, so distance to DNA is missing "
                "(NaN) and never replaced with zero."
            ),
            "zn_label": "Outside 4HJE Coverage",
            "zn_summary": (
                "No 4HJE crystal coordinates exist for this position, so distance to the structural "
                "zinc ion is missing (NaN)."
            ),
        }

    rsa_iso = float(row["rsa_isolated_chain_a"])
    dna_contacts = float(row["protein_dna_contact_count_5a"])
    dist_dna = float(row["dist_to_dna"])
    dist_zn = float(row["dist_to_zn"])

    if rsa_iso < 0.15:
        exposure_label = "Mostly Buried Core"
        exposure_summary = (
            f"Wild-type {wt_name} ({canon_wt}) at position {position} is tucked inside the folded core "
            "of the protein rather than sitting on the outer water-facing surface."
        )
    elif rsa_iso < 0.35:
        exposure_label = "Partially Exposed"
        exposure_summary = (
            f"Wild-type {wt_name} ({canon_wt}) at position {position} sits partly sheltered and partly "
            "accessible to surrounding water along the domain exterior."
        )
    else:
        exposure_label = "Surface Exposed"
        exposure_summary = (
            f"Wild-type {wt_name} ({canon_wt}) at position {position} sits on the outer surface of the "
            "protein core, exposed to the surrounding aqueous environment."
        )

    if dna_contacts > 0:
        dna_label = "Directly Contacts DNA"
        dna_summary = (
            "In the static wild-type 4HJE DNA-bound crystal structure, this residue sits directly next "
            "to the bound DNA molecule."
        )
    elif dist_dna < 10.0:
        dna_label = "Near DNA Interface"
        dna_summary = (
            "This residue sits close to the DNA-binding region in 4HJE, though not within the direct "
            "5 Å contact cutoff."
        )
    else:
        dna_label = "Away from DNA"
        dna_summary = (
            "In the static 4HJE complex, this residue sits away from the direct DNA-binding surface."
        )

    if position in {176, 179, 238, 242}:
        zn_label = "Coordinates Structural Zn²⁺"
        zn_summary = (
            "This is one of the four TP53 residues (C176, H179, C238, C242) that directly hold the "
            "structural zinc ion stabilizing the DNA-binding domain."
        )
    elif dist_zn < 8.0:
        zn_label = "Near Zinc-Binding Site"
        zn_summary = (
            "This residue sits close to the structural zinc-binding pocket, though it is not one of the "
            "four direct coordinating side chains."
        )
    else:
        zn_label = "Away from Zinc Site"
        zn_summary = (
            "This residue sits well outside the immediate structural zinc coordination pocket."
        )

    return {
        "wt_name": wt_name,
        "domain_plain": domain_desc,
        "exposure_label": exposure_label,
        "exposure_summary": exposure_summary,
        "dna_label": dna_label,
        "dna_summary": dna_summary,
        "zn_label": zn_label,
        "zn_summary": zn_summary,
    }


def _format_measurement(raw_val: object, fmt: str) -> Optional[str]:
    """Format a numeric structural measurement, preserving NaN as None."""
    if raw_val is None or pd.isna(raw_val):
        return None
    val = float(raw_val)
    if fmt == "int":
        return str(int(round(val)))
    if fmt == "float2":
        return f"{val:.2f}"
    return f"{val:.4f}"


def lookup_residue_structure(
    position_raw: object = None,
    mutation_raw: object = None,
    query_raw: object = None,
) -> Dict[str, object]:
    """Resolve a canonical TP53 position (1–393) or mutation and return 4HJE structure details."""
    table = _load_4hje_table()
    error: Optional[str] = None
    target_pos: Optional[int] = None
    query_mutation: Optional[str] = None
    note: Optional[str] = None

    query_str = str(query_raw).strip() if query_raw is not None else ""
    mut_str = str(mutation_raw).strip() if mutation_raw is not None else ""
    pos_str = str(position_raw).strip() if position_raw is not None else ""

    if query_str:
        if query_str.isdigit() or (query_str.startswith("-") and query_str[1:].isdigit()):
            pos_val = int(query_str)
            if 1 <= pos_val <= 393:
                target_pos = pos_val
            else:
                error = f"Residue position {pos_val} is outside canonical human TP53 (1–393)."
        else:
            try:
                _, parsed_pos, _ = parse_aachange(query_str)
                target_pos = parsed_pos
                query_mutation = query_str.upper()
            except ValueError as exc:
                error = str(exc)
    elif mut_str:
        try:
            _, parsed_pos, _ = parse_aachange(mut_str)
            query_mutation = mut_str.upper()
            if pos_str:
                if pos_str.isdigit() and 1 <= int(pos_str) <= 393:
                    pos_val = int(pos_str)
                    target_pos = pos_val
                    if pos_val != parsed_pos:
                        note = (
                            f"Requested position {pos_val} differs from {query_mutation} "
                            f"(position {parsed_pos}); showing structure at position {pos_val}."
                        )
                else:
                    error = f"Residue position '{pos_str}' must be an integer between 1 and 393."
            else:
                target_pos = parsed_pos
        except ValueError as exc:
            error = str(exc)
    elif pos_str:
        if pos_str.isdigit() or (pos_str.startswith("-") and pos_str[1:].isdigit()):
            pos_val = int(pos_str)
            if 1 <= pos_val <= 393:
                target_pos = pos_val
            else:
                error = f"Residue position {pos_val} is outside canonical human TP53 (1–393)."
        else:
            error = f"Residue position '{pos_str}' must be an integer between 1 and 393."
    else:
        target_pos = 220
        query_mutation = "Y220C"

    residue_data: Optional[Dict[str, object]] = None
    variants_at_pos: List[Dict[str, object]] = []

    if error is None and target_pos is not None:
        row = table.get(target_pos)
        if row is None:
            error = f"Audited 4HJE structural table does not contain canonical position {target_pos}."
        else:
            has_structure = bool(int(row.get("has_dbd_structure", 0)) == 1)
            pdb_wt = row.get("pdb_wt_aa")
            pdb_wt_clean = None if pd.isna(pdb_wt) or str(pdb_wt).strip() == "" else str(pdb_wt)
            canon_wt = str(row["canonical_wt_aa"])

            measurements = []
            for spec in MEASUREMENT_DEFINITIONS:
                key = spec["key"]
                raw_val = row.get(key)
                formatted = _format_measurement(raw_val, spec["format"]) if has_structure else None
                measurements.append(
                    {
                        "key": key,
                        "label": spec["label"],
                        "unit": spec["unit"],
                        "explanation": spec["explanation"],
                        "available": formatted is not None,
                        "formatted": formatted,
                        "raw": None if (not has_structure or raw_val is None or pd.isna(raw_val)) else float(raw_val),
                    }
                )

            plain_summary = _build_plain_summary(target_pos, canon_wt, has_structure, row)
            residue_data = {
                "position": target_pos,
                "canonical_wt_aa": canon_wt,
                "wt_name": plain_summary["wt_name"],
                "pdb_wt_aa": pdb_wt_clean,
                "domain": get_tp53_domain(target_pos),
                "domain_plain": plain_summary["domain_plain"],
                "has_dbd_structure": has_structure,
                "plain": plain_summary,
                "measurements": measurements,
                "mapping_note": (
                    f"Mapped via PDBe SIFTS / mmCIF canonical numbering to UniProt P04637 position {target_pos} "
                    f"(4HJE Chain A residue matches canonical wild-type {canon_wt})."
                    if has_structure
                    else (
                        f"Canonical position {target_pos} ({canon_wt}, domain {get_tp53_domain(target_pos)}) "
                        "lies outside 4HJE Chain A construct coverage (residues 92–291). "
                        "Structural values remain missing (NaN) and are never substituted with zero."
                    )
                ),
            }

            mut_lookup = search_mutations(query=str(target_pos), limit=25, page=1)
            variants_at_pos = mut_lookup.get("records", [])

    return {
        "error": error,
        "note": note,
        "query_input": query_str or (pos_str if pos_str else (query_mutation or "220")),
        "query_mutation": query_mutation,
        "residue": residue_data,
        "variants_at_position": variants_at_pos,
        "pdb_4hje_meta": {
            "pdb_id": "4HJE",
            "chain": "A",
            "canonical_uniprot": "P04637",
            "citation": "Chen et al. (2013), Nucleic Acids Research, DOI: 10.1093/nar/gkt584",
            "covered_range": "92–291 (200 of 393 canonical residues; 1,180 of 2,308 labelled variants)",
            "missing_ranges": "1–91 and 292–393 (193 residues kept as NaN)",
        },
        "pdb_9br4": PDB_9BR4_CONTEXT,
    }
