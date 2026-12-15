"""Deterministic wild-type structural feature extraction from PDB 4HJE (Chain A).

Maps PDB 4HJE Chain A residues strictly via mmCIF _struct_ref_seq and
_pdbx_poly_seq_scheme to canonical human TP53 (UniProt P04637, residues 1-393),
validates wild-type amino-acid identity, and extracts:
- rsa_isolated_chain_a: Relative solvent accessibility on isolated Chain A (primary)
- rsa_dna_bound_chain_a: Relative solvent accessibility on Chain A + DNA (E, F)
- protein_contact_count_5a: Intra-chain protein heavy-atom contacts (<= 5.0 A)
- protein_dna_contact_count_5a: Protein-DNA nucleotide contacts (<= 5.0 A)
- dist_to_dna: Minimum heavy-atom distance (A) to DNA chains E, F
- dist_to_zn: Minimum heavy-atom distance (A) to Chain A structural Zn2+ ion

Outputs (without modifying data/processed/tp53_functional_dataset.csv):
- data/processed/tp53_4hje_structural_features.csv
- data/processed/tp53_functional_with_structure.csv
- reports/structural_feature_extraction.md
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, NeighborSearch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.SASA import ShrakeRupley

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CIF_PATH = PROJECT_ROOT / "data" / "structures" / "4HJE.cif"
ISHI_PATH = PROJECT_ROOT / "data" / "FunctionIshiokaDownload_r21.csv"
FUNCTIONAL_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "tp53_functional_dataset.csv"
OUT_STRUCT_CSV = PROJECT_ROOT / "data" / "processed" / "tp53_4hje_structural_features.csv"
OUT_MERGED_CSV = PROJECT_ROOT / "data" / "processed" / "tp53_functional_with_structure.csv"
OUT_REPORT_MD = PROJECT_ROOT / "reports" / "structural_feature_extraction.md"

AA3_TO_1: Dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

# Tien et al. (2013) theoretical maximum ASA (A^2, PLoS ONE 8(11):e80635)
MAX_ASA_TIEN_2013: Dict[str, float] = {
    "A": 129.0,
    "R": 274.0,
    "N": 195.0,
    "D": 193.0,
    "C": 167.0,
    "Q": 225.0,
    "E": 223.0,
    "G": 104.0,
    "H": 224.0,
    "I": 197.0,
    "L": 201.0,
    "K": 236.0,
    "M": 224.0,
    "F": 240.0,
    "P": 159.0,
    "S": 155.0,
    "T": 172.0,
    "W": 285.0,
    "Y": 263.0,
    "V": 174.0,
}

DNA_RESNAMES: Set[str] = {"DA", "DT", "DG", "DC"}

PRIMARY_STRUCTURAL_COLUMNS: List[str] = [
    "rsa_isolated_chain_a",
    "protein_contact_count_5a",
    "protein_dna_contact_count_5a",
    "dist_to_dna",
    "dist_to_zn",
]

ALL_STRUCTURAL_COLUMNS: List[str] = PRIMARY_STRUCTURAL_COLUMNS + [
    "rsa_dna_bound_chain_a",
    "has_dbd_structure",
]


def load_canonical_tp53_sequence(ishioka_path: Path = ISHI_PATH) -> Dict[int, str]:
    """Load canonical wild-type TP53 residue map (positions 1-393) from Ishioka dataset."""
    df = pd.read_csv(ishioka_path, encoding="utf-8-sig")
    pos_series = df["AAchange"].str.extract(r"^[A-Z](\d+)[A-Z]$")[0].astype(int)
    wt_series = df["AAchange"].str[0]

    seq_map: Dict[int, str] = {1: "M"}
    for pos, wt in zip(pos_series, wt_series):
        pos_i = int(pos)
        if pos_i in seq_map and seq_map[pos_i] != wt:
            raise ValueError(f"Inconsistent WT residue at position {pos_i} in {ishioka_path}.")
        seq_map[pos_i] = str(wt)

    if len(seq_map) != 393:
        raise ValueError(f"Expected 393 canonical TP53 residues, found {len(seq_map)}.")
    return seq_map


def map_mmcif_chain_to_uniprot(
    cif_path: Path,
    chain_id: str,
    canonical_seq: Dict[int, str],
) -> Dict[int, Tuple[Tuple[str, int, str], str]]:
    """Map canonical UniProt P04637 positions -> (Biopython residue_id, 1-letter WT AA).

    Reads mmCIF _struct_ref_seq and _pdbx_poly_seq_scheme directly rather than
    assuming PDB auth_seq_num equals canonical TP53 position.
    """
    mmcif_dict = MMCIF2Dict(str(cif_path))

    # Reject any engineered mutations or sequence conflicts on the target chain
    dif_strands = mmcif_dict.get("_struct_ref_seq_dif.pdbx_pdb_strand_id", [])
    if isinstance(dif_strands, str):
        dif_strands = [dif_strands]
    if chain_id in dif_strands:
        raise ValueError(
            f"Chain {chain_id} in {cif_path.name} has _struct_ref_seq_dif entries (mutations/tags)."
        )

    strand_ids = mmcif_dict.get("_struct_ref_seq.pdbx_strand_id", [])
    pdb_begs = mmcif_dict.get("_struct_ref_seq.seq_align_beg", [])
    pdb_ends = mmcif_dict.get("_struct_ref_seq.seq_align_end", [])
    db_begs = mmcif_dict.get("_struct_ref_seq.db_align_beg", [])
    db_ends = mmcif_dict.get("_struct_ref_seq.db_align_end", [])
    if isinstance(strand_ids, str):
        strand_ids = [strand_ids]
        pdb_begs = [pdb_begs]
        pdb_ends = [pdb_ends]
        db_begs = [db_begs]
        db_ends = [db_ends]

    align_info = None
    for st, pb, pe, db, de in zip(strand_ids, pdb_begs, pdb_ends, db_begs, db_ends):
        if st == chain_id:
            align_info = (int(pb), int(pe), int(db), int(de))
            break
    if align_info is None:
        raise ValueError(f"Chain {chain_id} alignment not found in _struct_ref_seq.")

    seq_beg, seq_end, db_beg, db_end = align_info
    offset = db_beg - seq_beg
    if (db_end - db_beg) != (seq_end - seq_beg):
        raise ValueError(f"Non-contiguous _struct_ref_seq alignment length mismatch on chain {chain_id}.")

    # Parse observed model residues to verify insertion codes and coordinates
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(cif_path.stem, str(cif_path))
    chain = structure[0][chain_id]

    observed_by_auth: Dict[Tuple[str, str], object] = {}
    for res in chain:
        hetflag, auth_num, icode = res.id
        if hetflag != " ":
            continue
        icode_clean = icode.strip()
        if icode_clean:
            raise ValueError(
                f"Insertion code '{icode_clean}' detected at auth_seq {auth_num} on chain {chain_id}."
            )
        observed_by_auth[(str(auth_num), ".")] = res

    sch_strands = mmcif_dict.get("_pdbx_poly_seq_scheme.pdb_strand_id", [])
    sch_seq_ids = mmcif_dict.get("_pdbx_poly_seq_scheme.seq_id", [])
    sch_auth_seqs = mmcif_dict.get("_pdbx_poly_seq_scheme.auth_seq_num", [])
    sch_ins = mmcif_dict.get("_pdbx_poly_seq_scheme.pdb_ins_code", [])
    sch_mons = mmcif_dict.get("_pdbx_poly_seq_scheme.mon_id", [])

    pos_to_residue: Dict[int, Tuple[Tuple[str, int, str], str]] = {}
    for asym, sid_str, auth_str, ins_str, mon in zip(
        sch_strands, sch_seq_ids, sch_auth_seqs, sch_ins, sch_mons
    ):
        if asym != chain_id:
            continue
        sid = int(sid_str)
        if not (seq_beg <= sid <= seq_end):
            continue
        uniprot_pos = sid + offset
        aa1 = AA3_TO_1.get(mon.strip())
        if aa1 is None:
            raise ValueError(f"Non-standard residue '{mon}' at canonical position {uniprot_pos}.")
        if canonical_seq.get(uniprot_pos) != aa1:
            raise ValueError(
                f"WT sequence mismatch at canonical position {uniprot_pos}: "
                f"PDB has {aa1}, canonical TP53 has {canonical_seq.get(uniprot_pos)}."
            )

        ins_key = ins_str.strip() or "."
        if ins_key not in (".", "?"):
            raise ValueError(f"Unexpected mmCIF insertion code '{ins_key}' at pos {uniprot_pos}.")
        res = observed_by_auth.get((auth_str.strip(), "."))
        if res is not None:
            res_aa1 = AA3_TO_1.get(res.get_resname().strip())
            if res_aa1 != aa1:
                raise ValueError(
                    f"Coordinate residue mismatch at pos {uniprot_pos}: {res_aa1} != {aa1}."
                )
            pos_to_residue[uniprot_pos] = (res.id, aa1)

    return pos_to_residue


def _build_protein_only_chain(chain) -> object:
    """Return a clean copy of chain containing only standard amino-acid residues and heavy atoms."""
    clean_chain = copy.deepcopy(chain)
    to_remove = [res.id for res in clean_chain if res.id[0] != " "]
    for rid in to_remove:
        clean_chain.detach_child(rid)
    return clean_chain


def _build_chain_plus_dna(model, chain_id: str, dna_chain_ids: List[str]) -> object:
    """Build a temporary Bio.PDB Model containing protein chain_id + DNA chains for complex RSA."""
    from Bio.PDB.Model import Model as PDBModel

    sub_model = PDBModel(0)
    sub_model.add(_build_protein_only_chain(model[chain_id]))
    for dcid in dna_chain_ids:
        dna_clean = copy.deepcopy(model[dcid])
        to_remove = [
            res.id
            for res in dna_clean
            if res.get_resname().strip() not in DNA_RESNAMES
        ]
        for rid in to_remove:
            dna_clean.detach_child(rid)
        sub_model.add(dna_clean)
    return sub_model


def extract_4hje_structural_features(
    cif_path: Path = DEFAULT_CIF_PATH,
    chain_id: str = "A",
    contact_cutoff_angstrom: float = 5.0,
) -> pd.DataFrame:
    """Extract deterministic structural features for all 393 canonical TP53 positions."""
    canonical_seq = load_canonical_tp53_sequence()
    pos_to_res = map_mmcif_chain_to_uniprot(cif_path, chain_id, canonical_seq)

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(cif_path.stem, str(cif_path))
    model = structure[0]

    # 1. RSA on isolated Chain A (primary) and DNA-bound Chain A + DNA (E, F)
    iso_chain = _build_protein_only_chain(model[chain_id])
    sr_iso = ShrakeRupley()
    sr_iso.compute(iso_chain, level="R")
    iso_sasa_by_rid = {res.id: float(res.sasa) for res in iso_chain}

    dna_chain_ids = [
        c.id
        for c in model
        if any(r.get_resname().strip() in DNA_RESNAMES for r in c)
    ]
    complex_model = _build_chain_plus_dna(model, chain_id, dna_chain_ids)
    sr_complex = ShrakeRupley()
    sr_complex.compute(complex_model, level="R")
    complex_sasa_by_rid = {res.id: float(res.sasa) for res in complex_model[chain_id]}

    # 2. Heavy-atom NeighborSearch structures for contacts and distances
    protein_atoms = [
        atom
        for res in iso_chain
        for atom in res.get_atoms()
        if atom.element != "H"
    ]
    protein_ns = NeighborSearch(protein_atoms)

    dna_atoms = [
        atom
        for dcid in dna_chain_ids
        for res in model[dcid]
        if res.get_resname().strip() in DNA_RESNAMES
        for atom in res.get_atoms()
        if atom.element != "H"
    ]
    dna_ns = NeighborSearch(dna_atoms) if dna_atoms else None

    zn_atoms = [
        atom
        for res in model[chain_id]
        if res.get_resname().strip() == "ZN"
        for atom in res.get_atoms()
    ]
    if len(zn_atoms) != 1:
        raise ValueError(f"Expected 1 structural ZN ion in Chain {chain_id}, found {len(zn_atoms)}.")
    zn_atom = zn_atoms[0]

    records = []
    for pos in range(1, 394):
        wt_aa = canonical_seq[pos]
        if pos not in pos_to_res:
            records.append(
                {
                    "position": pos,
                    "pdb_wt_aa": np.nan,
                    "canonical_wt_aa": wt_aa,
                    "has_dbd_structure": 0,
                    "rsa_isolated_chain_a": np.nan,
                    "rsa_dna_bound_chain_a": np.nan,
                    "protein_contact_count_5a": np.nan,
                    "protein_dna_contact_count_5a": np.nan,
                    "dist_to_dna": np.nan,
                    "dist_to_zn": np.nan,
                }
            )
            continue

        rid, mapped_aa = pos_to_res[pos]
        res_obj = iso_chain[rid]
        res_heavy_atoms = [a for a in res_obj.get_atoms() if a.element != "H"]

        max_asa = MAX_ASA_TIEN_2013[mapped_aa]
        rsa_iso = min(max(iso_sasa_by_rid[rid] / max_asa, 0.0), 1.0)
        rsa_dna = min(max(complex_sasa_by_rid[rid] / max_asa, 0.0), 1.0)

        # Protein-protein heavy-atom contacts (distinct residues in Chain A within cutoff)
        prot_neighbors = set()
        for atom in res_heavy_atoms:
            for hit in protein_ns.search(atom.get_coord(), contact_cutoff_angstrom, level="R"):
                if hit.id != rid:
                    prot_neighbors.add(hit.id)

        # Protein-DNA contacts within cutoff, and exact minimum heavy-atom distance to DNA
        dna_neighbors = set()
        min_dna_dist = float("inf")
        if dna_atoms:
            for atom in res_heavy_atoms:
                if dna_ns is not None:
                    for hit in dna_ns.search(atom.get_coord(), contact_cutoff_angstrom, level="R"):
                        dna_neighbors.add((hit.get_parent().id, hit.id))
                d_dna = min(float(atom - da) for da in dna_atoms)
                if d_dna < min_dna_dist:
                    min_dna_dist = d_dna

        min_zn_dist = min(float(atom - zn_atom) for atom in res_heavy_atoms)

        records.append(
            {
                "position": pos,
                "pdb_wt_aa": mapped_aa,
                "canonical_wt_aa": wt_aa,
                "has_dbd_structure": 1,
                "rsa_isolated_chain_a": round(rsa_iso, 5),
                "rsa_dna_bound_chain_a": round(rsa_dna, 5),
                "protein_contact_count_5a": float(len(prot_neighbors)),
                "protein_dna_contact_count_5a": float(len(dna_neighbors)),
                "dist_to_dna": round(min_dna_dist, 3) if dna_atoms else np.nan,
                "dist_to_zn": round(min_zn_dist, 3),
            }
        )

    return pd.DataFrame(records)


def build_and_save_structural_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract 4HJE features, merge with tp53_functional_dataset.csv, and write audit report."""
    struct_df = extract_4hje_structural_features()
    OUT_STRUCT_CSV.parent.mkdir(parents=True, exist_ok=True)
    struct_df.to_csv(OUT_STRUCT_CSV, index=False)

    func_df = pd.read_csv(FUNCTIONAL_DATASET_PATH)
    merge_cols = [
        "position",
        "has_dbd_structure",
        "rsa_isolated_chain_a",
        "rsa_dna_bound_chain_a",
        "protein_contact_count_5a",
        "protein_dna_contact_count_5a",
        "dist_to_dna",
        "dist_to_zn",
    ]
    merged_df = func_df.merge(struct_df[merge_cols], on="position", how="left", validate="many_to_one")
    if len(merged_df) != len(func_df):
        raise AssertionError("Row count changed during structural merge.")
    merged_df.to_csv(OUT_MERGED_CSV, index=False)

    # Compute mapping audit stats
    lab_positions = sorted(func_df["position"].unique().tolist())
    mapped_lab = merged_df[merged_df["has_dbd_structure"] == 1]
    unmapped_lab = merged_df[merged_df["has_dbd_structure"] == 0]
    mapped_pos = sorted(mapped_lab["position"].unique().tolist())
    unmapped_pos = sorted(unmapped_lab["position"].unique().tolist())

    # Compare isolated vs DNA-bound RSA on DNA-contacting residues
    dna_contact_sub = struct_df[struct_df["protein_dna_contact_count_5a"] > 0].copy()
    dna_contact_sub["rsa_diff"] = (
        dna_contact_sub["rsa_isolated_chain_a"] - dna_contact_sub["rsa_dna_bound_chain_a"]
    )
    mean_rsa_drop = float(dna_contact_sub["rsa_diff"].mean())

    report_lines = [
        "# Structural Feature Extraction & Mapping Audit (PDB 4HJE, Chain A)",
        "",
        "- **Wild-type reference structure:** `data/structures/4HJE.cif` (`PDB 4HJE`, Chain `A`, `1.907 Å` X-ray diffraction).",
        "- **Canonical sequence:** Human TP53 (UniProt `P04637`, 393 residues).",
        "- **Mapping mechanism:** Verified mmCIF `_struct_ref_seq` (`seq_id 1..200` → canonical `92..291`) and `_pdbx_poly_seq_scheme`, confirming zero `_struct_ref_seq_dif` mutations/tags on Chain `A`, zero insertion codes, and 100% wild-type amino-acid identity match.",
        "- **Original dataset protection:** `data/processed/tp53_functional_dataset.csv` was **not** overwritten; outputs were written separately to `data/processed/tp53_4hje_structural_features.csv` and `data/processed/tp53_functional_with_structure.csv`.",
        "",
        "## 1. Coverage & Unmapped Residue Audit",
        "",
        f"- **Canonical TP53 positions mapped in `4HJE` Chain `A`:** `{int(struct_df['has_dbd_structure'].sum())} / 393` (`92–291`).",
        f"- **Labelled dataset positions mapped:** **`{len(mapped_pos)} / {len(lab_positions)}`** (`{len(mapped_pos)/len(lab_positions)*100:.2f}%`), representing **`{len(mapped_lab):,} / {len(merged_df):,}`** (`{len(mapped_lab)/len(merged_df)*100:.2f}%`) variants.",
        f"- **Labelled dataset positions unmapped (`NaN`):** **`{len(unmapped_pos)} / {len(lab_positions)}`** (`{len(unmapped_pos)/len(lab_positions)*100:.2f}%`), representing **`{len(unmapped_lab):,}`** variants.",
        "- **Unmapped canonical position ranges:** `2–91` (`TAD` + `PRD` N-terminal to `92`) and `292–393` (DBD C-terminal residue `292`, `NLS_Linker`, `OD`, `Linker`, `CTD`).",
        "- **Missing-value policy:** Unmapped structural cells remain `NaN` (never replaced with `0`).",
        "",
        "## 2. Primary vs. DNA-Bound RSA Comparison",
        "",
        f"- **Isolated Chain `A` RSA (`rsa_isolated_chain_a`, primary):** Computed using `Bio.PDB.SASA.ShrakeRupley()` on protein-only Chain `A` and normalized by Tien et al. (2013) theoretical max-ASA (clipped to `[0.0, 1.0]`). Range observed: `[{struct_df['rsa_isolated_chain_a'].min():.4f}, {struct_df['rsa_isolated_chain_a'].max():.4f}]`.",
        f"- **DNA-bound complex RSA (`rsa_dna_bound_chain_a`):** Computed on Chain `A` + DNA chains (`E, F`). Across the `{len(dna_contact_sub)}` residues contacting DNA (`<= 5.0 Å`), DNA binding reduces mean RSA by `{mean_rsa_drop:.4f}` (e.g., `R248` drops from `{float(struct_df.loc[struct_df['position']==248, 'rsa_isolated_chain_a'].iloc[0]):.3f}` isolated to `{float(struct_df.loc[struct_df['position']==248, 'rsa_dna_bound_chain_a'].iloc[0]):.3f}` DNA-bound).",
        "- **Primary choice:** `rsa_isolated_chain_a` is used as the primary RSA feature so intrinsic hydrophobic-core burial is cleanly separated from DNA-binding interface proximity (which is captured directly by `dist_to_dna` and `protein_dna_contact_count_5a`).",
        "",
        "## 3. Contact Count & Distance Definitions",
        "",
        f"- `protein_contact_count_5a`: Distinct non-self standard amino-acid residues in Chain `A` with any heavy atom within `5.0 Å` (observed range: `{int(struct_df['protein_contact_count_5a'].min())}–{int(struct_df['protein_contact_count_5a'].max())}`).",
        f"- `protein_dna_contact_count_5a`: Distinct DNA nucleotides (`DA/DT/DG/DC` in chains `E, F`) with any heavy atom within `5.0 Å` (observed range: `{int(struct_df['protein_dna_contact_count_5a'].min())}–{int(struct_df['protein_dna_contact_count_5a'].max())}`; `{len(dna_contact_sub)}` contacting residues).",
        f"- `dist_to_dna`: Minimum heavy-atom distance (Å) to DNA chains `E, F` (observed range: `{struct_df['dist_to_dna'].min():.2f}–{struct_df['dist_to_dna'].max():.2f} Å`).",
        f"- `dist_to_zn`: Minimum heavy-atom distance (Å) to Chain `A`'s structural `ZN` ion (`C176/H179/C238/C242` at `{struct_df.loc[struct_df['position'].isin([176,179,238,242]), 'dist_to_zn'].min():.2f}–{struct_df.loc[struct_df['position'].isin([176,179,238,242]), 'dist_to_zn'].max():.2f} Å`).",
    ]
    OUT_REPORT_MD.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return struct_df, merged_df


if __name__ == "__main__":
    s_df, m_df = build_and_save_structural_datasets()
    print(f"Wrote {OUT_STRUCT_CSV} ({len(s_df)} rows, mapped={int(s_df['has_dbd_structure'].sum())})")
    print(f"Wrote {OUT_MERGED_CSV} ({len(m_df)} rows)")
    print(f"Wrote {OUT_REPORT_MD}")
