# Structural Feature Extraction & Mapping Audit (PDB 4HJE, Chain A)

- **Wild-type reference structure:** `data/structures/4HJE.cif` (`PDB 4HJE`, Chain `A`, `1.907 Å` X-ray diffraction).
- **Canonical sequence:** Human TP53 (UniProt `P04637`, 393 residues).
- **Mapping mechanism:** Verified mmCIF `_struct_ref_seq` (`seq_id 1..200` → canonical `92..291`) and `_pdbx_poly_seq_scheme`, confirming zero `_struct_ref_seq_dif` mutations/tags on Chain `A`, zero insertion codes, and 100% wild-type amino-acid identity match.
- **Original dataset protection:** `data/processed/tp53_functional_dataset.csv` was **not** overwritten; outputs were written separately to `data/processed/tp53_4hje_structural_features.csv` and `data/processed/tp53_functional_with_structure.csv`.

## 1. Coverage & Unmapped Residue Audit

- **Canonical TP53 positions mapped in `4HJE` Chain `A`:** `200 / 393` (`92–291`).
- **Labelled dataset positions mapped:** **`200 / 391`** (`51.15%`), representing **`1,180 / 2,308`** (`51.13%`) variants.
- **Labelled dataset positions unmapped (`NaN`):** **`191 / 391`** (`48.85%`), representing **`1,128`** variants.
- **Unmapped canonical position ranges:** `2–91` (`TAD` + `PRD` N-terminal to `92`) and `292–393` (DBD C-terminal residue `292`, `NLS_Linker`, `OD`, `Linker`, `CTD`).
- **Missing-value policy:** Unmapped structural cells remain `NaN` (never replaced with `0`).

## 2. Primary vs. DNA-Bound RSA Comparison

- **Isolated Chain `A` RSA (`rsa_isolated_chain_a`, primary):** Computed using `Bio.PDB.SASA.ShrakeRupley()` on protein-only Chain `A` and normalized by Tien et al. (2013) theoretical max-ASA (clipped to `[0.0, 1.0]`). Range observed: `[0.0000, 0.8607]`.
- **DNA-bound complex RSA (`rsa_dna_bound_chain_a`):** Computed on Chain `A` + DNA chains (`E, F`). Across the `17` residues contacting DNA (`<= 5.0 Å`), DNA binding reduces mean RSA by `0.1519` (e.g., `R248` drops from `0.709` isolated to `0.274` DNA-bound).
- **Primary choice:** `rsa_isolated_chain_a` is used as the primary RSA feature so intrinsic hydrophobic-core burial is cleanly separated from DNA-binding interface proximity (which is captured directly by `dist_to_dna` and `protein_dna_contact_count_5a`).

## 3. Contact Count & Distance Definitions

- `protein_contact_count_5a`: Distinct non-self standard amino-acid residues in Chain `A` with any heavy atom within `5.0 Å` (observed range: `4–19`).
- `protein_dna_contact_count_5a`: Distinct DNA nucleotides (`DA/DT/DG/DC` in chains `E, F`) with any heavy atom within `5.0 Å` (observed range: `0–5`; `17` contacting residues).
- `dist_to_dna`: Minimum heavy-atom distance (Å) to DNA chains `E, F` (observed range: `2.57–38.95 Å`).
- `dist_to_zn`: Minimum heavy-atom distance (Å) to Chain `A`'s structural `ZN` ion (`C176/H179/C238/C242` at `2.09–2.38 Å`).
