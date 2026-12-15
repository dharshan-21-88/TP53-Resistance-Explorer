# Phase 4 Feasibility Audit: TP53 Structural Data & Feature Extraction

**Audit scope:** Read-only evaluation of experimentally determined human TP53 structures from the RCSB Protein Data Bank (PDB) against our audited `391` labelled residue positions (`2,308` variants in `data/processed/tp53_functional_dataset.csv`). No Python source files, Flask templates, datasets, or trained models were modified.

---

## 1. Candidate TP53 Structure Comparison

All entries map to canonical human cellular tumor antigen p53 (**UniProtKB `P04637`**, length `393` residues). Note that retracted cryo-EM entry **`8F2H`** (marked obsolete by PDB) was excluded.

| PDB ID | Role Evaluated | Method | Resolution (Å) | Protein Chains | UniProt `P04637` Coverage (Best Chain) | Missing Residues in Construct | Mutations vs. Canonical `P04637` | Bound Molecules / Co-factors | Covered Labelled Positions (`/ 391`) |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- | ---: |
| **`4HJE`** | **Wild-type DBD (DNA-bound)** | X-ray | **1.907** | A, B, C, D | **`92–291`** (`200` aa, Chain A) | **0** (all 200 modelled; 0 altlocs; 0 incomplete heavy atoms) | **None (100% WT)** | Consensus DNA (`E, F`), `ZN` | **200 (51.2%)** |
| **`3KMD`** | Wild-type DBD (DNA-bound) | X-ray | 2.150 | A, B, C, D | `92–291` (`200` aa) | 0 | None (100% WT) | Consensus DNA (`E, F`), `ZN` | 200 (51.2%) |
| **`2AHI`** | Wild-type DBD (DNA-bound) | X-ray | 1.850 | A, B, C, D | `95–293` (`199` aa, Chain A) | `94` (Chain A; `2` altlocs) | None (100% WT) | DNA (`E, F, G, H`), `ZN` | 199 (50.9%) |
| **`2OCJ`** | Wild-type DBD (apo, no DNA) | X-ray | 2.050 | A, B, C, D | `96–289` (`194` aa, Chain A) | `94–95`, `290–312` | None (100% WT) | `ZN` only (no DNA) | 194 (49.6%) |
| **`1TSR`** | Wild-type DBD (DNA-bound + free chains) | X-ray | 2.200 | A, B, C | `94–289` (`196` aa, Chain A) | `290–312` | None (100% WT) | DNA (`E, F`), `ZN` | 196 (50.1%) |
| **`9BR4`** | **Y220C reactivator complex** | X-ray | **1.700** | A, B | `94–292` (`199` WT-mapped + `L93S` tag, Chain B) | `92` (tag); `293–312`; `8` altlocs; `8` partial side chains | **Y220C + 4 stabilizing mutations** (`M133L`, `V203A`, `N239Y`, `N268D`) + `92G/93S` tag | **`A1ARZ` (PC-9859)**, `ZN`, `CL` | 200 (51.2%) *(mutant)* |

### Recommended Structures & Chains

1. **General Wild-Type Functional Classifier (`Research Question A`): `PDB 4HJE`, Chain `A`**
   - **Why `4HJE` Chain `A`:** Highest-resolution (`1.907 Å`) pure wild-type human TP53 core DNA-binding domain structure with **zero missing residues inside its `92–291` construct**, **zero insertion codes**, **zero alternate conformations**, and **zero incomplete heavy-atom side chains**. It also includes both `ZN` and consensus DNA (`E, F`) in the same structure, allowing direct extraction of zinc-site and DNA-contact distances.
   - **Secondary sensitivity comparison (`2OCJ` Chain `A`, `2.05 Å`):** Because `4HJE` is DNA-bound, solvent accessibility must be computed on isolated Chain `A` (with or without `ZN`, excluding DNA chains `E, F`) so DNA-binding residues (`R248`, `R273`, etc.) are not artificially buried. `2OCJ` Chain `A` (apo, `96–289`, `0` incomplete heavy atoms) provides an ideal apo control if needed later.
2. **Y220C Resistance Investigation (`Research Question B`): `PDB 9BR4`, Chain `B`**
   - **Why `9BR4` Chain `B`:** Chain `B` has better N/C-terminal coverage (`93–292`, `200` modelled residues vs. `196` in Chain `A`) and contains `Y220C` bound to **`A1ARZ` (PC-9859)** and `ZN`.
   - **Critical caveat discovered:** `9BR4` is built on the T-p53C quadruple-stabilized scaffold (`M133L`, `V203A`, `N239Y`, `N268D`) plus N-terminal `92G/93S` cloning residues, and has `8` residues with missing side-chain atoms (`K120`, `R209`, `E224`, `V225`, `R280`, `R290`, `K291`, `K292`). It must **never** be mixed into the general wild-type classifier.

---

## 2. Canonical Residue Mapping Methodology (`P04637` ↔ PDB)

PDB `auth_seq_id` numbering **must never be assumed** to match canonical human TP53 (`P04637`) positions without explicit verification against mmCIF `_struct_ref_seq` and `_pdbx_poly_seq_scheme`.

1. **Construct-Specific Start & Tag Handling:**
   - In **`4HJE`**, polymer entity sequence index `seq_id = 1..200` aligns cleanly via `_struct_ref_seq` to UniProt `P04637` `92..291` (`offset = +91`), and `auth_seq_num` matches `92..291`.
   - In **`9BR4`**, `seq_id = 1..2` are cloning-tag residues (`GLY 92`, `SER 93`, i.e., `P92G`/`L93S` tag differences in `_struct_ref_seq_dif`), while `seq_id = 3..221` aligns to `P04637` `94..312`. Mapping strictly through `_struct_ref_seq` + `_pdbx_poly_seq_scheme` excludes non-canonical expression tags (`seq_id < 3` in `9BR4`).
2. **Insertion Codes & Alternate Conformations:**
   - Neither `4HJE` nor `9BR4` contains insertion codes (`ins_codes = []`). Parser logic should still enforce standard mmCIF residue ID `(hetflag == ' ', auth_seq_num, ins_code == ' ')` to exclude heteroatoms (`HOH`, `ZN`, `CL`, `A1ARZ`) and verify insertion-code absence.
   - `4HJE` Chain `A` has `0` alternate conformations; in `9BR4` Chain `B` (`8` altloc residues), Biopython `MMCIFParser` selects the primary/highest-occupancy conformer deterministically.
3. **Engineered Mutations Check:**
   - Mapping code must cross-check the PDB residue identity against canonical `P04637` wild-type sequence (`FunctionIshiokaDownload_r21.csv` / UniProt `P04637`) and verify `_struct_ref_seq_dif` is empty for the wild-type structural reference (`4HJE`), rejecting any non-WT residue automatically.
4. **Full-Protein Coverage Limit (`391` Positions):**
   - Only `200` of the `391` labelled positions (`92–291` in `4HJE` Chain `A`) map to an experimentally resolved wild-type DBD crystal structure; the remaining `191` positions (`TAD`, most of `PRD`, `NLS_Linker`, `OD`, `Linker`, `CTD`, and position `292`) are unmapped in `4HJE`.

---

## 3. Structural Feature Feasibility (`4HJE` Chain `A`)

All prioritized features are computable locally using **Biopython `1.88`** (`Bio.PDB.MMCIFParser`, `Bio.PDB.NeighborSearch`, `Bio.PDB.SASA.ShrakeRupley`), already installed in `.conda-env` (note: `mkdssp` is not installed on this Windows host, making Biopython's built-in `ShrakeRupley` essential and dependency-free).

| Feature | Priority | Biological Meaning | Calculation Method (`4HJE` Chain `A`) | Dependencies | Limitations |
| --- | --- | --- | --- | --- | --- |
| **Relative Solvent Accessibility (RSA)** | **1 (Primary)** | Distinguishes buried hydrophobic core residues (where substitutions often destabilize folding) from solvent-exposed surface residues. | Compute isolated Chain `A` residue SASA (`ShrakeRupley().compute(chain_A, level="R")`, excluding DNA & water), then divide by Tien et al. (2013) theoretical max-ASA for the wild-type amino acid; clip to `[0, 1]`. | `Bio.PDB.SASA.ShrakeRupley` (built into Biopython 1.88) | Measures wild-type static crystal monomer exposure; omits oligomeric/tetramer interface burial and mutant conformational relaxation. |
| **Residue Contact Count** | **1 (Primary)** | Measures local packing density around a residue (core packing vs. flexible loop). | Count non-self standard protein residues in Chain `A` with any heavy atom within `5.0 Å` (or `Cβ`–`Cβ` within `8.0 Å`, using `Cα` for Gly) via `NeighborSearch`. | `Bio.PDB.NeighborSearch` | Static crystal packing; may slightly reflect crystal contacts at exposed surfaces. |
| **Local Neighbourhood Composition** | 2 | Characterizes biochemical microenvironment (fraction of hydrophobic vs. polar/charged neighbours within `8.0 Å`). | Among heavy-atom/Cβ neighbours within `8.0 Å` in Chain `A`, compute fraction of hydrophobic (`A,V,I,L,M,F,W,P`) and charged (`D,E,K,R,H`) residues. | `Bio.PDB.NeighborSearch` | Moderately correlated with RSA and contact count; sensitive to radius choice. |
| **Distance to DNA-Contacting Residues / DNA** | 2 | Identifies residues directly contacting DNA or sitting in the DNA-binding L1/L3/H2 loops. | Minimum heavy-atom distance from each Chain `A` residue to DNA chains `E, F` in `4HJE` (`13` residues within `4.5 Å`, including `R248`, `R273`, `K120`, `S241`, `R280`). | `Bio.PDB.NeighborSearch` | Only captures the BAX response-element DNA conformation in `4HJE`; protein–DNA contacts are absent in apo states (`2OCJ`). |
| **Distance to Zinc-Binding Region** | 2 | Measures proximity to the structural `Zn2+` coordination sphere (`C176`, `H179`, `C238`, `C242`), which stabilizes L2/L3 loops. | Minimum distance from each Chain `A` residue's heavy atoms to the coordinated `ZN` ion in `4HJE` (verified at `2.09–2.38 Å` for `C176/H179/C238/C242`). | `Bio.PDB` atom distance | Reflects static distance to WT `Zn2+` site; does not model zinc loss kinetics. |

---

## 4. Coverage & Missing-Data Analysis (`4HJE` Chain `A`)

- **Mapped labelled positions:** **`200 / 391` (`51.15%`)** — corresponding to **`1,180 / 2,308` (`51.13%`)** of labelled missense variants.
- **Missing labelled positions:** **`191 / 391` (`48.85%`)** — corresponding to **`1,128 / 2,308` (`48.87%`)** of labelled missense variants.
- **Regional concentration of missing positions (100% outside `92–291`):**
  - `TAD` (`2–61`): `60 / 60` missing (`100%`)
  - `PRD` (`62–93`): `29 / 31` missing (`62–91` missing; `92–93` covered)
  - `DBD` (`94–292`): **`1 / 199` missing** (`99.5%` covered; only boundary residue `292` is missing)
  - `NLS_Linker` (`293–324`): `32 / 32` missing (`100%`)
  - `OD` (`325–356`): `32 / 32` missing (`100%`)
  - `Linker` (`357–363`): `7 / 7` missing (`100%`)
  - `CTD` (`364–393`): `30 / 30` missing (`100%`)

### Defensible Missing-Data Strategy (Zero Target Leakage)

- **Why zero-filling must NOT be used:** Setting missing `RSA = 0.0` falsely encodes disordered terminal residues (`TAD`/`CTD`) as completely buried hydrophobic-core residues, and setting missing distances (`distance_to_zn = 0.0`, `distance_to_dna = 0.0`) falsely places disordered tails directly onto the zinc ion and DNA helix.
- **Recommended handling:**
  1. Store structural features as **`NaN`** for the `191` unmapped positions (`1,128` variants) and add a deterministic, leakage-free indicator **`has_dbd_structure`** (`1` if mapped to `4HJE` `92–291`, `0` otherwise).
  2. Fit `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler()` **strictly inside each `StratifiedGroupKFold` training fold** for whole-protein pipelines (`n=2,308`).
  3. **Crucial paired evaluation:** Run a dedicated **DBD-covered subset evaluation (`n=1,180` variants across `200` positions)** alongside the whole-protein (`n=2,308`) evaluation, comparing `Config C (sequence)` vs `Config C + Structure` on the **exact same `200` covered positions** so structural improvements are isolated cleanly from the `has_dbd_structure` domain-boundary signal.

---

## 5. Separation of the Two Research Questions

| Dimension | Research Question A: General TP53 Functional Classifier | Research Question B: Y220C Secondary Resistance Investigation |
| --- | --- | --- |
| **Target Endpoint** | NCI `TransactivationClass` (4 yeast promoter classes) | Exploratory spatial context for secondary alterations reported with `Y220C` |
| **Structure Used** | **`PDB 4HJE` (Chain `A`)** — pure wild-type DBD (`1.907 Å`) | **`PDB 9BR4` (Chain `B`)** — stabilized `Y220C` DBD + `PC-9859` (`1.70 Å`) |
| **Allowed Scope** | Test whether WT buriedness/contacts/DNA-distance improve unseen-position classification | Inspect pocket/residue coordinates (`PC-9859` pocket context) as structural hypotheses |
| **Strict Boundary** | General loss of transactivation ≠ rezatapopt drug resistance | Proximity to **`PC-9859`** (`A1ARZ`) in `9BR4` does **not** prove altered binding or clinical resistance to **rezatapopt (PC14586)**, and `9BR4` carries 4 background stabilizing mutations (`M133L/V203A/N239Y/N268D`). |

---

## 6. Limitations & Authoritative References

### Limitations
1. `4HJE` covers only the core DNA-binding domain (`92–291`, `51.2%` of labelled positions); `TAD`, `OD`, and `CTD` remain structurally unmapped in this single-domain crystal structure.
2. Static crystal coordinates omit conformational dynamics, tetramer assembly packing, and mutation-induced unfolding/refolding effects.
3. `ShrakeRupley` RSA is computed on isolated wild-type Chain `A` (excluding DNA and symmetry mates) and serves as an approximation of monomer residue burial rather than dynamic in-vivo accessibility.

### References (RCSB PDB & Primary Literature)
1. **PDB `4HJE`:** Chen, Y., Zhang, X., Dantas Machado, A.C., Ding, Y., Chen, Z., Qin, P.Z., Rohs, R., Chen, L. (2013). *Structure of p53 binding to the BAX response element reveals DNA unwinding and compression to accommodate base-pair insertion.* **Nucleic Acids Research**, doi:`10.1093/nar/gkt584` (RCSB: `https://www.rcsb.org/structure/4HJE`).
2. **PDB `9BR4`:** Vu, B.T. et al. (2025). *Discovery of Rezatapopt (PC14586), a First-in-Class, Small-Molecule Reactivator of p53 Y220C Mutant in Development.* **ACS Medicinal Chemistry Letters**, doi:`10.1021/acsmedchemlett.4c00379` (RCSB: `https://www.rcsb.org/structure/9BR4`).
3. **PDB `2OCJ`:** Wang, Y., Rosengarth, A., Luecke, H. (2007). *Structure of the human p53 core domain in the absence of DNA.* **Acta Crystallographica Section D**, doi:`10.1107/S0907444906048499` (RCSB: `https://www.rcsb.org/structure/2OCJ`).
4. **PDB `2AHI`:** Kitayner, M., Rozenberg, H., Kessler, N., Rabinovich, D., Shaulov, L., Haran, T.E., Shakked, Z. (2006). *Structural Basis of DNA Recognition by p53 Tetramers.* **Molecular Cell**, doi:`10.1016/j.molcel.2006.05.015` (RCSB: `https://www.rcsb.org/structure/2AHI`).
5. **PDB `3KMD`:** Chen, Y., Dey, R., Chen, L. (2010). *Crystal structure of the p53 core domain bound to a full consensus site as a self-assembled tetramer.* **Structure**, doi:`10.1016/j.str.2009.11.011` (RCSB: `https://www.rcsb.org/structure/3KMD`).
6. **PDB `1TSR`:** Cho, Y., Gorina, S., Jeffrey, P.D., Pavletich, N.P. (1994). *Crystal structure of a p53 tumor suppressor-DNA complex: understanding tumorigenic mutations.* **Science** (RCSB: `https://www.rcsb.org/structure/1TSR`).
7. **UniProt `P04637`:** Human Cellular tumor antigen p53 (`https://www.uniprot.org/uniprotkb/P04637`).
8. **Max-ASA Normalization Reference:** Tien, M.Z., Meyer, A.G., Sydykova, D.K., Spielman, S.J., Wilke, C.O. (2013). *Maximum allowed solvent accessibilites of residues in proteins.* **PLoS ONE** 8(11):e80635.
