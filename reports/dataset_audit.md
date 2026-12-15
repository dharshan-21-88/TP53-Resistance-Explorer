# Phase 1 Dataset Audit Report: NCI TP53 Database (r21)

**Audit type:** Read-only inspection (no original CSV files modified, no records deleted, no processed datasets generated, no ML models trained).  
**Interpreter used:** `C:\Code\TP53-Resistance-Explorer\.conda-env\python.exe` (Python `3.13.18`, `pandas 3.1.0`, `scikit-learn 1.9.1`).

---

## 1. File Verification & Loading Summary

| Dataset | File Path | Exists | Size (Bytes) | Valid Encodings | Delimiter | Rows | Columns | Exact Duplicate Rows |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| **MutationView** | `data/MutationView_r21.csv` | Yes | 9,538,002 (~9.10 MB) | `utf-8-sig`, `utf-8`, `cp1252`, `latin1` | `,` (comma) | 24,253 | 81 | 0 |
| **FunctionIshioka** | `data/FunctionIshiokaDownload_r21.csv` | Yes | 162,528 (~158.7 KB) | `utf-8-sig`, `utf-8`, `cp1252`, `latin1` | `,` (comma) | 2,314 | 19 | 0 |

- Both files load cleanly with `pd.read_csv(..., encoding="utf-8-sig", low_memory=False)`.
- Neither file contains exact whole-row duplicates (`0` in both).
- However, `MutationView_r21.csv` has **one duplicated `MUT_ID`** (`MUT_ID = 2706`, `R213Q`, `c.638G>A` at rows 2684 and 2685, `nunique = 24,252` across `24,253` rows), differing only in `SourceDatabases`, `PubMedlink`, and `MutationView_ID`.

---

## 2. Full Dataset Schemas

### 2.1 `data/MutationView_r21.csv` (24,253 rows × 81 columns)

| # | Column Name | Pandas Dtype | Missing Count | Missing % | Unique Non-Null |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | `MUT_ID` | `int64` | 0 | 0.00% | 24,252 |
| 2 | `hg18_Chr17_coordinates` | `int64` | 0 | 0.00% | 8,156 |
| 3 | `hg19_Chr17_coordinates` | `int64` | 0 | 0.00% | 8,156 |
| 4 | `hg38_Chr17_coordinates` | `int64` | 0 | 0.00% | 8,156 |
| 5 | `ExonIntron` | `str` | 3 | 0.01% | 33 |
| 6 | `Codon_number` | `int64` | 0 | 0.00% | 395 |
| 7 | `Description` | `str` | 0 | 0.00% | 412 |
| 8 | `c_description` | `str` | 0 | 0.00% | 24,244 |
| 9 | `g_description` | `str` | 0 | 0.00% | 24,224 |
| 10 | `g_description_GRCh38` | `str` | 0 | 0.00% | 24,224 |
| 11 | `ProtDescription` | `str` | 0 | 0.00% | 9,019 |
| 12 | `hgvs_hg19` | `str` | 0 | 0.00% | 24,224 |
| 13 | `hgvs_hg38` | `str` | 0 | 0.00% | 24,224 |
| 14 | `hgvs_NM_000546` | `str` | 0 | 0.00% | 24,244 |
| 15 | `Splice_site` | `str` | 0 | 0.00% | 6 |
| 16 | `CpG_site` | `str` | 0 | 0.00% | 2 |
| 17 | `Context_coding_3` | `str` | 0 | 0.00% | 17 |
| 18 | `Type` | `str` | 7 | 0.03% | 12 |
| 19 | `WT_nucleotide` | `str` | 0 | 0.00% | 5 |
| 20 | `Mutant_nucleotide` | `str` | 13,687 | 56.43% | 5 |
| 21 | `Mut_rate` | `float64` | 20,716 | 85.42% | 74 |
| 22 | `WT_codon` | `str` | 8,375 | 34.53% | 58 |
| 23 | `Mutant_codon` | `str` | 12,236 | 50.45% | 168 |
| 24 | `WT_AA` | `str` | 8,375 | 34.53% | 22 |
| 25 | `Mutant_AA` | `str` | 12,236 | 50.45% | 102 |
| 26 | `Mut_rateAA` | `float64` | 19,167 | 79.03% | 163 |
| 27 | `Effect` | `str` | 6,240 | 25.73% | 8 |
| 28 | `Polymorphism` | `str` | 26 | 0.11% | 2 |
| 29 | `COSMIClink` | `float64` | 19,781 | 81.56% | 4,433 |
| 30 | `CLINVARlink` | `float64` | 21,724 | 89.57% | 2,500 |
| 31 | `TCGA_ICGC_GENIE_count` | `int64` | 0 | 0.00% | 105 |
| 32 | `Hotspot` | `str` | 0 | 0.00% | 2 |
| 33 | `SNPlink` | `float64` | 15,095 | 62.24% | 7,926 |
| 34 | `gnomADlink` | `str` | 20,294 | 83.68% | 3,958 |
| 35 | `SourceDatabases` | `str` | 15,086 | 62.20% | 24 |
| 36 | `PubMedlink` | `float64` | 24,214 | 99.84% | 17 |
| 37 | `Residue_function` | `str` | 13,378 | 55.16% | 21 |
| 38 | `Domain_function` | `str` | 9,425 | 38.86% | 10 |
| 39 | `Structural_motif` | `str` | 8,375 | 34.53% | 10 |
| 40 | `SA` | `float64` | 14,569 | 60.07% | 163 |
| 41 | `TransactivationClass` | `str` | 20,254 | 83.51% | 4 |
| 42 | `DNE_LOFclass` | `str` | 12,283 | 50.65% | 4 |
| 43 | `DNEclass` | `str` | 23,872 | 98.43% | 3 |
| 44 | `StructureFunctionClass` | `str` | 22,206 | 91.56% | 2 |
| 45 | `AGVGDClass` | `str` | 20,064 | 82.73% | 7 |
| 46 | `SIFTClass` | `str` | 16,260 | 67.04% | 2 |
| 47 | `Polyphen2` | `str` | 20,234 | 83.43% | 3 |
| 48 | `BayesDel` | `float64` | 20,247 | 83.48% | 1,995 |
| 49 | `REVEL` | `float64` | 20,247 | 83.48% | 730 |
| 50 | `EffectGroup3` | `int64` | 0 | 0.00% | 5 |
| 51 | `SwissProtLink` | `float64` | 21,829 | 90.01% | 1,360 |
| 52 | `WAF1nWT` | `float64` | 20,247 | 83.48% | 1,118 |
| 53 | `MDM2nWT` | `float64` | 20,247 | 83.48% | 1,126 |
| 54 | `BAXnWT` | `float64` | 20,247 | 83.48% | 1,257 |
| 55 | `h1433snWT` | `float64` | 20,247 | 83.48% | 1,122 |
| 56 | `AIP1nWT` | `float64` | 20,247 | 83.48% | 1,004 |
| 57 | `GADD45nWT` | `float64` | 20,247 | 83.48% | 980 |
| 58 | `NOXAnWT` | `float64` | 20,247 | 83.48% | 1,239 |
| 59 | `P53R2nWT` | `float64` | 20,247 | 83.48% | 1,197 |
| 60 | `AAchange` | `str` | 10,263 | 42.32% | 9,018 |
| 61 | `WAF1nWT_Saos2` | `float64` | 23,920 | 98.63% | 166 |
| 62 | `MDM2nWT_Saos2` | `float64` | 23,920 | 98.63% | 164 |
| 63 | `BAXnWT_Saos2` | `float64` | 23,920 | 98.63% | 147 |
| 64 | `h1433snWT_Saos2` | `float64` | 23,920 | 98.63% | 168 |
| 65 | `AIP1nWT_Saos2` | `float64` | 23,920 | 98.63% | 156 |
| 66 | `PUMAnWT_Saos2` | `float64` | 23,920 | 98.63% | 128 |
| 67 | `SubG1nWT_Saos2` | `float64` | 23,920 | 98.63% | 101 |
| 68 | `Type_ID` | `int64` | 0 | 0.00% | 13 |
| 69 | `AAchange_ID` | `int64` | 0 | 0.00% | 9,019 |
| 70 | `MutationView_ID` | `int64` | 0 | 0.00% | 24,253 |
| 71 | `Somatic_count` | `int64` | 0 | 0.00% | 114 |
| 72 | `Germline_count` | `int64` | 0 | 0.00% | 28 |
| 73 | `CellLine_count` | `int64` | 0 | 0.00% | 27 |
| 74 | `SpliceAI_DS_AL` | `float64` | 20,711 | 85.40% | 38 |
| 75 | `SpliceAI_DS_AG` | `float64` | 20,711 | 85.40% | 50 |
| 76 | `SpliceAI_DS_DG` | `float64` | 20,711 | 85.40% | 62 |
| 77 | `SpliceAI_DS_DL` | `float64` | 20,711 | 85.40% | 45 |
| 78 | `SpliceAI_DP_AG` | `float64` | 20,711 | 85.40% | 1,150 |
| 79 | `SpliceAI_DP_AL` | `float64` | 20,711 | 85.40% | 1,103 |
| 80 | `SpliceAI_DP_DG` | `float64` | 20,711 | 85.40% | 1,265 |
| 81 | `SpliceAI_DP_DL` | `float64` | 20,711 | 85.40% | 1,265 |

### 2.2 `data/FunctionIshiokaDownload_r21.csv` (2,314 rows × 19 columns)

| # | Column Name | Pandas Dtype | Missing Count | Missing % | Unique Non-Null |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | `ProtDescription` | `str` | 0 | 0.00% | 2,314 |
| 2 | `AAchange` | `str` | 0 | 0.00% | 2,314 |
| 3 | `Codon_Number` | `int64` | 0 | 0.00% | 392 |
| 4 | `WAF1nWT` | `float64` | 0 | 0.00% | 1,118 |
| 5 | `MDM2nWT` | `float64` | 0 | 0.00% | 1,126 |
| 6 | `BAXnWT` | `float64` | 0 | 0.00% | 1,257 |
| 7 | `h1433snWT` | `float64` | 0 | 0.00% | 1,122 |
| 8 | `AIP1nWT` | `float64` | 0 | 0.00% | 1,004 |
| 9 | `GADD45nWT` | `float64` | 0 | 0.00% | 980 |
| 10 | `NOXAnWT` | `float64` | 0 | 0.00% | 1,239 |
| 11 | `P53R2nWT` | `float64` | 0 | 0.00% | 1,197 |
| 12 | `WAF1nWT_Saos2` | `float64` | 2,129 | 92.01% | 166 |
| 13 | `MDM2nWT_Saos2` | `float64` | 2,129 | 92.01% | 164 |
| 14 | `BAXnWT_Saos2` | `float64` | 2,129 | 92.01% | 147 |
| 15 | `h1433snWT_Saos2` | `float64` | 2,129 | 92.01% | 168 |
| 16 | `AIP1nWT_Saos2` | `float64` | 2,129 | 92.01% | 156 |
| 17 | `PUMAnWT_Saos2` | `float64` | 2,129 | 92.01% | 128 |
| 18 | `SubG1nWT_Saos2` | `float64` | 2,129 | 92.01% | 101 |
| 19 | `Oligomerisation_yeast` | `str` | 2,131 | 92.09% | 3 |

> **Important Schema Difference:** `TransactivationClass`, `StructureFunctionClass`, and `SA` exist **only** in `MutationView_r21.csv`. They are **not** present in `FunctionIshiokaDownload_r21.csv`. Also note the column capitalization difference: `Codon_number` in `MutationView_r21.csv` vs. `Codon_Number` in `FunctionIshiokaDownload_r21.csv`.

---

## 3. Mutation Identifiers & Key Column Inspection

### 3.1 `AAchange` Completeness, Duplication, and Parsing

| Metric | `MutationView_r21.csv` | `FunctionIshiokaDownload_r21.csv` |
| --- | ---: | ---: |
| Total rows | 24,253 | 2,314 |
| Missing `AAchange` | 10,263 (42.32%) | 0 (0.00%) |
| Non-null `AAchange` rows | 13,990 | 2,314 |
| Unique non-null `AAchange` | 9,018 | 2,314 |
| Duplicate `AAchange` values | 3,431 distinct values (4,972 extra rows) | 0 (all unique) |

**Notation breakdown in `MutationView_r21.csv` (`AAchange`):**
- Canonical single-residue missense (`[ACDEFGHIKLMNPQRSTVWY]\d+[ACDEFGHIKLMNPQRSTVWY]`, `WT != MUT`): **10,433** rows (representing **7,458** unique missense `AAchange` values across **393** positions).
  - Cross-check with `Effect`: **10,429** have `Effect = "missense"`, and **4** have `Effect = "splice"` (boundary exonic substitutions `G187R`, `E224D`, `S261T`, `T125N`).
- Missing (`NaN`): **10,263** rows (mostly intronic, splice, large deletions, or unannotated records).
- Frameshift (`*fs`): **1,561** rows.
- Synonymous same-AA notation (e.g., `E2E`): **836** rows.
- Nonsense using `X` for stop codon (e.g., `E2X`, `ProtDescription = p.E2*`): **688** rows.
  - **CRITICAL PARSING WARNING:** A naive regex like `^[A-Z]\d+[A-Z]$` accidentally matches **688 nonsense `X` mutations** (plus `21` `other`, `4` `splice`, `1` `FS`). Parsing MUST restrict both wild-type and mutant residues to the **20 canonical amino acids (`ACDEFGHIKLMNPQRSTVWY`)** with `WT != MUT`.
- In-frame indels/duplications (`del`/`ins`/`dup`): **436** rows.
- Other / multi-site alterations (e.g., `N29K_N30D`, `C176F/P177S`): **36** rows (`21` `OTHER`, `15` `MULTI_SITE`).

**Notation breakdown in `FunctionIshiokaDownload_r21.csv` (`AAchange`):**
- **2,314 / 2,314 (100%)** are clean canonical single-residue missense variants (`WT != MUT`) across **392** codons (positions `2` to `393`), with zero missing values and zero duplicates.

### 3.2 Annotation Conflicts Across Duplicate `AAchange` Values in `MutationView_r21.csv`

Multiple rows in `MutationView_r21.csv` share the same `AAchange` because distinct nucleotide substitutions (e.g., `c.659A>G` vs. multi-nucleotide `delins`) produce the same protein-level change. Checking all **3,431** duplicated `AAchange` groups:

| Column Checked | `AAchange` Groups with Conflicts | Explanation |
| --- | ---: | --- |
| `TransactivationClass` | **0** | Consistent across all duplicate `AAchange` records. |
| `StructureFunctionClass` | **0** | Consistent across all duplicate `AAchange` records. |
| `ProtDescription` | **0** | Consistent across all duplicate `AAchange` records. |
| `DNE_LOFclass` / `DNEclass` | **0** | Consistent across all duplicate `AAchange` records. |
| `Effect` | **15** | Boundary exonic nucleotide changes labeled `splice` while another nucleotide change for the same `AAchange` (e.g., `G187R`, `E224D`) is labeled `missense`. |
| `Codon_number` | **183** | Tandem `delins` / multi-base events starting at the last base of codon $N-1$ record `Codon_number = N - 1` (e.g., `c.468_469delinsGT` for `V157F` has `Codon_number = 156` instead of `157`). |
| `SA` | **168** | Solvent accessibility in `MutationView` appears keyed to `Codon_number`, inheriting the same `N - 1` boundary shift on tandem `delins` rows. |

> **CRITICAL LEAKAGE WARNING (`Codon_number`):** Because **47** Ishioka-matched `delins` missense rows in `MutationView_r21.csv` (including `V157F`, `R248W`, `R273S`) have `Codon_number = N - 1` instead of `N`, grouping `StratifiedGroupKFold` by raw `MutationView.Codon_number` would place identical protein mutations into different residue groups and leak across CV folds. Always use the **protein residue position parsed from `AAchange`** (which matches `FunctionIshiokaDownload_r21.csv['Codon_Number']` 100%).

### 3.3 `StructureFunctionClass` and `SA` Summary (`MutationView_r21.csv`)
- `StructureFunctionClass`: **22,206** missing (`91.56%`); **1,075** `non-functional`; **972** `functional`.
- `SA` (solvent accessibility): **14,569** missing (`60.07%`); **9,684** non-null (`163` unique float values, e.g., `88.8`, `8.0` for `Y220C`).

---

## 4. Functional Label Distribution (`TransactivationClass`)

`TransactivationClass` exists only in `MutationView_r21.csv` and is populated exclusively for **canonical single-residue missense variants** (`0` non-canonical rows have a label). Note that all 4 official label strings are lowercase in the CSV.

| `TransactivationClass` Value | Raw Rows in `MutationView_r21.csv` (24,253 total) | % of All Rows | Unique `AAchange` Variants (2,308 labeled) | % of Labeled Unique Variants | Unique Residue Positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| `functional` | 1,963 | 8.09% | 1,148 | 49.74% | 309 |
| `partially functional` | 1,005 | 4.14% | 582 | 25.22% | 248 |
| `non-functional` | 890 | 3.67% | 493 | 21.36% | 168 |
| `supertrans` | 141 | 0.58% | 85 | 3.68% | 49 |
| **Missing / Unclassified (`NaN`)** | **20,254** | **83.51%** | *(5,561 canonical missense unlabeled)* | — | — |
| **Total Labeled** | **3,999** | **16.49%** | **2,308** | **100.00%** | **391** (positions 2–393, excluding codon 72) |

- **Exact class preservation:** `supertrans` (`85` unique variants across `49` residue positions) is kept completely separate from `functional`.
- **Example target variant (`Y220C`):** Present once in `MutationView_r21.csv` (`MUT_ID = 2821`, `Codon_number = 220`, `TransactivationClass = "non-functional"`, `StructureFunctionClass = "non-functional"`, `SA = 8.0`) and once in `FunctionIshiokaDownload_r21.csv` (`WAF1nWT = 2.0`, `MDM2nWT = 8.6`, `BAXnWT = 2.5`).

---

## 5. Dataset Join Relationship (`AAchange`)

| Metric | Count |
| --- | ---: |
| Unique non-null `AAchange` in `MutationView_r21.csv` | 9,018 |
| Unique non-null `AAchange` in `FunctionIshiokaDownload_r21.csv` | 2,314 |
| **Matching unique `AAchange`** | **2,314** (100% of `FunctionIshioka`) |
| Unmatched `AAchange` in `MutationView_r21.csv` | 6,704 (non-Ishioka missense, nonsense `X`, frameshifts, indels, synonymous) |
| Unmatched `AAchange` in `FunctionIshiokaDownload_r21.csv` | **0** |
| Raw inner-join row count (`MutationView` × `FunctionIshioka` on `AAchange`) | 4,006 rows |
| Join cardinality (raw) | **Many-to-one** (up to 10 rows per `AAchange` in `MutationView`, 1 row per `AAchange` in `FunctionIshioka`) |
| Join cardinality (after deduplicating `MutationView` to unique `AAchange`) | **One-to-one** (2,314 ↔ 2,314) |

**Post-join consistency checks across all 17 shared columns (`4,006` merged rows):**
- **Zero conflicts (`0` mismatches)** across `ProtDescription` (`4,006` rows), all 8 yeast promoter scores (`WAF1nWT`..`P53R2nWT`, `4,006` rows), and all 7 Saos-2 scores (`*_Saos2`, `333` rows where both present).
- **47 mismatches** between `MutationView.Codon_number` and `FunctionIshioka.Codon_Number` — all explained by multi-nucleotide `delins` spanning codon boundaries (e.g., `c.468_469delinsGT` for `V157F`).
- **6 variants (7 rows) in `FunctionIshioka` lack `TransactivationClass` in `MutationView`:** All 6 are substitutions at **codon 72** (`P72T`, `P72A`, `P72R`, `P72S` [2 rows], `P72L`, `P72H`), where `MutationView` leaves `TransactivationClass = NaN` even though `FunctionIshioka` reports promoter scores (`WAF1nWT = 111.0–146.9`).

---

## 6. ML Experiment Feasibility, Leakage Audit & Limitations

**Research Question:** *"Can independently derived amino-acid sequence, physicochemical and positional features predict general TP53 functional classification when evaluated on previously unseen residue positions?"*

### 6.1 Column Suitability & Leakage Audit

To avoid target leakage, **only** `(WT_AA, position, Mutant_AA)` parsed from `AAchange` (plus deterministic, externally defined protein domain intervals, BLOSUM62, Grantham distance, and amino-acid physicochemical constants) may be used as inputs.

**Columns that MUST be excluded from primary ML features:**
1. **Direct assay & derived target leakage:**
   - `TransactivationClass` (target)
   - `WAF1nWT`, `MDM2nWT`, `BAXnWT`, `h1433snWT`, `AIP1nWT`, `GADD45nWT`, `NOXAnWT`, `P53R2nWT` (the 8 yeast assays from which `TransactivationClass` is directly derived — using these would be circular/100% target leakage)
   - `WAF1nWT_Saos2`..`SubG1nWT_Saos2`, `Oligomerisation_yeast`, `DNE_LOFclass`, `DNEclass`, `StructureFunctionClass`
2. **Third-party functional/pathogenicity predictors (circular external predictors):**
   - `AGVGDClass`, `SIFTClass`, `Polyphen2`, `BayesDel`, `REVEL`, `SpliceAI_*`
3. **Clinical/cohort/epidemiological metadata (not sequence/physicochemical properties):**
   - `TCGA_ICGC_GENIE_count`, `Somatic_count`, `Germline_count`, `CellLine_count`, `Hotspot`, `Mut_rate`, `Mut_rateAA`, `COSMIClink`, `CLINVARlink`, `SNPlink`, `gnomADlink`, `Polymorphism`, `SourceDatabases`, `PubMedlink`
4. **Inconsistent / partially missing structural or positional columns:**
   - `Codon_number` from `MutationView` (has the 47 `delins` boundary off-by-one conflicts; use parsed residue position instead).
   - `SA` (`60.07%` missing overall and 168 conflicting `AAchange` groups), `Residue_function` / `Domain_function` / `Structural_motif` (database-curated annotations with 34–55% missingness; define TP53 functional domains deterministically from canonical residue ranges instead).

### 6.2 Deduplication, Imbalance & `StratifiedGroupKFold` Check

- **Deduplication requirement:** Training on raw `3,999` labeled rows would overweight mutations that have multiple synonymous nucleotide paths (e.g., 2–4 rows per `AAchange`). Deduplicating to the **2,308 unique labeled missense `AAchange` variants** eliminates nucleotide-path multiplicity while preserving **0** label conflicts.
- **Class imbalance:** `functional` (49.74%) vs. `partially functional` (25.22%) vs. `non-functional` (21.36%) vs. `supertrans` (3.68%). Because `supertrans` has only **85** variants across **49** positions, macro-F1 and per-class recall must be monitored closely, and `class_weight="balanced"` (or comparable sensitivity analyses) should be tested cleanly inside CV folds.
- **Cross-validation feasibility check (`StratifiedGroupKFold(n_splits=5)` on `2,308` unique variants grouped by parsed residue position):** Verified feasible with **0 empty classes** — each fold holds out **77–79 unseen residue positions** (`458–465` variants/fold), containing `227–233` `functional`, `115–118` `partially functional`, `98–99` `non-functional`, and `16–18` `supertrans` variants.
- **Scientific scope limitation:** `TransactivationClass` measures yeast reporter transactivation of single missense variants. It does **not** measure rezatapopt (PC14586) drug resistance, Y220C double-mutant epistasis, or clinical patient outcomes.

---

## 7. Recommendations for Phase 2 (Preprocessing)

1. Use `MutationView_r21.csv` as the primary label source, filtered strictly to canonical single-residue missense variants (`[ACDEFGHIKLMNPQRSTVWY]\d+[ACDEFGHIKLMNPQRSTVWY]`, `WT != MUT`) with non-null `TransactivationClass`.
2. Deduplicate by `AAchange` (yielding **2,308** unique variants across **391** positions) after asserting zero conflicts in `TransactivationClass` per `AAchange`.
3. Extract `wt_aa`, `position`, and `mut_aa` directly from `AAchange` (never from `MutationView.Codon_number`) and verify `position` matches `FunctionIshiokaDownload_r21.csv['Codon_Number']`.
4. Keep `FunctionIshiokaDownload_r21.csv` strictly for exploratory visualization/EDA or sanity checks—never as input features to the ML classifier.
5. Keep all 4 `TransactivationClass` labels distinct (`functional`, `partially functional`, `non-functional`, `supertrans`).

---

## 8. Final Verdict

1. **Are both datasets readable?** **Yes.** Both CSVs exist, decode cleanly as `utf-8-sig` with comma delimiters, and load into Pandas without errors (`24,253 × 81` and `2,314 × 19`).
2. **Are their schemas suitable for our experiment?** **Yes, with strict column filtering.** `MutationView_r21.csv` provides `AAchange` and `TransactivationClass`, while `FunctionIshiokaDownload_r21.csv` provides clean per-variant promoter assay readouts for EDA. However, most columns in both files are target-leaking assays, third-party predictions, or clinical counts and must be excluded from ML features.
3. **Can they be joined reliably?** **Yes, after deduplicating `MutationView_r21.csv` by `AAchange`.** All `2,314` variants in `FunctionIshiokaDownload_r21.csv` match `MutationView_r21.csv` with zero conflicts across all 17 shared columns (`ProtDescription` and all 15 assay columns). Raw joining is many-to-one (`4,006` rows) due to multiple nucleotide changes per `AAchange`.
4. **What problems need to be addressed?**
   - Exclude non-missense notations, especially `688` nonsense `X` rows (`E2X`) that look superficially like missense strings.
   - Deduplicate `3,999` labeled missense rows to `2,308` unique `AAchange` variants so nucleotide-path multiplicity does not bias training/metrics.
   - Parse residue position from `AAchange` rather than using `MutationView.Codon_number` (which shifts by `-1` on `47` codon-boundary `delins` rows).
   - Account for `6` unlabeled codon-72 variants and severe minority-class imbalance in `supertrans` (`85` variants, `3.68%`).
   - Strictly exclude all assay (`WAF1nWT`..`SubG1nWT_Saos2`), predictor (`SIFTClass`, `Polyphen2`, `REVEL`, `BayesDel`, `AGVGDClass`), and count/clinical columns from ML features.
5. **Is the proposed ML experiment feasible?** **Yes.** With `2,308` unique labeled missense variants spanning `391` residue positions (`2–393`, excluding `72`) and zero label conflicts, `StratifiedGroupKFold(n_splits=5)` produces well-balanced folds across unseen residue positions, including `16–18` `supertrans` variants per validation fold.
