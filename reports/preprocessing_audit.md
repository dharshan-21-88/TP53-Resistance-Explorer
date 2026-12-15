# Preprocessing Audit Report

Generated automatically by `src/prepare_dataset.py` without modifying original CSV files.

## 1. Record Filtering & Deduplication Summary

| Stage | Count | Notes |
| --- | ---: | --- |
| Raw `MutationView_r21.csv` rows | 24,253 | Original download untouched |
| Excluded non-canonical / non-missense rows | 13,820 | Missing `AAchange`, frameshifts, indels, synonymous, 688 nonsense `X` rows, etc. |
| Retained canonical single-AA missense rows | 10,433 | Strict 20 canonical AAs, `WT != MUT`, position 1–393 |
| Deduplicated unique canonical missense variants (`AAchange`) | 7,458 | Zero `TransactivationClass` conflicts across duplicates |
| **Labelled ML dataset (`tp53_functional_dataset.csv`)** | **2,308** | Across **391** unique residue positions |
| Unlabelled canonical missense (`tp53_unlabelled_missense.csv`) | 5,150 | Kept strictly separate (includes 6 codon-72 variants in Ishioka) |

## 2. Dataset Join Consistency (`FunctionIshiokaDownload_r21.csv`)

- `FunctionIshiokaDownload_r21.csv` rows: **2,314** (100% canonical missense, 0 duplicates).
- Matched in labelled ML dataset: **2,308**.
- Matched in unlabelled missense set: **6** (codon 72 substitutions).
- Parsed residue position vs `Codon_Number` mismatches: **0**.
- Shared yeast promoter assay value mismatches: **0**.

## 3. Preserved `TransactivationClass` Distribution

| Class | Variants | Share | Unique Residue Positions |
| --- | ---: | ---: | ---: |
| Functional | 1,148 | 49.74% | 309 |
| Partially functional | 582 | 25.22% | 248 |
| Non-functional | 493 | 21.36% | 168 |
| Supertrans | 85 | 3.68% | 49 |

## 4. Anti-Leakage Verification

- Retained input feature columns only: `wt_aa`, `mut_aa`, `domain`, `position`, `blosum62`, `grantham_distance`, `wt_mw`, `mut_mw`, `delta_mw`, `abs_delta_mw`, `wt_hydrophobicity`, `mut_hydrophobicity`, `delta_hydrophobicity`, `abs_delta_hydrophobicity`, `wt_polarity`, `mut_polarity`, `delta_polarity`, `abs_delta_polarity`, `wt_volume`, `mut_volume`, `delta_volume`, `abs_delta_volume`, `wt_charge`, `mut_charge`, `delta_charge`, `abs_delta_charge`.
- Excluded all experimental yeast/Saos2 transactivation columns (`WAF1nWT`..`SubG1nWT_Saos2`), `SA`, `StructureFunctionClass`, `DNE*`, third-party predictors (`REVEL`, `BayesDel`, `SIFTClass`, `Polyphen2`, `AGVGDClass`), and cohort/clinical counts.
- Residue positions are parsed directly from `AAchange` (avoiding the 47 codon-boundary `delins` shifts in raw `MutationView.Codon_number`).
