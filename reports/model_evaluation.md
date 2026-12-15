# Model Evaluation & Scientific Diagnostics Report

- **Dataset:** `2,308` unique labelled canonical missense variants across `391` residue positions.
- **Primary validation:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `position` (`0` residue-position overlap verified across all folds).
- **Repeated grouped CV seeds:** `[42, 123, 2026]` (`15` total held-out validation folds; identical fold partitions verified across Configs A, B, and C, with exact `1x` OOF coverage per sample per seed).
- **Preprocessing:** `OneHotEncoder(handle_unknown='ignore')` + `StandardScaler()` fit strictly inside each training fold.
- **Score interpretation:** Model `predict_proba` outputs are uncalibrated ensemble vote scores, not calibrated probabilities of biological function or clinical confidence.

## 1. Primary 5-Fold Comparison (Seed 42)

| Model | OOF Macro-F1 | Balanced Accuracy | Overall Accuracy | Fold Macro-F1 (Mean ± SD) |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** (`n_estimators=300`, `balanced_subsample`) | 0.4323 | 0.4290 | 0.5498 | 0.4269 ± 0.0060 |
| Logistic Regression (`max_iter=1000`, `balanced`) | 0.4235 | 0.4684 | 0.5017 | 0.4192 ± 0.0221 |
| DummyClassifier (`most_frequent` baseline) | 0.1661 | 0.2500 | 0.4974 | 0.1661 ± 0.0004 |

## 2. Repeated Grouped Cross-Validation (Seeds 42, 123, 2026)

### Per-Seed Out-of-Fold Metrics (Complete Feature Set)

| Model | Seed | Macro-F1 | Balanced Accuracy | Overall Accuracy |
| --- | ---: | ---: | ---: | ---: |
| RandomForest | 42 | 0.4323 | 0.4290 | 0.5498 |
| RandomForest | 123 | 0.4250 | 0.4221 | 0.5507 |
| RandomForest | 2026 | 0.4268 | 0.4252 | 0.5485 |
| LogisticRegression | 42 | 0.4235 | 0.4684 | 0.5017 |
| LogisticRegression | 123 | 0.4337 | 0.4918 | 0.5065 |
| LogisticRegression | 2026 | 0.4333 | 0.4993 | 0.5039 |
| DummyMostFrequent | 42 | 0.1661 | 0.2500 | 0.4974 |
| DummyMostFrequent | 123 | 0.1661 | 0.2500 | 0.4974 |
| DummyMostFrequent | 2026 | 0.1661 | 0.2500 | 0.4974 |

### Mean ± SD Across Seeds (42, 123, 2026)

| Model | Macro-F1 (Mean ± SD) | Balanced Accuracy (Mean ± SD) | Overall Accuracy (Mean ± SD) |
| --- | ---: | ---: | ---: |
| RandomForest | 0.4280 ± 0.0031 | 0.4254 ± 0.0028 | 0.5497 ± 0.0009 |
| LogisticRegression | 0.4302 ± 0.0047 | 0.4865 ± 0.0132 | 0.5040 ± 0.0020 |
| DummyMostFrequent | 0.1661 ± 0.0000 | 0.2500 ± 0.0000 | 0.4974 ± 0.0000 |

### Per-Class Performance Across Seeds (Mean ± SD)

| Model | Class | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| RandomForest | Functional | 1148 | 0.6715 ± 0.0029 | 0.6902 ± 0.0081 | 0.6807 ± 0.0027 |
| RandomForest | Partially functional | 582 | 0.3884 ± 0.0034 | 0.3780 ± 0.0148 | 0.3830 ± 0.0092 |
| RandomForest | Non-functional | 493 | 0.4953 ± 0.0047 | 0.4963 ± 0.0141 | 0.4957 ± 0.0076 |
| RandomForest | Supertrans | 85 | 0.1723 ± 0.0114 | 0.1372 ± 0.0111 | 0.1527 ± 0.0114 |
| LogisticRegression | Functional | 1148 | 0.7658 ± 0.0011 | 0.5337 ± 0.0029 | 0.6290 ± 0.0024 |
| LogisticRegression | Partially functional | 582 | 0.4160 ± 0.0026 | 0.3774 ± 0.0095 | 0.3957 ± 0.0055 |
| LogisticRegression | Non-functional | 493 | 0.4789 ± 0.0051 | 0.5957 ± 0.0100 | 0.5309 ± 0.0034 |
| LogisticRegression | Supertrans | 85 | 0.1015 ± 0.0099 | 0.4392 ± 0.0546 | 0.1649 ± 0.0169 |

## 3. Feature Ablation & Position/Domain Dependence (Seeds 42, 123, 2026)

- **Config A (Position-only):** `position`, `domain` (2 features).
- **Config B (Substitution-only):** Amino-acid identity and substitution/physicochemical deltas, excluding `position` and `domain` (24 features).
- **Config C (Complete):** All 26 independent features (`Config A + Config B`).

| Configuration | Model | Macro-F1 (Mean ± SD) | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |
| --- | --- | ---: | ---: | ---: |
| Config A: Position-only (position, domain) | RandomForest | 0.4343 ± 0.0064 | 0.4793 ± 0.0071 | 0.5077 ± 0.0072 |
| Config A: Position-only (position, domain) | LogisticRegression | 0.4215 ± 0.0044 | 0.4830 ± 0.0033 | 0.4919 ± 0.0040 |
| Config A: Position-only (position, domain) | DummyMostFrequent | 0.1661 ± 0.0000 | 0.2500 ± 0.0000 | 0.4974 ± 0.0000 |
| Config B: AA identity & substitution properties (excluding position/domain) | RandomForest | 0.3455 ± 0.0051 | 0.3863 ± 0.0096 | 0.4084 ± 0.0076 |
| Config B: AA identity & substitution properties (excluding position/domain) | LogisticRegression | 0.3263 ± 0.0040 | 0.3861 ± 0.0052 | 0.3682 ± 0.0067 |
| Config B: AA identity & substitution properties (excluding position/domain) | DummyMostFrequent | 0.1661 ± 0.0000 | 0.2500 ± 0.0000 | 0.4974 ± 0.0000 |
| Config C: Complete feature set | RandomForest | 0.4280 ± 0.0031 | 0.4254 ± 0.0028 | 0.5497 ± 0.0009 |
| Config C: Complete feature set | LogisticRegression | 0.4302 ± 0.0047 | 0.4865 ± 0.0132 | 0.5040 ± 0.0020 |
| Config C: Complete feature set | DummyMostFrequent | 0.1661 ± 0.0000 | 0.2500 ± 0.0000 | 0.4974 ± 0.0000 |

### Position/Domain Coupling & Domain Boundary Audit

- **Deterministic relationship:** `domain` in `src/features.py` is a deterministic piecewise interval mapping of `position` (`TAD: 1–61`, `PRD: 62–93`, `DBD: 94–292`, `NLS_Linker: 293–324`, `OD: 325–356`, `Linker: 357–363`, `CTD: 364–393`). Each `position` maps to exactly 1 `domain` ($H(\text{domain} \mid \text{position}) = 0$), and `domain` explains `86.35%` ($\eta^2 = 0.8635$) of the variance in `position`.
- **Biological defensibility vs. `MutationView.Domain_function`:** The intervals align with canonical UniProt P04637 TP53 regions, differing at minor boundary conventions on ~`2.3%` (`53 / 2,308`) of variants (`13` residues at `60–61` in `TAD` vs. `SH3-like/Pro-rich`; `28` at `94–97` in `DBD` vs. `SH3-like/Pro-rich`; `12` at `323–324` in `NLS_Linker` vs. `Tetramerisation`). These are purely positional domain definitions with zero assay leakage.
- **Distinguishing position vs. substitution information:** Residue-position information (`Config A`) captures broad regional tolerance (e.g., structured `DBD` vs. `TAD`/`CTD` termini) across unseen positions, whereas substitution-specific information (`Config B`) captures local amino-acid chemistry regardless of where a residue sits in the protein.

## 4. Error Analysis (Random Forest, Config C, Pooled Across 3 Seeds = 6,924 OOF Predictions)

| Actual \ Predicted | Functional | Partially functional | Non-functional | Supertrans | Row Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Functional | 2377 | 637 | 341 | 89 | 0.6902 |
| Partially functional | 685 | 660 | 369 | 32 | 0.3780 |
| Non-functional | 339 | 359 | 734 | 47 | 0.4963 |
| Supertrans | 139 | 43 | 38 | 35 | 0.1373 |

### Observed Error Patterns

- **Top off-diagonal confusions (pooled counts):** `Partially functional` → `Functional` (685 / 39.2% of actual); `Functional` → `Partially functional` (637 / 18.5% of actual); `Partially functional` → `Non-functional` (369 / 21.1% of actual); `Non-functional` → `Partially functional` (359 / 24.3% of actual); `Functional` → `Non-functional` (341 / 9.9% of actual).
- **`Partially functional` ambiguity:** `Partially functional` variants (`n=582` per seed) split across both flanking classes (`Functional` 39.2%, `Non-functional` 21.1%), with 37.8% recall.
- **`Supertrans` difficulty & class imbalance:** `Supertrans` represents `3.68%` (`85 / 2,308`) of variants. Random Forest recalls `13.7%` (`35 / 255` pooled), predicting `54.5%` (`139 / 255`) as `Functional`. Class-weighted Logistic Regression increases `Supertrans` recall (`0.4392 ± 0.0546`) at the cost of low precision (`0.1015 ± 0.0099`).

## 5. Held-Out Validation Permutation Importance (Random Forest, Config C)

Computed strictly on held-out validation folds (`f1_macro` drop across 15 folds = 3 seeds × 5 folds, `10` repeats/fold). Permutation importance reflects model-specific predictive reliance under held-out evaluation and **does not prove biological causation**.

### Why Individual Permutation Importance Is Misleading for Correlated Features

Because `domain` is deterministically derived from `position` ($\eta^2 = 0.8635$), permuting `domain` while leaving `position` fixed creates out-of-distribution `(position, wrong_domain)` pairs, while permuting `position` alone still leaves `domain` intact. Similarly, the 24 substitution features (`wt_aa`, `mut_aa`, `blosum62`, `grantham_distance`, and physicochemical deltas) are strongly inter-correlated, so permuting any single column leaves 23 surrogate columns intact—making individual substitution features appear near zero or slightly negative (`-0.00017` to `-0.00145`) even when the group as a whole carries signal.

### Grouped Permutation Importance (Jointly Permuted Feature Groups, 15 Held-Out Folds)

| Feature Group | Columns Permuted Jointly | Mean Macro-F1 Drop | SD Across 15 Folds |
| --- | --- | ---: | ---: |
| **Positional group** | `position`, `domain` (2 features) | **+0.14151** | 0.02204 |
| **Substitution group** | 24 AA identity & physicochemical features | **+0.08228** | 0.02118 |

*Individual single-column permutation ranks (recorded in `models/model_metadata.json` for reference; interpret cautiously due to collinearity):* `domain` (`+0.12883 ± 0.02074`), `position` (`+0.04155 ± 0.01848`), followed by near-zero/negative single-column values for correlated substitution variables (`delta_charge`: `-0.00017`, `mut_charge`: `-0.00053`, etc.).

## 6. Production Model Consistency & Configuration Recommendation

- **Production consistency verified:** `models/tp53_rf_pipeline.joblib` is trained with **Config C** (all `26` `FEATURE_COLUMNS`), `OneHotEncoder` on `['wt_aa', 'mut_aa', 'domain']`, `StandardScaler` on the `23` numeric features, and `RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample', random_state=42)`. `pipeline.feature_names_in_`, `models/model_metadata.json`, and `src/predictor.py` match identically.
- **Recommendation — Retain Config C (do not switch production to Config A):**
  1. Across the dataset, **302 of 391 residue positions (77.2%)** contain multiple different `TransactivationClass` labels across different substitutions at that same position (for example, at residue `220`, `Y220F` is `Functional` while `Y220C/D/H/N/S` are `Non-functional`; at residue `147`, `V147F` is `Functional`, `V147A/I/L` are `Partially functional`, and `V147D/G` are `Non-functional`).
  2. A **Config A (`position`, `domain` only)** model is completely blind to which amino acid is substituted and would assign identical predictions and scores to `Y220F` and `Y220C`, or to `V147F`, `V147L`, and `V147D`.
  3. Grouped permutation importance confirms the 24 substitution features jointly contribute `+0.08228 ± 0.02118` macro-F1 on held-out folds, and Config C yields higher overall accuracy (`0.5497` vs. `0.5077` for RF) and higher Logistic Regression macro-F1 (`0.4302` vs. `0.4215`).

## 7. Methodological Scope & Limitations

- **Observed baseline performance (not an absolute ceiling):** Out-of-fold macro-F1 (~`0.43`) reflects what these baseline models achieve using only primary-sequence positions and amino-acid physicochemical constants—without 3D structural descriptors (solvent accessibility, core burial, DNA-contact status) or evolutionary conservation features.
- **No independent external test set:** All metrics come from 5-fold residue-grouped cross-validation on the `2,308`-variant NCI TP53 corpus.
- **Assay-derived labels, not absolute biological truth:** `TransactivationClass` labels reflect Ishioka yeast promoter reporter assays, not human in-vivo biology or drug resistance.
- **Not a clinical predictor:** Beating `DummyClassifier` does not make these models clinically reliable or predictive of rezatapopt resistance.

## Saved Artifacts

- `models/tp53_rf_pipeline.joblib`
- `models/model_metadata.json`

## 8. Phase 4 Structural Feature Evaluation (PDB 4HJE, Chain A)

- **Structural coverage:** `200 / 391` residue positions (`51.15%`), representing `1,180 / 2,308` variants (`51.13%`).
- **Primary RSA choice:** Isolated Chain `A` RSA (`rsa_isolated_chain_a`, ShrakeRupley + Tien et al. 2013 max-ASA); DNA-bound RSA (`rsa_dna_bound_chain_a`) is saved separately in `tp53_4hje_structural_features.csv` for reference.
- **Identical grouped folds:** Exact same `StratifiedGroupKFold(n_splits=5, shuffle=True)` folds across seeds `[42, 123, 2026]` used within each dataset comparison. Production model (`Config C`) was **not** modified.

### 8.1 DBD-Covered Subset Comparison (`n = 1,180` Variants, `200` Positions, Zero Missing Values)

| Experiment | Model | Macro-F1 (Mean ± SD) | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |
| --- | --- | ---: | ---: | ---: |
| A. Config C baseline (sequence/physicochemical) | RandomForest | 0.3247 ± 0.0039 | 0.3254 ± 0.0036 | 0.4305 ± 0.0038 |
| A. Config C baseline (sequence/physicochemical) | LogisticRegression | 0.3299 ± 0.0093 | 0.3499 ± 0.0165 | 0.3932 ± 0.0076 |
| A. Config C baseline (sequence/physicochemical) | DummyMostFrequent | 0.1356 ± 0.0000 | 0.2500 ± 0.0000 | 0.3720 ± 0.0000 |
| B. Config C + RSA (isolated Chain A) | RandomForest | 0.3446 ± 0.0020 | 0.3484 ± 0.0026 | 0.4633 ± 0.0045 |
| B. Config C + RSA (isolated Chain A) | LogisticRegression | 0.3899 ± 0.0165 | 0.4279 ± 0.0227 | 0.4633 ± 0.0137 |
| B. Config C + RSA (isolated Chain A) | DummyMostFrequent | 0.1356 ± 0.0000 | 0.2500 ± 0.0000 | 0.3720 ± 0.0000 |
| C. Config C + Protein Contact Count (5.0 A) | RandomForest | 0.3378 ± 0.0077 | 0.3416 ± 0.0067 | 0.4534 ± 0.0083 |
| C. Config C + Protein Contact Count (5.0 A) | LogisticRegression | 0.3953 ± 0.0122 | 0.4490 ± 0.0117 | 0.4596 ± 0.0122 |
| C. Config C + Protein Contact Count (5.0 A) | DummyMostFrequent | 0.1356 ± 0.0000 | 0.2500 ± 0.0000 | 0.3720 ± 0.0000 |
| D. Config C + All 5 Initial Structural Features | RandomForest | 0.3846 ± 0.0024 | 0.3906 ± 0.0018 | 0.5184 ± 0.0033 |
| D. Config C + All 5 Initial Structural Features | LogisticRegression | 0.4186 ± 0.0027 | 0.4662 ± 0.0035 | 0.4876 ± 0.0049 |
| D. Config C + All 5 Initial Structural Features | DummyMostFrequent | 0.1356 ± 0.0000 | 0.2500 ± 0.0000 | 0.3720 ± 0.0000 |

#### DBD Subset Per-Class Performance (Random Forest, Mean ± SD Across 3 Seeds)

| Class (Support) | Config C F1 | Config C + All Struct F1 | Config C Recall | Config C + All Struct Recall |
| --- | ---: | ---: | ---: | ---: |
| Functional (`350`) | 0.4017 ± 0.0091 | 0.4982 ± 0.0043 | 0.3838 ± 0.0071 | 0.5114 ± 0.0214 |
| Partially functional (`360`) | 0.3605 ± 0.0111 | 0.3757 ± 0.0106 | 0.3704 ± 0.0214 | 0.3648 ± 0.0203 |
| Non-functional (`439`) | 0.5366 ± 0.0094 | 0.6644 ± 0.0034 | 0.5475 ± 0.0149 | 0.6864 ± 0.0141 |
| Supertrans (`31`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

#### DBD Subset Pooled Confusion Matrix (Random Forest, Config C + All Structural, 3 Seeds = 3,540 OOF Predictions)

| Actual \ Predicted | Functional | Partially functional | Non-functional | Supertrans |
| --- | ---: | ---: | ---: | ---: |
| Functional | 537 | 340 | 165 | 8 |
| Partially functional | 366 | 394 | 317 | 3 |
| Non-functional | 147 | 262 | 904 | 4 |
| Supertrans | 55 | 20 | 18 | 0 |

### 8.2 Full Dataset Comparison (`n = 2,308` Variants, `391` Positions, In-Fold Imputation)

| Experiment | Model | Macro-F1 (Mean ± SD) | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |
| --- | --- | ---: | ---: | ---: |
| Full 1. Config C baseline | RandomForest | 0.4280 ± 0.0031 | 0.4254 ± 0.0028 | 0.5497 ± 0.0009 |
| Full 1. Config C baseline | LogisticRegression | 0.4302 ± 0.0047 | 0.4865 ± 0.0132 | 0.5040 ± 0.0020 |
| Full 1. Config C baseline | DummyMostFrequent | 0.1661 ± 0.0000 | 0.2500 ± 0.0000 | 0.4974 ± 0.0000 |
| Full 2. Config C + has_dbd_structure indicator only | RandomForest | 0.4275 ± 0.0027 | 0.4248 ± 0.0028 | 0.5497 ± 0.0011 |
| Full 2. Config C + has_dbd_structure indicator only | LogisticRegression | 0.4273 ± 0.0048 | 0.4825 ± 0.0136 | 0.5012 ± 0.0018 |
| Full 2. Config C + has_dbd_structure indicator only | DummyMostFrequent | 0.1661 ± 0.0000 | 0.2500 ± 0.0000 | 0.4974 ± 0.0000 |
| Full 3. Config C + has_dbd_structure + All 5 Structural Features (in-fold median + indicator) | RandomForest | 0.4686 ± 0.0037 | 0.4622 ± 0.0038 | 0.5888 ± 0.0007 |
| Full 3. Config C + has_dbd_structure + All 5 Structural Features (in-fold median + indicator) | LogisticRegression | 0.4810 ± 0.0043 | 0.5535 ± 0.0111 | 0.5467 ± 0.0033 |
| Full 3. Config C + has_dbd_structure + All 5 Structural Features (in-fold median + indicator) | DummyMostFrequent | 0.1661 ± 0.0000 | 0.2500 ± 0.0000 | 0.4974 ± 0.0000 |

#### Full Dataset Pooled Confusion Matrix (Random Forest, Config C + Structural + Imputer, 3 Seeds = 6,924 OOF Predictions)

| Actual \ Predicted | Functional | Partially functional | Non-functional | Supertrans |
| --- | ---: | ---: | ---: | ---: |
| Functional | 2477 | 668 | 233 | 66 |
| Partially functional | 743 | 636 | 349 | 18 |
| Non-functional | 246 | 290 | 929 | 14 |
| Supertrans | 163 | 34 | 23 | 35 |
