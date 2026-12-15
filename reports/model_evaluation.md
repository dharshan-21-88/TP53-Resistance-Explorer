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
- **Missingness handling (F3 cleaned):** `SimpleImputer(strategy='median', add_indicator=False)` fit strictly inside each training fold, with `has_dbd_structure` serving as the sole explicit coverage indicator.
- **Primary RSA choice:** Isolated Chain `A` (`rsa_isolated_chain_a`, ShrakeRupley + Tien et al. 2013 max-ASA); `rsa_dna_bound_chain_a` is evaluated separately in `E1`/`E2` and never mixed with `rsa_isolated_chain_a`.
- **Identical grouped folds:** Precomputed `StratifiedGroupKFold(n_splits=5, shuffle=True)` splits across seeds `[42, 123, 2026]`, grouped by `position`. Production `Config C` model was **not** modified.

### 8.1 DBD-Covered Subset Ablations (`n = 1,180`, `200` Positions, Zero Missing Values)

*(DummyMostFrequent on DBD subset: Macro-F1 `0.1356 ± 0.0000`, Balanced Acc `0.2500 ± 0.0000`, Accuracy `0.3720 ± 0.0000`.)*

#### Individual Additions & Full 5-Feature Combination (`A`, `B1–B5`, `C`)

| Experiment | Model | Macro-F1 (Mean ± SD) | Δ Macro-F1 vs Base | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: |
| A. Config C baseline | RandomForest | 0.3247 ± 0.0039 | +0.0000 | 0.3254 ± 0.0036 | 0.4305 ± 0.0038 |
| A. Config C baseline | LogisticRegression | 0.3299 ± 0.0093 | +0.0000 | 0.3499 ± 0.0165 | 0.3932 ± 0.0076 |
| B1. Config C + rsa_isolated_chain_a | RandomForest | 0.3446 ± 0.0020 | +0.0199 | 0.3484 ± 0.0026 | 0.4633 ± 0.0045 |
| B1. Config C + rsa_isolated_chain_a | LogisticRegression | 0.3899 ± 0.0165 | +0.0600 | 0.4279 ± 0.0227 | 0.4633 ± 0.0137 |
| B2. Config C + protein_contact_count_5a | RandomForest | 0.3378 ± 0.0077 | +0.0131 | 0.3416 ± 0.0067 | 0.4534 ± 0.0083 |
| B2. Config C + protein_contact_count_5a | LogisticRegression | 0.3953 ± 0.0122 | +0.0654 | 0.4490 ± 0.0117 | 0.4596 ± 0.0122 |
| B3. Config C + protein_dna_contact_count_5a | RandomForest | 0.3275 ± 0.0037 | +0.0028 | 0.3281 ± 0.0036 | 0.4330 ± 0.0045 |
| B3. Config C + protein_dna_contact_count_5a | LogisticRegression | 0.3414 ± 0.0116 | +0.0116 | 0.3590 ± 0.0201 | 0.4087 ± 0.0100 |
| B4. Config C + dist_to_dna | RandomForest | 0.3394 ± 0.0057 | +0.0147 | 0.3424 ± 0.0061 | 0.4540 ± 0.0087 |
| B4. Config C + dist_to_dna | LogisticRegression | 0.3504 ± 0.0098 | +0.0206 | 0.3704 ± 0.0149 | 0.4232 ± 0.0087 |
| B5. Config C + dist_to_zn | RandomForest | 0.3431 ± 0.0063 | +0.0184 | 0.3459 ± 0.0060 | 0.4585 ± 0.0079 |
| B5. Config C + dist_to_zn | LogisticRegression | 0.3605 ± 0.0116 | +0.0306 | 0.3998 ± 0.0188 | 0.4263 ± 0.0104 |
| C. Config C + All 5 Primary Structural Features | RandomForest | 0.3846 ± 0.0024 | +0.0599 | 0.3906 ± 0.0018 | 0.5184 ± 0.0033 |
| C. Config C + All 5 Primary Structural Features | LogisticRegression | 0.4186 ± 0.0027 | +0.0887 | 0.4662 ± 0.0035 | 0.4876 ± 0.0049 |

#### Leave-One-Out Ablations From 5 Primary Features (`D1–D5`)

| Experiment | Model | Macro-F1 (Mean ± SD) | Δ Macro-F1 vs Base | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: |
| C. Config C + All 5 Primary Structural Features | RandomForest | 0.3846 ± 0.0024 | +0.0599 | 0.3906 ± 0.0018 | 0.5184 ± 0.0033 |
| C. Config C + All 5 Primary Structural Features | LogisticRegression | 0.4186 ± 0.0027 | +0.0887 | 0.4662 ± 0.0035 | 0.4876 ± 0.0049 |
| D1. LOO drop rsa_isolated_chain_a | RandomForest | 0.3595 ± 0.0073 | +0.0348 | 0.3650 ± 0.0062 | 0.4856 ± 0.0079 |
| D1. LOO drop rsa_isolated_chain_a | LogisticRegression | 0.4089 ± 0.0067 | +0.0790 | 0.4629 ± 0.0065 | 0.4740 ± 0.0086 |
| D2. LOO drop protein_contact_count_5a | RandomForest | 0.3877 ± 0.0027 | +0.0630 | 0.3927 ± 0.0016 | 0.5209 ± 0.0021 |
| D2. LOO drop protein_contact_count_5a | LogisticRegression | 0.4132 ± 0.0035 | +0.0833 | 0.4544 ± 0.0061 | 0.4884 ± 0.0053 |
| D3. LOO drop protein_dna_contact_count_5a | RandomForest | 0.3796 ± 0.0055 | +0.0549 | 0.3858 ± 0.0046 | 0.5127 ± 0.0061 |
| D3. LOO drop protein_dna_contact_count_5a | LogisticRegression | 0.4117 ± 0.0061 | +0.0818 | 0.4648 ± 0.0093 | 0.4754 ± 0.0056 |
| D4. LOO drop dist_to_dna | RandomForest | 0.3750 ± 0.0018 | +0.0503 | 0.3801 ± 0.0010 | 0.5042 ± 0.0019 |
| D4. LOO drop dist_to_dna | LogisticRegression | 0.4101 ± 0.0090 | +0.0803 | 0.4568 ± 0.0132 | 0.4788 ± 0.0055 |
| D5. LOO drop dist_to_zn | RandomForest | 0.3754 ± 0.0089 | +0.0507 | 0.3809 ± 0.0090 | 0.5057 ± 0.0116 |
| D5. LOO drop dist_to_zn | LogisticRegression | 0.4105 ± 0.0083 | +0.0806 | 0.4561 ± 0.0091 | 0.4811 ± 0.0085 |

#### Alternative DNA-Bound RSA Comparison (`E1–E2`)

| Experiment | Model | Macro-F1 (Mean ± SD) | Δ Macro-F1 vs Base | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: |
| B1. Config C + rsa_isolated_chain_a | RandomForest | 0.3446 ± 0.0020 | +0.0199 | 0.3484 ± 0.0026 | 0.4633 ± 0.0045 |
| B1. Config C + rsa_isolated_chain_a | LogisticRegression | 0.3899 ± 0.0165 | +0.0600 | 0.4279 ± 0.0227 | 0.4633 ± 0.0137 |
| E1. Config C + rsa_dna_bound_chain_a | RandomForest | 0.3602 ± 0.0043 | +0.0355 | 0.3632 ± 0.0037 | 0.4828 ± 0.0044 |
| E1. Config C + rsa_dna_bound_chain_a | LogisticRegression | 0.4016 ± 0.0121 | +0.0717 | 0.4409 ± 0.0163 | 0.4783 ± 0.0092 |
| C. Config C + All 5 Primary Structural Features | RandomForest | 0.3846 ± 0.0024 | +0.0599 | 0.3906 ± 0.0018 | 0.5184 ± 0.0033 |
| C. Config C + All 5 Primary Structural Features | LogisticRegression | 0.4186 ± 0.0027 | +0.0887 | 0.4662 ± 0.0035 | 0.4876 ± 0.0049 |
| E2. Config C + All 5 (swapping rsa_dna_bound_chain_a) | RandomForest | 0.3862 ± 0.0009 | +0.0615 | 0.3918 ± 0.0020 | 0.5198 ± 0.0028 |
| E2. Config C + All 5 (swapping rsa_dna_bound_chain_a) | LogisticRegression | 0.4205 ± 0.0066 | +0.0907 | 0.4718 ± 0.0122 | 0.4890 ± 0.0048 |

#### Per-Seed Paired Differences vs. Config C Baseline (`A`) on DBD Subset

| Experiment | Model | Seed 42 `ΔF1` | Seed 123 `ΔF1` | Seed 2026 `ΔF1` | Mean `ΔF1` | Mean `ΔBal` | Mean `ΔAcc` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1. Config C + rsa_isolated_chain_a | RandomForest | +0.0187 | +0.0141 | +0.0268 | +0.0199 | +0.0229 | +0.0328 |
| B1. Config C + rsa_isolated_chain_a | LogisticRegression | +0.0477 | +0.0667 | +0.0656 | +0.0600 | +0.0780 | +0.0701 |
| B2. Config C + protein_contact_count_5a | RandomForest | +0.0059 | +0.0182 | +0.0153 | +0.0131 | +0.0162 | +0.0229 |
| B2. Config C + protein_contact_count_5a | LogisticRegression | +0.0581 | +0.0735 | +0.0646 | +0.0654 | +0.0991 | +0.0664 |
| B3. Config C + protein_dna_contact_count_5a | RandomForest | +0.0029 | +0.0025 | +0.0031 | +0.0028 | +0.0026 | +0.0025 |
| B3. Config C + protein_dna_contact_count_5a | LogisticRegression | +0.0115 | +0.0079 | +0.0153 | +0.0116 | +0.0091 | +0.0155 |
| B4. Config C + dist_to_dna | RandomForest | +0.0133 | +0.0174 | +0.0134 | +0.0147 | +0.0169 | +0.0235 |
| B4. Config C + dist_to_dna | LogisticRegression | +0.0164 | +0.0281 | +0.0172 | +0.0206 | +0.0205 | +0.0300 |
| B5. Config C + dist_to_zn | RandomForest | +0.0152 | +0.0221 | +0.0179 | +0.0184 | +0.0205 | +0.0280 |
| B5. Config C + dist_to_zn | LogisticRegression | +0.0276 | +0.0307 | +0.0335 | +0.0306 | +0.0499 | +0.0331 |
| C. Config C + All 5 Primary Structural Features | RandomForest | +0.0576 | +0.0556 | +0.0665 | +0.0599 | +0.0652 | +0.0879 |
| C. Config C + All 5 Primary Structural Features | LogisticRegression | +0.0943 | +0.0938 | +0.0780 | +0.0887 | +0.1163 | +0.0944 |
| D1. LOO drop rsa_isolated_chain_a | RandomForest | +0.0256 | +0.0333 | +0.0456 | +0.0348 | +0.0395 | +0.0551 |
| D1. LOO drop rsa_isolated_chain_a | LogisticRegression | +0.0797 | +0.0834 | +0.0740 | +0.0790 | +0.1130 | +0.0808 |
| D2. LOO drop protein_contact_count_5a | RandomForest | +0.0605 | +0.0608 | +0.0677 | +0.0630 | +0.0672 | +0.0904 |
| D2. LOO drop protein_contact_count_5a | LogisticRegression | +0.0950 | +0.0816 | +0.0734 | +0.0833 | +0.1045 | +0.0952 |
| D3. LOO drop protein_dna_contact_count_5a | RandomForest | +0.0499 | +0.0484 | +0.0663 | +0.0549 | +0.0603 | +0.0822 |
| D3. LOO drop protein_dna_contact_count_5a | LogisticRegression | +0.0829 | +0.0875 | +0.0751 | +0.0818 | +0.1149 | +0.0822 |
| D4. LOO drop dist_to_dna | RandomForest | +0.0490 | +0.0455 | +0.0565 | +0.0503 | +0.0547 | +0.0737 |
| D4. LOO drop dist_to_dna | LogisticRegression | +0.0780 | +0.0851 | +0.0777 | +0.0803 | +0.1069 | +0.0856 |
| D5. LOO drop dist_to_zn | RandomForest | +0.0449 | +0.0397 | +0.0674 | +0.0507 | +0.0554 | +0.0752 |
| D5. LOO drop dist_to_zn | LogisticRegression | +0.0787 | +0.0870 | +0.0761 | +0.0806 | +0.1062 | +0.0879 |
| E1. Config C + rsa_dna_bound_chain_a | RandomForest | +0.0328 | +0.0364 | +0.0374 | +0.0355 | +0.0378 | +0.0523 |
| E1. Config C + rsa_dna_bound_chain_a | LogisticRegression | +0.0655 | +0.0769 | +0.0728 | +0.0717 | +0.0910 | +0.0851 |
| E2. Config C + All 5 (swapping rsa_dna_bound_chain_a) | RandomForest | +0.0633 | +0.0550 | +0.0662 | +0.0615 | +0.0664 | +0.0893 |
| E2. Config C + All 5 (swapping rsa_dna_bound_chain_a) | LogisticRegression | +0.0924 | +0.0931 | +0.0865 | +0.0907 | +0.1219 | +0.0958 |

#### DBD Subset Per-Class Performance (`Config C` vs. `C. Config C + All 5 Primary`, Mean ± SD Across 3 Seeds)

| Model | Class (Support) | `Config C` F1 | `+All 5 Struct` F1 | `Config C` Recall | `+All 5 Struct` Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| RandomForest | Functional (`350`) | 0.4017 ± 0.0091 | 0.4982 ± 0.0043 | 0.3838 ± 0.0071 | 0.5114 ± 0.0214 |
| RandomForest | Partially functional (`360`) | 0.3605 ± 0.0111 | 0.3757 ± 0.0106 | 0.3704 ± 0.0214 | 0.3648 ± 0.0203 |
| RandomForest | Non-functional (`439`) | 0.5366 ± 0.0094 | 0.6644 ± 0.0034 | 0.5475 ± 0.0149 | 0.6864 ± 0.0141 |
| RandomForest | Supertrans (`31`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| LogisticRegression | Functional (`350`) | 0.3884 ± 0.0144 | 0.4532 ± 0.0101 | 0.3676 ± 0.0181 | 0.4181 ± 0.0129 |
| LogisticRegression | Partially functional (`360`) | 0.3356 ± 0.0311 | 0.3905 ± 0.0154 | 0.3241 ± 0.0388 | 0.3870 ± 0.0203 |
| LogisticRegression | Non-functional (`439`) | 0.5229 ± 0.0074 | 0.6444 ± 0.0036 | 0.4822 ± 0.0075 | 0.6295 ± 0.0011 |
| LogisticRegression | Supertrans (`31`) | 0.0725 ± 0.0191 | 0.1862 ± 0.0138 | 0.2258 ± 0.0527 | 0.4301 ± 0.0304 |

### 8.2 Full Dataset Comparison (`n = 2,308`, `391` Positions, `add_indicator=False`)

*(DummyMostFrequent on full dataset: Macro-F1 `0.1661 ± 0.0000`, Balanced Acc `0.2500 ± 0.0000`, Accuracy `0.4974 ± 0.0000`.)*

| Experiment | Model | Macro-F1 (Mean ± SD) | Δ Macro-F1 vs Base | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: |
| F1. Config C baseline | RandomForest | 0.4280 ± 0.0031 | +0.0000 | 0.4254 ± 0.0028 | 0.5497 ± 0.0009 |
| F1. Config C baseline | LogisticRegression | 0.4302 ± 0.0047 | +0.0000 | 0.4865 ± 0.0132 | 0.5040 ± 0.0020 |
| F2. Config C + has_dbd_structure | RandomForest | 0.4275 ± 0.0027 | -0.0005 | 0.4248 ± 0.0028 | 0.5497 ± 0.0011 |
| F2. Config C + has_dbd_structure | LogisticRegression | 0.4273 ± 0.0048 | -0.0028 | 0.4825 ± 0.0136 | 0.5012 ± 0.0018 |
| F3. Config C + has_dbd_structure + All 5 Structural (in-fold median, add_indicator=False) | RandomForest | 0.4663 ± 0.0021 | +0.0382 | 0.4599 ± 0.0017 | 0.5882 ± 0.0047 |
| F3. Config C + has_dbd_structure + All 5 Structural (in-fold median, add_indicator=False) | LogisticRegression | 0.4811 ± 0.0040 | +0.0510 | 0.5535 ± 0.0108 | 0.5469 ± 0.0032 |

#### Full Dataset Per-Seed Paired Differences vs. Config C Baseline (`F1`)

| Experiment | Model | Seed 42 `ΔF1` | Seed 123 `ΔF1` | Seed 2026 `ΔF1` | Mean `ΔF1` | Mean `ΔBal` | Mean `ΔAcc` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F2. Config C + has_dbd_structure | RandomForest | -0.0013 | -0.0006 | +0.0004 | -0.0005 | -0.0006 | +0.0000 |
| F2. Config C + has_dbd_structure | LogisticRegression | -0.0021 | -0.0063 | -0.0001 | -0.0028 | -0.0040 | -0.0029 |
| F3. Config C + has_dbd_structure + All 5 Structural (in-fold median, add_indicator=False) | RandomForest | +0.0367 | +0.0408 | +0.0372 | +0.0382 | +0.0345 | +0.0386 |
| F3. Config C + has_dbd_structure + All 5 Structural (in-fold median, add_indicator=False) | LogisticRegression | +0.0553 | +0.0442 | +0.0534 | +0.0510 | +0.0670 | +0.0429 |

### 8.3 Scientific Interpretation (Observed Associations, Not Causal Proof)

- **Individual vs. combined features:** Across single additions on the DBD subset, Random Forest macro-F1 ranges from `0.3275` to `0.3446` and Logistic Regression ranges from `0.3414` to `0.3953`, compared with `0.3846` (RF) and `0.4186` (LR) when all 5 primary structural features are combined—confirming that combining burial/packing (`rsa_isolated_chain_a`, `protein_contact_count_5a`) with spatial landmark distances (`dist_to_dna`, `dist_to_zn`, `protein_dna_contact_count_5a`) outperforms any single structural descriptor alone.
- **Leave-one-out sensitivity (change vs. 5-feature `C`):** For RF: `D1(-RSA)=-0.0251`, `D2(-ProtContacts)=+0.0031`, `D3(-DNAContacts)=-0.0050`, `D4(-DistDNA)=-0.0096`, `D5(-DistZn)=-0.0092`. For LR: `D1(-RSA)=-0.0097`, `D2(-ProtContacts)=-0.0054`, `D3(-DNAContacts)=-0.0069`, `D4(-DistDNA)=-0.0085`, `D5(-DistZn)=-0.0081`.
- **Cleaned full-dataset check (`add_indicator=False`):** Removing the 5 redundant imputer indicators preserves the full-dataset improvement in `F3` while `F2` (`has_dbd_structure` alone) still provides zero gain, confirming the signal comes from the wild-type structural features rather than missingness-indicator artifacts.
