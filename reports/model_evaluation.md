# Model Evaluation Report (Residue-Grouped 5-Fold CV)

- **Dataset:** `2,308` unique labelled canonical missense variants across `391` residue positions.
- **Validation:** `StratifiedGroupKFold(n_splits=5)` grouped by `position` (zero residue-position overlap verified across all 5 folds).
- **Preprocessing:** `OneHotEncoder` + `StandardScaler` fit strictly inside each fold.

## Model Comparison (Out-of-Fold Evaluation)

| Model | Macro-F1 | Balanced Accuracy | Overall Accuracy |
| --- | ---: | ---: | ---: |
| **Random Forest** (`n_estimators=300`, `balanced_subsample`) | 0.4345 | 0.4322 | 0.5633 |
| Logistic Regression (`max_iter=1000`, `balanced`) | 0.4264 | 0.4852 | 0.4952 |

## Random Forest Per-Class Performance (Out-of-Fold)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Functional | 0.6784 | 0.7056 | 0.6917 | 1148 |
| Partially functional | 0.3989 | 0.3763 | 0.3873 | 582 |
| Non-functional | 0.5220 | 0.5294 | 0.5257 | 493 |
| Supertrans | 0.1538 | 0.1176 | 0.1333 | 85 |

## Saved Artifacts

- `models/tp53_rf_pipeline.joblib`
- `models/model_metadata.json`
