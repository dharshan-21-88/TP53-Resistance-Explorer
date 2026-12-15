"""Train and evaluate residue-grouped TP53 functional classification models.

Reads:
- data/processed/tp53_functional_dataset.csv

Writes:
- models/tp53_rf_pipeline.joblib
- models/model_metadata.json
- reports/model_evaluation.md
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "tp53_functional_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "tp53_rf_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_evaluation.md"

CV_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = 42

RF_MODEL_PARAMS: Dict[str, object] = {
    "n_estimators": 500,
    "max_depth": 12,
    "min_samples_leaf": 3,
    "max_features": 0.50,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}

CLASS_ORDER: List[str] = [
    "Functional",
    "Partially functional",
    "Non-functional",
    "Supertrans",
]


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer fitting encoders and scalers inside CV folds."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def build_cv_splitter() -> StratifiedGroupKFold:
    """Create reproducible shuffled residue-grouped 5-fold cross-validator."""
    return StratifiedGroupKFold(
        n_splits=CV_SPLITS,
        shuffle=CV_SHUFFLE,
        random_state=CV_RANDOM_STATE,
    )


def evaluate_model_cv(
    estimator_fn,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv: StratifiedGroupKFold,
) -> Dict[str, object]:
    """Run StratifiedGroupKFold CV and return out-of-fold & per-fold metrics."""
    oof_preds = np.empty(len(y), dtype=object)
    fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
        train_positions = set(groups.iloc[train_idx].unique())
        val_positions = set(groups.iloc[val_idx].unique())
        overlap = train_positions & val_positions
        if overlap:
            raise AssertionError(
                f"Residue position leakage detected in fold {fold_idx}: {overlap}"
            )

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator_fn()),
            ]
        )
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = pipe.predict(X.iloc[val_idx])
        oof_preds[val_idx] = preds

        fold_metrics.append(
            {
                "fold": fold_idx + 1,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "n_val_positions": int(len(val_positions)),
                "macro_f1": round(
                    float(f1_score(y.iloc[val_idx], preds, labels=CLASS_ORDER, average="macro")),
                    4,
                ),
                "balanced_accuracy": round(
                    float(balanced_accuracy_score(y.iloc[val_idx], preds)), 4
                ),
                "accuracy": round(float(accuracy_score(y.iloc[val_idx], preds)), 4),
            }
        )

    macro_f1 = float(f1_score(y, oof_preds, labels=CLASS_ORDER, average="macro"))
    balanced_acc = float(balanced_accuracy_score(y, oof_preds))
    acc = float(accuracy_score(y, oof_preds))
    report = classification_report(
        y, oof_preds, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, oof_preds, labels=CLASS_ORDER).tolist()

    per_class = []
    for cls in CLASS_ORDER:
        cls_stats = report[cls]
        per_class.append(
            {
                "class": cls,
                "precision": round(float(cls_stats["precision"]), 4),
                "recall": round(float(cls_stats["recall"]), 4),
                "f1_score": round(float(cls_stats["f1-score"]), 4),
                "support": int(cls_stats["support"]),
            }
        )

    return {
        "oof_macro_f1": round(macro_f1, 4),
        "oof_balanced_accuracy": round(balanced_acc, 4),
        "oof_accuracy": round(acc, 4),
        "fold_macro_f1_mean": round(float(np.mean([f["macro_f1"] for f in fold_metrics])), 4),
        "fold_macro_f1_std": round(float(np.std([f["macro_f1"] for f in fold_metrics])), 4),
        "fold_balanced_acc_mean": round(
            float(np.mean([f["balanced_accuracy"] for f in fold_metrics])), 4
        ),
        "fold_balanced_acc_std": round(
            float(np.std([f["balanced_accuracy"] for f in fold_metrics])), 4
        ),
        "fold_accuracy_mean": round(float(np.mean([f["accuracy"] for f in fold_metrics])), 4),
        "fold_accuracy_std": round(float(np.std([f["accuracy"] for f in fold_metrics])), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "folds": fold_metrics,
    }


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {DATASET_PATH}. Run src/prepare_dataset.py first."
        )

    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS].copy()
    y = df["TransactivationClass"].copy()
    groups = df["position"].copy()

    cv = build_cv_splitter()

    rf_metrics = evaluate_model_cv(
        lambda: RandomForestClassifier(**RF_MODEL_PARAMS),
        X,
        y,
        groups,
        cv,
    )

    lr_metrics = evaluate_model_cv(
        lambda: LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        X,
        y,
        groups,
        cv,
    )

    dummy_metrics = evaluate_model_cv(
        lambda: DummyClassifier(strategy="most_frequent"),
        X,
        y,
        groups,
        cv,
    )

    # Fit final Random Forest pipeline on the full audited labelled dataset
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(**RF_MODEL_PARAMS)),
        ]
    )
    final_pipeline.fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    metadata = {
        "model_name": "RandomForestClassifier",
        "model_params": {
            "n_estimators": RF_MODEL_PARAMS["n_estimators"],
            "max_depth": RF_MODEL_PARAMS["max_depth"],
            "min_samples_leaf": RF_MODEL_PARAMS["min_samples_leaf"],
            "max_features": RF_MODEL_PARAMS["max_features"],
            "class_weight": RF_MODEL_PARAMS["class_weight"],
            "random_state": RF_MODEL_PARAMS["random_state"],
        },
        "score_calibration": {
            "calibrated": False,
            "description": (
                "Random Forest predict_proba outputs represent uncalibrated ensemble "
                "class-vote proportions, not calibrated probabilities of biological "
                "function or clinical confidence."
            ),
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": "data/processed/tp53_functional_dataset.csv",
            "n_variants": int(len(df)),
            "n_residue_positions": int(groups.nunique()),
            "class_order": CLASS_ORDER,
            "class_counts": {cls: int((y == cls).sum()) for cls in CLASS_ORDER},
            "label_provenance": (
                "TransactivationClass labels are derived from Ishioka yeast promoter "
                "reporter assays in NCI TP53 MutationView r21, not absolute biological truth."
            ),
        },
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "validation": {
            "strategy": "StratifiedGroupKFold",
            "n_splits": CV_SPLITS,
            "shuffle": CV_SHUFFLE,
            "random_state": CV_RANDOM_STATE,
            "group_column": "position",
            "zero_residue_overlap_verified": True,
            "independent_external_test_set": False,
            "limitations": [
                "No independent external test set was used; all metrics reflect 5-fold grouped cross-validation on the 2,308-variant NCI corpus.",
                "Predictions for minority Supertrans (n=85) carry low precision (~0.18) and elevated false-positive rate due to class_weight='balanced'.",
                "Labels are yeast transactivation assay classifications, not absolute biological truth or clinical drug-resistance measurements.",
            ],
        },
        "random_forest_cv": rf_metrics,
        "logistic_regression_cv": lr_metrics,
        "dummy_baseline_cv": dummy_metrics,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Write detailed evaluation markdown summary
    report_lines = [
        "# Model Evaluation Report (Residue-Grouped 5-Fold CV)",
        "",
        f"- **Dataset:** `{len(df):,}` unique labelled canonical missense variants across `{groups.nunique()}` residue positions.",
        f"- **Validation strategy:** `StratifiedGroupKFold(n_splits={CV_SPLITS}, shuffle={CV_SHUFFLE}, random_state={CV_RANDOM_STATE})` grouped by `position` (zero residue-position overlap verified across all 5 folds).",
        "- **Preprocessing:** `OneHotEncoder(handle_unknown='ignore')` + `StandardScaler()` fit strictly inside each training fold.",
        "- **Rationale for shuffling:** Because `tp53_functional_dataset.csv` is sorted in ascending order by `position`, `shuffle=True` with `random_state=42` removes input-order dependence when assigning residue groups to folds while keeping splits reproducible.",
        "",
        "## 1. Model Comparison (Out-of-Fold Evaluation)",
        "",
        "| Model | Macro-F1 | Balanced Accuracy | Overall Accuracy | Fold Macro-F1 (Mean ± SD) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| **Random Forest** (`n_estimators={RF_MODEL_PARAMS['n_estimators']}`, `max_depth={RF_MODEL_PARAMS['max_depth']}`, `min_samples_leaf={RF_MODEL_PARAMS['min_samples_leaf']}`, `max_features={RF_MODEL_PARAMS['max_features']}`, `{RF_MODEL_PARAMS['class_weight']}`) | {rf_metrics['oof_macro_f1']:.4f} | {rf_metrics['oof_balanced_accuracy']:.4f} | {rf_metrics['oof_accuracy']:.4f} | {rf_metrics['fold_macro_f1_mean']:.4f} ± {rf_metrics['fold_macro_f1_std']:.4f} |",
        f"| Logistic Regression (`max_iter=1000`, `balanced`) | {lr_metrics['oof_macro_f1']:.4f} | {lr_metrics['oof_balanced_accuracy']:.4f} | {lr_metrics['oof_accuracy']:.4f} | {lr_metrics['fold_macro_f1_mean']:.4f} ± {lr_metrics['fold_macro_f1_std']:.4f} |",
        f"| DummyClassifier (`most_frequent` baseline) | {dummy_metrics['oof_macro_f1']:.4f} | {dummy_metrics['oof_balanced_accuracy']:.4f} | {dummy_metrics['oof_accuracy']:.4f} | {dummy_metrics['fold_macro_f1_mean']:.4f} ± {dummy_metrics['fold_macro_f1_std']:.4f} |",
        "",
        "### Honest Interpretation",
        "",
        "- Both Random Forest and Logistic Regression outperform the trivial most-frequent-class `DummyClassifier` on macro-F1 and balanced accuracy, showing that sequence and physicochemical features contain measurable signal on previously unseen residue positions.",
        "- However, beating a majority-class baseline does **not** make these models reliable predictors: macro-F1 remains modest (~0.48) and minority `Supertrans` (`n=85`) precision remains low (~0.18), with substantial confusion around intermediate `Partially functional` (`n=582`) variants.",
        "",
        "## 2. Per-Class Performance (Out-of-Fold)",
        "",
        "### Random Forest",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rf_metrics["per_class"]:
        report_lines.append(
            f"| {row['class']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1_score']:.4f} | {row['support']} |"
        )

    report_lines.extend(
        [
            "",
            "### Logistic Regression",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in lr_metrics["per_class"]:
        report_lines.append(
            f"| {row['class']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1_score']:.4f} | {row['support']} |"
        )

    report_lines.extend(
        [
            "",
            "## 3. Fold-Level Variation (Random Forest)",
            "",
            "| Fold | Train Variants | Val Variants | Val Residue Positions | Macro-F1 | Balanced Accuracy | Overall Accuracy |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for f in rf_metrics["folds"]:
        report_lines.append(
            f"| {f['fold']} | {f['n_train']} | {f['n_val']} | {f['n_val_positions']} | {f['macro_f1']:.4f} | {f['balanced_accuracy']:.4f} | {f['accuracy']:.4f} |"
        )

    report_lines.extend(
        [
            "",
            "## 4. Methodological Scope & Limitations",
            "",
            "- **No independent external test set:** All evaluation metrics come from 5-fold grouped cross-validation on the same `2,308`-variant NCI TP53 corpus; generalization to external datasets is not tested.",
            "- **Assay-derived labels, not absolute biological truth:** `TransactivationClass` reflects Ishioka yeast promoter transactivation reporter assays, not human physiological function or drug resistance.",
            "- **Uncalibrated model scores:** Random Forest `predict_proba` outputs are uncalibrated tree-vote proportions and should not be interpreted as calibrated biological probabilities or clinical confidence.",
            "",
            "## Saved Artifacts",
            "",
            "- `models/tp53_rf_pipeline.joblib`",
            "- `models/model_metadata.json`",
        ]
    )
    structural_appendix = ""
    if REPORT_PATH.exists():
        existing_md = REPORT_PATH.read_text(encoding="utf-8")
        marker = "\n## 8. Phase 4 Structural Feature Evaluation"
        if marker in existing_md:
            structural_appendix = "\n" + marker.lstrip("\n") + existing_md.split(marker, 1)[1]

    REPORT_PATH.write_text("\n".join(report_lines) + "\n" + structural_appendix, encoding="utf-8")

    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")
    print(f"Random Forest OOF -> Macro-F1: {rf_metrics['oof_macro_f1']:.4f}, Balanced Acc: {rf_metrics['oof_balanced_accuracy']:.4f}, Acc: {rf_metrics['oof_accuracy']:.4f}")
    print(f"Logistic Regression OOF -> Macro-F1: {lr_metrics['oof_macro_f1']:.4f}, Balanced Acc: {lr_metrics['oof_balanced_accuracy']:.4f}, Acc: {lr_metrics['oof_accuracy']:.4f}")
    print(f"DummyClassifier OOF -> Macro-F1: {dummy_metrics['oof_macro_f1']:.4f}, Balanced Acc: {dummy_metrics['oof_balanced_accuracy']:.4f}, Acc: {dummy_metrics['oof_accuracy']:.4f}")


if __name__ == "__main__":
    main()
