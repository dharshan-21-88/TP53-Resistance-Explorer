"""Evaluate wild-type 4HJE structural features under repeated residue-grouped CV.

Does NOT overwrite the production model (models/tp53_rf_pipeline.joblib) or
tp53_functional_dataset.csv. Reads data/processed/tp53_functional_with_structure.csv,
runs repeated 5-fold StratifiedGroupKFold(shuffle=True) across seeds [42, 123, 2026]
on both:
1. The DBD-covered subset (n=1,180 variants across 200 positions, zero missing structural values)
2. The full corpus (n=2,308 variants across 391 positions) with in-fold imputation

Appends/updates Phase 4 structural evaluation results in reports/model_evaluation.md
and saves structured results in reports/structural_evaluation_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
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

from src.diagnostics import REPEATED_SEEDS, summarize_across_seeds  # noqa: E402
from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES  # noqa: E402
from src.structural_features import PRIMARY_STRUCTURAL_COLUMNS  # noqa: E402
from src.train_model import CLASS_ORDER, CV_SPLITS, REPORT_PATH  # noqa: E402

MERGED_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "tp53_functional_with_structure.csv"
STRUCT_SUMMARY_JSON = PROJECT_ROOT / "reports" / "structural_evaluation_summary.json"

DBD_EXPERIMENTS: Dict[str, Dict[str, object]] = {
    "A_config_c_baseline": {
        "label": "A. Config C baseline (sequence/physicochemical)",
        "features": list(FEATURE_COLUMNS),
    },
    "B_config_c_plus_rsa": {
        "label": "B. Config C + RSA (isolated Chain A)",
        "features": list(FEATURE_COLUMNS) + ["rsa_isolated_chain_a"],
    },
    "C_config_c_plus_contacts": {
        "label": "C. Config C + Protein Contact Count (5.0 A)",
        "features": list(FEATURE_COLUMNS) + ["protein_contact_count_5a"],
    },
    "D_config_c_plus_all_struct": {
        "label": "D. Config C + All 5 Initial Structural Features",
        "features": list(FEATURE_COLUMNS) + list(PRIMARY_STRUCTURAL_COLUMNS),
    },
}

FULL_EXPERIMENTS: Dict[str, Dict[str, object]] = {
    "F1_config_c_baseline": {
        "label": "Full 1. Config C baseline",
        "features": list(FEATURE_COLUMNS),
    },
    "F2_config_c_plus_indicator": {
        "label": "Full 2. Config C + has_dbd_structure indicator only",
        "features": list(FEATURE_COLUMNS) + ["has_dbd_structure"],
    },
    "F3_config_c_plus_all_struct_imputed": {
        "label": "Full 3. Config C + has_dbd_structure + All 5 Structural Features (in-fold median + indicator)",
        "features": list(FEATURE_COLUMNS) + ["has_dbd_structure"] + list(PRIMARY_STRUCTURAL_COLUMNS),
    },
}


def build_structural_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    """Build ColumnTransformer with in-fold imputation + scaling for numeric/structural features."""
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop",
    )


def get_estimators() -> Dict[str, Callable[[], object]]:
    return {
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=1,
        ),
        "LogisticRegression": lambda: LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "DummyMostFrequent": lambda: DummyClassifier(strategy="most_frequent"),
    }


def evaluate_experiment(
    df: pd.DataFrame,
    experiments: Dict[str, Dict[str, object]],
    seeds: List[int] = REPEATED_SEEDS,
) -> Dict[str, object]:
    """Run repeated 5-fold StratifiedGroupKFold with identical folds across experiments & models."""
    y = df["TransactivationClass"].reset_index(drop=True)
    groups = df["position"].reset_index(drop=True)
    estimators = get_estimators()

    # Precompute identical folds per seed once so all experiments use exact same splits
    seed_splits: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=CV_SPLITS, shuffle=True, random_state=seed)
        splits = list(cv.split(df[FEATURE_COLUMNS], y, groups))
        for fold_idx, (tr, va) in enumerate(splits):
            if set(groups.iloc[tr]).intersection(set(groups.iloc[va])):
                raise AssertionError(f"Residue overlap in seed={seed}, fold={fold_idx+1}")
        seed_splits[seed] = splits

    out: Dict[str, object] = {}
    for exp_key, exp_info in experiments.items():
        feat_cols: List[str] = list(exp_info["features"])
        X = df[feat_cols].reset_index(drop=True)
        models_out: Dict[str, object] = {}

        for model_key, est_fn in estimators.items():
            per_seed = []
            for seed in seeds:
                oof_preds = np.empty(len(y), dtype=object)
                for tr, va in seed_splits[seed]:
                    pipe = Pipeline(
                        steps=[
                            ("preprocessor", build_structural_preprocessor(feat_cols)),
                            ("classifier", est_fn()),
                        ]
                    )
                    pipe.fit(X.iloc[tr], y.iloc[tr])
                    oof_preds[va] = pipe.predict(X.iloc[va])

                macro_f1 = float(f1_score(y, oof_preds, labels=CLASS_ORDER, average="macro"))
                bal_acc = float(balanced_accuracy_score(y, oof_preds))
                acc = float(accuracy_score(y, oof_preds))
                rep = classification_report(
                    y, oof_preds, labels=CLASS_ORDER, output_dict=True, zero_division=0
                )
                cm = confusion_matrix(y, oof_preds, labels=CLASS_ORDER).tolist()

                per_class = {
                    cls: {
                        "precision": round(float(rep[cls]["precision"]), 4),
                        "recall": round(float(rep[cls]["recall"]), 4),
                        "f1_score": round(float(rep[cls]["f1-score"]), 4),
                        "support": int(rep[cls]["support"]),
                    }
                    for cls in CLASS_ORDER
                }
                per_seed.append(
                    {
                        "seed": seed,
                        "n_oof": int(len(oof_preds)),
                        "oof_macro_f1": round(macro_f1, 4),
                        "oof_balanced_accuracy": round(bal_acc, 4),
                        "oof_accuracy": round(acc, 4),
                        "per_class": per_class,
                        "confusion_matrix": cm,
                    }
                )

            models_out[model_key] = {
                "per_seed": per_seed,
                "summary": summarize_across_seeds(per_seed),
            }

        out[exp_key] = {
            "label": exp_info["label"],
            "n_features": len(feat_cols),
            "features": feat_cols,
            "models": models_out,
        }
    return out


def append_structural_section_to_report(summary: Dict[str, object]) -> None:
    """Update reports/model_evaluation.md cleanly with Phase 4 structural evaluation results."""
    marker = "## 8. Phase 4 Structural Feature Evaluation (PDB 4HJE, Chain A)"
    existing_text = REPORT_PATH.read_text(encoding="utf-8")
    if marker in existing_text:
        existing_text = existing_text.split(marker)[0].rstrip() + "\n"

    dbd = summary["dbd_subset"]
    full = summary["full_dataset"]

    lines = [
        "",
        marker,
        "",
        f"- **Structural coverage:** `{summary['coverage']['n_mapped_positions']} / {summary['coverage']['n_total_positions']}` residue positions (`{summary['coverage']['pct_positions']:.2f}%`), representing `{summary['coverage']['n_mapped_variants']:,} / {summary['coverage']['n_total_variants']:,}` variants (`{summary['coverage']['pct_variants']:.2f}%`).",
        "- **Primary RSA choice:** Isolated Chain `A` RSA (`rsa_isolated_chain_a`, ShrakeRupley + Tien et al. 2013 max-ASA); DNA-bound RSA (`rsa_dna_bound_chain_a`) is saved separately in `tp53_4hje_structural_features.csv` for reference.",
        "- **Identical grouped folds:** Exact same `StratifiedGroupKFold(n_splits=5, shuffle=True)` folds across seeds `[42, 123, 2026]` used within each dataset comparison. Production model (`Config C`) was **not** modified.",
        "",
        f"### 8.1 DBD-Covered Subset Comparison (`n = {summary['coverage']['n_mapped_variants']:,}` Variants, `{summary['coverage']['n_mapped_positions']}` Positions, Zero Missing Values)",
        "",
        "| Experiment | Model | Macro-F1 (Mean ± SD) | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for key in ["A_config_c_baseline", "B_config_c_plus_rsa", "C_config_c_plus_contacts", "D_config_c_plus_all_struct"]:
        exp = dbd[key]
        for m in ["RandomForest", "LogisticRegression", "DummyMostFrequent"]:
            s = exp["models"][m]["summary"]
            lines.append(
                f"| {exp['label']} | {m} | {s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f} | {s['balanced_accuracy_mean']:.4f} ± {s['balanced_accuracy_std']:.4f} | {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} |"
            )

    # Per-class comparison on DBD subset (Config C vs Config C + All Structural)
    lines.extend(
        [
            "",
            "#### DBD Subset Per-Class Performance (Random Forest, Mean ± SD Across 3 Seeds)",
            "",
            "| Class (Support) | Config C F1 | Config C + All Struct F1 | Config C Recall | Config C + All Struct Recall |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    pc_base = dbd["A_config_c_baseline"]["models"]["RandomForest"]["summary"]["per_class"]
    pc_full = dbd["D_config_c_plus_all_struct"]["models"]["RandomForest"]["summary"]["per_class"]
    for cls in CLASS_ORDER:
        b = pc_base[cls]
        f = pc_full[cls]
        lines.append(
            f"| {cls} (`{b['support']}`) | {b['f1_mean']:.4f} ± {b['f1_std']:.4f} | {f['f1_mean']:.4f} ± {f['f1_std']:.4f} | {b['recall_mean']:.4f} ± {b['recall_std']:.4f} | {f['recall_mean']:.4f} ± {f['recall_std']:.4f} |"
        )

    # Pooled confusion matrix for Config C + All Struct on DBD subset
    pcm_dbd = dbd["D_config_c_plus_all_struct"]["models"]["RandomForest"]["summary"]["pooled_confusion_matrix"]
    lines.extend(
        [
            "",
            "#### DBD Subset Pooled Confusion Matrix (Random Forest, Config C + All Structural, 3 Seeds = 3,540 OOF Predictions)",
            "",
            "| Actual \\ Predicted | Functional | Partially functional | Non-functional | Supertrans |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, cls in enumerate(CLASS_ORDER):
        lines.append(f"| {cls} | {pcm_dbd[i][0]} | {pcm_dbd[i][1]} | {pcm_dbd[i][2]} | {pcm_dbd[i][3]} |")

    lines.extend(
        [
            "",
            f"### 8.2 Full Dataset Comparison (`n = {summary['coverage']['n_total_variants']:,}` Variants, `{summary['coverage']['n_total_positions']}` Positions, In-Fold Imputation)",
            "",
            "| Experiment | Model | Macro-F1 (Mean ± SD) | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for key in ["F1_config_c_baseline", "F2_config_c_plus_indicator", "F3_config_c_plus_all_struct_imputed"]:
        exp = full[key]
        for m in ["RandomForest", "LogisticRegression", "DummyMostFrequent"]:
            s = exp["models"][m]["summary"]
            lines.append(
                f"| {exp['label']} | {m} | {s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f} | {s['balanced_accuracy_mean']:.4f} ± {s['balanced_accuracy_std']:.4f} | {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} |"
            )

    # Pooled confusion matrix for Full 3
    pcm_full = full["F3_config_c_plus_all_struct_imputed"]["models"]["RandomForest"]["summary"]["pooled_confusion_matrix"]
    lines.extend(
        [
            "",
            "#### Full Dataset Pooled Confusion Matrix (Random Forest, Config C + Structural + Imputer, 3 Seeds = 6,924 OOF Predictions)",
            "",
            "| Actual \\ Predicted | Functional | Partially functional | Non-functional | Supertrans |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, cls in enumerate(CLASS_ORDER):
        lines.append(f"| {cls} | {pcm_full[i][0]} | {pcm_full[i][1]} | {pcm_full[i][2]} | {pcm_full[i][3]} |")

    REPORT_PATH.write_text(existing_text + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = pd.read_csv(MERGED_DATASET_PATH)
    dbd_df = df[df["has_dbd_structure"] == 1].copy()

    dbd_results = evaluate_experiment(dbd_df, DBD_EXPERIMENTS, seeds=REPEATED_SEEDS)
    full_results = evaluate_experiment(df, FULL_EXPERIMENTS, seeds=REPEATED_SEEDS)

    summary = {
        "coverage": {
            "n_total_variants": int(len(df)),
            "n_mapped_variants": int(len(dbd_df)),
            "pct_variants": round(float(len(dbd_df) / len(df) * 100.0), 2),
            "n_total_positions": int(df["position"].nunique()),
            "n_mapped_positions": int(dbd_df["position"].nunique()),
            "pct_positions": round(float(dbd_df["position"].nunique() / df["position"].nunique() * 100.0), 2),
        },
        "dbd_subset": dbd_results,
        "full_dataset": full_results,
    }

    STRUCT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append_structural_section_to_report(summary)

    print("=== DBD SUBSET (n=1180, 200 positions) ===")
    for k in ["A_config_c_baseline", "B_config_c_plus_rsa", "C_config_c_plus_contacts", "D_config_c_plus_all_struct"]:
        rf = dbd_results[k]["models"]["RandomForest"]["summary"]
        lr = dbd_results[k]["models"]["LogisticRegression"]["summary"]
        print(f"  {k}: RF F1={rf['macro_f1_mean']:.4f}±{rf['macro_f1_std']:.4f} bal={rf['balanced_accuracy_mean']:.4f} acc={rf['accuracy_mean']:.4f} | LR F1={lr['macro_f1_mean']:.4f}±{lr['macro_f1_std']:.4f} bal={lr['balanced_accuracy_mean']:.4f}")

    print("=== FULL DATASET (n=2308, 391 positions) ===")
    for k in ["F1_config_c_baseline", "F2_config_c_plus_indicator", "F3_config_c_plus_all_struct_imputed"]:
        rf = full_results[k]["models"]["RandomForest"]["summary"]
        lr = full_results[k]["models"]["LogisticRegression"]["summary"]
        print(f"  {k}: RF F1={rf['macro_f1_mean']:.4f}±{rf['macro_f1_std']:.4f} bal={rf['balanced_accuracy_mean']:.4f} acc={rf['accuracy_mean']:.4f} | LR F1={lr['macro_f1_mean']:.4f}±{lr['macro_f1_std']:.4f} bal={lr['balanced_accuracy_mean']:.4f}")


if __name__ == "__main__":
    main()
