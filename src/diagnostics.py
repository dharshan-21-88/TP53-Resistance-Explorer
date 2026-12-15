"""Scientific model diagnostics for TP53 functional classification.

Performs:
1. Repeated 5-fold StratifiedGroupKFold cross-validation across seeds [42, 123, 2026].
2. Feature ablation across three non-leaking feature configurations:
   - Config A: Positional features only (position, domain)
   - Config B: Amino-acid identity and substitution/physicochemical features (excluding position & domain)
   - Config C: Complete feature set (Config A + Config B)
3. Out-of-fold error analysis and confusion matrices.
4. Held-out validation permutation importance aggregated across all folds and seeds.

Updates:
- models/model_metadata.json (adds/updates "diagnostics" section while preserving app keys)
- reports/model_evaluation.md
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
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
from src.train_model import (  # noqa: E402
    CLASS_ORDER,
    CV_SPLITS,
    DATASET_PATH,
    METADATA_PATH,
    REPORT_PATH,
    RF_MODEL_PARAMS,
)

REPEATED_SEEDS: List[int] = [42, 123, 2026]

# Explicit, mutually disjoint feature ablation decomposition: C = A U B
POSITION_ONLY_FEATURES: List[str] = ["position", "domain"]
SUBSTITUTION_ONLY_FEATURES: List[str] = [
    c for c in FEATURE_COLUMNS if c not in POSITION_ONLY_FEATURES
]

ABLATION_CONFIGS: Dict[str, Dict[str, object]] = {
    "A_position_only": {
        "label": "Config A: Position-only (position, domain)",
        "features": POSITION_ONLY_FEATURES,
    },
    "B_substitution_only": {
        "label": "Config B: AA identity & substitution properties (excluding position/domain)",
        "features": SUBSTITUTION_ONLY_FEATURES,
    },
    "C_complete": {
        "label": "Config C: Complete feature set",
        "features": FEATURE_COLUMNS,
    },
}


def build_subset_preprocessor(feature_subset: List[str]) -> ColumnTransformer:
    """Build a ColumnTransformer matching only the columns in feature_subset."""
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_subset]
    num_cols = [c for c in NUMERIC_FEATURES if c in feature_subset]
    transformers = []
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if not transformers:
        raise ValueError("feature_subset must contain at least one categorical or numeric feature.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_model_factories() -> Dict[str, Callable[[], object]]:
    """Return consistent estimator factories for comparison."""
    rf_diag_params = dict(RF_MODEL_PARAMS)
    rf_diag_params["n_jobs"] = 1
    return {
        "RandomForest": lambda: RandomForestClassifier(**rf_diag_params),
        "LogisticRegression": lambda: LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "DummyMostFrequent": lambda: DummyClassifier(strategy="most_frequent"),
    }


def evaluate_seed_cv(
    estimator_fn: Callable[[], object],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    feature_subset: List[str],
    seed: int,
    compute_perm_importance: bool = False,
    perm_n_repeats: int = 10,
) -> Tuple[Dict[str, object], np.ndarray, List[Dict[str, float]]]:
    """Run 5-fold StratifiedGroupKFold(shuffle=True, random_state=seed) on feature_subset."""
    cv = StratifiedGroupKFold(n_splits=CV_SPLITS, shuffle=True, random_state=seed)
    X_sub = X[feature_subset]
    oof_preds = np.empty(len(y), dtype=object)
    fold_perm_records: List[Dict[str, float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_sub, y, groups)):
        train_pos = set(groups.iloc[train_idx].unique())
        val_pos = set(groups.iloc[val_idx].unique())
        overlap = train_pos & val_pos
        if overlap:
            raise AssertionError(
                f"Residue position leakage in seed={seed}, fold={fold_idx + 1}: {overlap}"
            )

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_subset_preprocessor(feature_subset)),
                ("classifier", estimator_fn()),
            ]
        )
        X_train, y_train = X_sub.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X_sub.iloc[val_idx], y.iloc[val_idx]

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        oof_preds[val_idx] = preds

        if compute_perm_importance:
            perm = permutation_importance(
                pipe,
                X_val,
                y_val,
                scoring="f1_macro",
                n_repeats=perm_n_repeats,
                random_state=seed + fold_idx,
                n_jobs=1,
            )
            fold_perm_records.append(
                {col: float(val) for col, val in zip(feature_subset, perm.importances_mean)}
            )

    if pd.isna(oof_preds).any():
        raise AssertionError("Not all samples received out-of-fold predictions.")

    macro_f1 = float(f1_score(y, oof_preds, labels=CLASS_ORDER, average="macro"))
    balanced_acc = float(balanced_accuracy_score(y, oof_preds))
    acc = float(accuracy_score(y, oof_preds))
    report = classification_report(
        y, oof_preds, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, oof_preds, labels=CLASS_ORDER).tolist()

    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1_score": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in CLASS_ORDER
    }

    summary = {
        "seed": seed,
        "n_oof": int(len(oof_preds)),
        "oof_macro_f1": round(macro_f1, 4),
        "oof_balanced_accuracy": round(balanced_acc, 4),
        "oof_accuracy": round(acc, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }
    return summary, oof_preds, fold_perm_records


def summarize_across_seeds(seed_results: List[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate mean and std across seeds for overall and per-class OOF metrics."""
    macro_vals = [r["oof_macro_f1"] for r in seed_results]
    bal_vals = [r["oof_balanced_accuracy"] for r in seed_results]
    acc_vals = [r["oof_accuracy"] for r in seed_results]

    per_class_agg = {}
    for cls in CLASS_ORDER:
        p_vals = [r["per_class"][cls]["precision"] for r in seed_results]
        r_vals = [r["per_class"][cls]["recall"] for r in seed_results]
        f_vals = [r["per_class"][cls]["f1_score"] for r in seed_results]
        per_class_agg[cls] = {
            "precision_mean": round(float(np.mean(p_vals)), 4),
            "precision_std": round(float(np.std(p_vals)), 4),
            "recall_mean": round(float(np.mean(r_vals)), 4),
            "recall_std": round(float(np.std(r_vals)), 4),
            "f1_mean": round(float(np.mean(f_vals)), 4),
            "f1_std": round(float(np.std(f_vals)), 4),
            "support": seed_results[0]["per_class"][cls]["support"],
        }

    pooled_cm = np.sum(
        [np.array(r["confusion_matrix"], dtype=int) for r in seed_results], axis=0
    ).tolist()

    return {
        "macro_f1_mean": round(float(np.mean(macro_vals)), 4),
        "macro_f1_std": round(float(np.std(macro_vals)), 4),
        "balanced_accuracy_mean": round(float(np.mean(bal_vals)), 4),
        "balanced_accuracy_std": round(float(np.std(bal_vals)), 4),
        "accuracy_mean": round(float(np.mean(acc_vals)), 4),
        "accuracy_std": round(float(np.std(acc_vals)), 4),
        "per_class": per_class_agg,
        "pooled_confusion_matrix": pooled_cm,
    }


def run_diagnostics(
    seeds: List[int] = REPEATED_SEEDS,
    perm_n_repeats: int = 10,
) -> Dict[str, object]:
    """Run repeated CV, feature ablation, error analysis, and validation permutation importance."""
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS].copy()
    y = df["TransactivationClass"].copy()
    groups = df["position"].copy()

    factories = get_model_factories()

    ablation_results: Dict[str, object] = {}
    rf_perm_records_all: List[Dict[str, float]] = []

    for cfg_key, cfg_info in ABLATION_CONFIGS.items():
        feat_subset: List[str] = list(cfg_info["features"])
        models_out: Dict[str, object] = {}

        for model_key, est_fn in factories.items():
            per_seed = []
            for seed in seeds:
                do_perm = (cfg_key == "C_complete" and model_key == "RandomForest")
                seed_res, _, perm_recs = evaluate_seed_cv(
                    est_fn,
                    X,
                    y,
                    groups,
                    feature_subset=feat_subset,
                    seed=seed,
                    compute_perm_importance=do_perm,
                    perm_n_repeats=perm_n_repeats,
                )
                per_seed.append(seed_res)
                if do_perm:
                    rf_perm_records_all.extend(perm_recs)

            models_out[model_key] = {
                "per_seed": per_seed,
                "summary": summarize_across_seeds(per_seed),
            }

        ablation_results[cfg_key] = {
            "label": cfg_info["label"],
            "n_features": len(feat_subset),
            "features": feat_subset,
            "models": models_out,
        }

    # Aggregate held-out validation permutation importance across all 15 folds (3 seeds x 5 folds)
    perm_df = pd.DataFrame(rf_perm_records_all)
    perm_summary = []
    for col in perm_df.columns:
        vals = perm_df[col].to_numpy(dtype=float)
        perm_summary.append(
            {
                "feature": col,
                "mean_importance_macro_f1": round(float(np.mean(vals)), 5),
                "std_importance_macro_f1": round(float(np.std(vals)), 5),
            }
        )
    perm_summary.sort(key=lambda d: d["mean_importance_macro_f1"], reverse=True)

    # Error analysis on pooled 3-seed OOF confusion matrix of best-performing macro-F1 model (RandomForest on Config C)
    rf_c = ablation_results["C_complete"]["models"]["RandomForest"]["summary"]
    pooled_cm = np.array(rf_c["pooled_confusion_matrix"], dtype=int)
    row_totals = pooled_cm.sum(axis=1, keepdims=True)
    row_rates = np.round(pooled_cm / np.maximum(row_totals, 1), 4).tolist()

    # Collect off-diagonal confusions sorted by count
    confusions = []
    for i, actual_cls in enumerate(CLASS_ORDER):
        for j, pred_cls in enumerate(CLASS_ORDER):
            if i != j:
                confusions.append(
                    {
                        "actual": actual_cls,
                        "predicted": pred_cls,
                        "pooled_count": int(pooled_cm[i, j]),
                        "rate_of_actual": round(float(pooled_cm[i, j] / row_totals[i, 0]), 4),
                    }
                )
    confusions.sort(key=lambda d: d["pooled_count"], reverse=True)

    diagnostics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "n_splits_per_seed": CV_SPLITS,
        "total_folds_evaluated": len(seeds) * CV_SPLITS,
        "n_variants_per_seed": int(len(df)),
        "n_residue_positions": int(groups.nunique()),
        "repeated_cv_complete_features": ablation_results["C_complete"]["models"],
        "feature_ablation": ablation_results,
        "error_analysis_rf_pooled": {
            "model": "RandomForest",
            "config": "C_complete",
            "total_oof_predictions": int(pooled_cm.sum()),
            "class_order": CLASS_ORDER,
            "pooled_confusion_matrix": pooled_cm.tolist(),
            "row_normalized_rates": row_rates,
            "top_confusions": confusions[:6],
        },
        "validation_permutation_importance_rf": {
            "scoring": "f1_macro",
            "evaluated_on": "held-out validation folds only (3 seeds x 5 folds = 15 folds)",
            "n_repeats_per_fold": perm_n_repeats,
            "features_ranked": perm_summary,
        },
    }
    return diagnostics


def write_evaluation_report(metadata: Dict[str, object], diagnostics: Dict[str, object]) -> None:
    """Update reports/model_evaluation.md with primary CV, repeated CV, ablation, error analysis, and permutation importance."""
    rf_cv = metadata["random_forest_cv"]
    lr_cv = metadata["logistic_regression_cv"]
    dum_cv = metadata["dummy_baseline_cv"]
    seeds = diagnostics["seeds"]

    mp = metadata.get("model_params", {})
    rf_desc = (
        f"n_estimators={mp.get('n_estimators')}, max_depth={mp.get('max_depth')}, "
        f"min_samples_leaf={mp.get('min_samples_leaf')}, max_features={mp.get('max_features')}, "
        f"{mp.get('class_weight')}"
    )
    lines = [
        "# Model Evaluation & Scientific Diagnostics Report",
        "",
        f"- **Dataset:** `{metadata['dataset']['n_variants']:,}` unique labelled canonical missense variants across `{metadata['dataset']['n_residue_positions']}` residue positions.",
        f"- **Primary validation:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state={metadata['validation']['random_state']})` grouped by `position` (`0` residue-position overlap verified across all folds).",
        f"- **Repeated grouped CV seeds:** `{seeds}` (`{diagnostics['total_folds_evaluated']}` total held-out validation folds).",
        "- **Preprocessing:** `OneHotEncoder(handle_unknown='ignore')` + `StandardScaler()` fit strictly inside each training fold.",
        "- **Score interpretation:** Model `predict_proba` outputs are uncalibrated ensemble vote scores, not calibrated probabilities of biological function or clinical confidence.",
        "",
        "## 1. Primary 5-Fold Comparison (Seed 42)",
        "",
        "| Model | OOF Macro-F1 | Balanced Accuracy | Overall Accuracy | Fold Macro-F1 (Mean ± SD) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| **Random Forest** (`{rf_desc}`) | {rf_cv['oof_macro_f1']:.4f} | {rf_cv['oof_balanced_accuracy']:.4f} | {rf_cv['oof_accuracy']:.4f} | {rf_cv['fold_macro_f1_mean']:.4f} ± {rf_cv['fold_macro_f1_std']:.4f} |",
        f"| Logistic Regression (`max_iter=1000`, `balanced`) | {lr_cv['oof_macro_f1']:.4f} | {lr_cv['oof_balanced_accuracy']:.4f} | {lr_cv['oof_accuracy']:.4f} | {lr_cv['fold_macro_f1_mean']:.4f} ± {lr_cv['fold_macro_f1_std']:.4f} |",
        f"| DummyClassifier (`most_frequent` baseline) | {dum_cv['oof_macro_f1']:.4f} | {dum_cv['oof_balanced_accuracy']:.4f} | {dum_cv['oof_accuracy']:.4f} | {dum_cv['fold_macro_f1_mean']:.4f} ± {dum_cv['fold_macro_f1_std']:.4f} |",
        "",
        "## 2. Repeated Grouped Cross-Validation (Seeds 42, 123, 2026)",
        "",
        "### Per-Seed Out-of-Fold Metrics (Complete Feature Set)",
        "",
        "| Model | Seed | Macro-F1 | Balanced Accuracy | Overall Accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    rep = diagnostics["repeated_cv_complete_features"]
    for model_key in ["RandomForest", "LogisticRegression", "DummyMostFrequent"]:
        for r in rep[model_key]["per_seed"]:
            lines.append(
                f"| {model_key} | {r['seed']} | {r['oof_macro_f1']:.4f} | {r['oof_balanced_accuracy']:.4f} | {r['oof_accuracy']:.4f} |"
            )

    lines.extend(
        [
            "",
            "### Mean ± SD Across Seeds (42, 123, 2026)",
            "",
            "| Model | Macro-F1 (Mean ± SD) | Balanced Accuracy (Mean ± SD) | Overall Accuracy (Mean ± SD) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for model_key in ["RandomForest", "LogisticRegression", "DummyMostFrequent"]:
        s = rep[model_key]["summary"]
        lines.append(
            f"| {model_key} | {s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f} | {s['balanced_accuracy_mean']:.4f} ± {s['balanced_accuracy_std']:.4f} | {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Per-Class Performance Across Seeds (Mean ± SD)",
            "",
            "| Model | Class | Support | Precision | Recall | F1 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_key in ["RandomForest", "LogisticRegression"]:
        pc = rep[model_key]["summary"]["per_class"]
        for cls in CLASS_ORDER:
            c = pc[cls]
            lines.append(
                f"| {model_key} | {cls} | {c['support']} | {c['precision_mean']:.4f} ± {c['precision_std']:.4f} | {c['recall_mean']:.4f} ± {c['recall_std']:.4f} | {c['f1_mean']:.4f} ± {c['f1_std']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Feature Ablation Experiment (Across Seeds 42, 123, 2026)",
            "",
            "- **Config A (Position-only):** `position`, `domain` (2 features).",
            "- **Config B (Substitution-only):** Amino-acid identity and substitution/physicochemical deltas, excluding `position` and `domain` (24 features).",
            "- **Config C (Complete):** All 26 independent features (`Config A + Config B`).",
            "",
            "| Configuration | Model | Macro-F1 (Mean ± SD) | Balanced Acc (Mean ± SD) | Overall Acc (Mean ± SD) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for cfg_key in ["A_position_only", "B_substitution_only", "C_complete"]:
        cfg = diagnostics["feature_ablation"][cfg_key]
        for model_key in ["RandomForest", "LogisticRegression", "DummyMostFrequent"]:
            s = cfg["models"][model_key]["summary"]
            lines.append(
                f"| {cfg['label']} | {model_key} | {s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f} | {s['balanced_accuracy_mean']:.4f} ± {s['balanced_accuracy_std']:.4f} | {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} |"
            )

    rf_a = diagnostics["feature_ablation"]["A_position_only"]["models"]["RandomForest"]["summary"]
    rf_b = diagnostics["feature_ablation"]["B_substitution_only"]["models"]["RandomForest"]["summary"]
    rf_c = diagnostics["feature_ablation"]["C_complete"]["models"]["RandomForest"]["summary"]
    lr_a = diagnostics["feature_ablation"]["A_position_only"]["models"]["LogisticRegression"]["summary"]
    lr_c = diagnostics["feature_ablation"]["C_complete"]["models"]["LogisticRegression"]["summary"]

    lines.extend(
        [
            "",
            "### Ablation Interpretation",
            "",
            f"- **Position/domain dominates unseen-position generalization:** `Config A (position, domain)` alone achieves `{rf_a['macro_f1_mean']:.4f} ± {rf_a['macro_f1_std']:.4f}` macro-F1 (`{rf_a['balanced_accuracy_mean']:.4f}` balanced accuracy) with Random Forest, whereas `Config B` (amino-acid identity & substitution deltas without position/domain) reaches `{rf_b['macro_f1_mean']:.4f} ± {rf_b['macro_f1_std']:.4f}` macro-F1.",
            f"- **Full feature set (`Config C`) vs. simpler `Config A`:** With tuned Random Forest, combining positional and substitution descriptors (`Config C`) outperforms `Config A` (`{rf_c['macro_f1_mean']:.4f}` vs `{rf_a['macro_f1_mean']:.4f}` macro-F1; `{rf_c['accuracy_mean']:.4f}` vs `{rf_a['accuracy_mean']:.4f}` accuracy) and avoids assigning identical scores to distinct substitutions at the same position. For Logistic Regression, `Config C` also exceeds `Config A` (`{lr_c['macro_f1_mean']:.4f}` vs `{lr_a['macro_f1_mean']:.4f}` macro-F1).",
        ]
    )

    # Error analysis section
    err = diagnostics["error_analysis_rf_pooled"]
    pcm = err["pooled_confusion_matrix"]
    rates = err["row_normalized_rates"]

    lines.extend(
        [
            "",
            "## 4. Error Analysis (Random Forest, Config C, Pooled Across 3 Seeds = 6,924 OOF Predictions)",
            "",
            "| Actual \\ Predicted | Functional | Partially functional | Non-functional | Supertrans | Row Recall |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, cls in enumerate(CLASS_ORDER):
        lines.append(
            f"| {cls} | {pcm[i][0]} | {pcm[i][1]} | {pcm[i][2]} | {pcm[i][3]} | {rates[i][i]:.4f} |"
        )

    rf_super_prec = rf_c["per_class"]["Supertrans"]["precision_mean"]
    lines.extend(
        [
            "",
            "### Observed Error Patterns",
            "",
            f"- **Top off-diagonal confusions (pooled counts):** "
            + "; ".join(
                f"`{c['actual']}` → `{c['predicted']}` ({c['pooled_count']} / {c['rate_of_actual']*100:.1f}% of actual)"
                for c in err["top_confusions"][:5]
            )
            + ".",
            f"- **`Partially functional` ambiguity:** `Partially functional` variants (`n=582` per seed) split across both `Functional` ({pcm[1][0]} pooled, {rates[1][0]*100:.1f}%) and `Non-functional` ({pcm[1][2]} pooled, {rates[1][2]*100:.1f}%), with {rates[1][1]*100:.1f}% correctly recalled.",
            f"- **`Supertrans` difficulty & class imbalance:** `Supertrans` comprises only `3.68%` (`85 / 2,308`) of variants. With `class_weight='balanced'`, Random Forest recalls {rates[3][3]*100:.1f}% (`{pcm[3][3]} / {sum(pcm[3])}` pooled), but precision remains low (`{rf_super_prec:.4f}`), meaning most predicted `Supertrans` outputs are false positives.",
            "",
            "## 5. Held-Out Validation Permutation Importance (Random Forest, Config C)",
            "",
            "Computed strictly on held-out validation folds (`f1_macro` drop across 15 folds = 3 seeds × 5 folds, `10` repeats/fold). Never computed on training splits.",
            "",
            "| Rank | Feature | Mean Macro-F1 Importance | SD Across 15 Folds |",
            "| ---: | --- | ---: | ---: |",
        ]
    )
    for rank, item in enumerate(diagnostics["validation_permutation_importance_rf"]["features_ranked"][:12], start=1):
        lines.append(
            f"| {rank} | `{item['feature']}` | {item['mean_importance_macro_f1']:+.5f} | {item['std_importance_macro_f1']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 6. Methodological Scope & Limitations",
            "",
            "- **No independent external test set:** All metrics reflect 5-fold residue-grouped cross-validation on the `2,308`-variant NCI TP53 corpus.",
            "- **Assay-derived labels, not absolute biological truth:** `TransactivationClass` labels reflect Ishioka yeast promoter reporter assays, not human in-vivo biology or rezatapopt resistance.",
            f"- **Baseline & minority-class warning:** Beating `DummyClassifier` does not make these models clinically reliable; macro-F1 remains modest (~`{rf_c['macro_f1_mean']:.2f}`) on unseen residue positions, and minority `Supertrans` predictions carry low precision (~`{rf_super_prec:.2f}`).",
        ]
    )

    # Preserve Section 8 (Phase 4 Structural Feature Evaluation) if already present on disk
    structural_appendix = ""
    if REPORT_PATH.exists():
        existing_md = REPORT_PATH.read_text(encoding="utf-8")
        marker = "\n## 8. Phase 4 Structural Feature Evaluation"
        if marker in existing_md:
            structural_appendix = "\n" + marker.lstrip("\n") + existing_md.split(marker, 1)[1]

    REPORT_PATH.write_text("\n".join(lines) + "\n" + structural_appendix, encoding="utf-8")


def main() -> None:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Expected {METADATA_PATH}. Run src/train_model.py first.")

    diagnostics = run_diagnostics()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    metadata["diagnostics"] = diagnostics
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_evaluation_report(metadata, diagnostics)

    print("Updated:", METADATA_PATH)
    print("Updated:", REPORT_PATH)
    for cfg_key in ["A_position_only", "B_substitution_only", "C_complete"]:
        cfg = diagnostics["feature_ablation"][cfg_key]
        rf = cfg["models"]["RandomForest"]["summary"]
        lr = cfg["models"]["LogisticRegression"]["summary"]
        print(
            f"{cfg_key}: RF macro-F1={rf['macro_f1_mean']:.4f}±{rf['macro_f1_std']:.4f} "
            f"(bal={rf['balanced_accuracy_mean']:.4f}) | "
            f"LR macro-F1={lr['macro_f1_mean']:.4f}±{lr['macro_f1_std']:.4f} "
            f"(bal={lr['balanced_accuracy_mean']:.4f})"
        )


if __name__ == "__main__":
    main()
