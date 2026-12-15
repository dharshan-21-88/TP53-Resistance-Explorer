"""Tests for residue-grouped CV integrity, repeated diagnostics, ablation, and anti-leakage."""

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.diagnostics import (
    ABLATION_CONFIGS,
    POSITION_ONLY_FEATURES,
    REPEATED_SEEDS,
    SUBSTITUTION_ONLY_FEATURES,
    evaluate_seed_cv,
    get_model_factories,
)
from src.features import FEATURE_COLUMNS
from src.predictor import MODEL_PATH, load_model_metadata, predict_variant
from src.train_model import CLASS_ORDER, DATASET_PATH, build_cv_splitter, evaluate_model_cv


FORBIDDEN_LEAKAGE_COLUMNS = {
    "TransactivationClass",
    "StructureFunctionClass",
    "SA",
    "DNE_LOFclass",
    "DNEclass",
    "AGVGDClass",
    "SIFTClass",
    "Polyphen2",
    "BayesDel",
    "REVEL",
    "WAF1nWT",
    "MDM2nWT",
    "BAXnWT",
    "h1433snWT",
    "AIP1nWT",
    "GADD45nWT",
    "NOXAnWT",
    "P53R2nWT",
    "WAF1nWT_Saos2",
    "MDM2nWT_Saos2",
    "BAXnWT_Saos2",
    "h1433snWT_Saos2",
    "AIP1nWT_Saos2",
    "PUMAnWT_Saos2",
    "SubG1nWT_Saos2",
    "Oligomerisation_yeast",
    "TCGA_ICGC_GENIE_count",
    "Somatic_count",
    "Germline_count",
    "in_ishioka_dataset",
}


def test_residue_group_separation_across_all_repeated_folds():
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["TransactivationClass"]
    groups = df["position"]

    for seed in REPEATED_SEEDS:
        cv = build_cv_splitter() if seed == 42 else __import__(
            "sklearn.model_selection", fromlist=["StratifiedGroupKFold"]
        ).StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

        seen_val_positions = set()
        for train_idx, val_idx in cv.split(X, y, groups):
            train_pos = set(groups.iloc[train_idx].unique())
            val_pos = set(groups.iloc[val_idx].unique())
            assert train_pos.isdisjoint(val_pos)
            assert seen_val_positions.isdisjoint(val_pos)
            seen_val_positions.update(val_pos)

        assert seen_val_positions == set(groups.unique())


def test_ablation_feature_configurations_consistent():
    pos_set = set(POSITION_ONLY_FEATURES)
    sub_set = set(SUBSTITUTION_ONLY_FEATURES)
    full_set = set(FEATURE_COLUMNS)

    assert pos_set == {"position", "domain"}
    assert pos_set.isdisjoint(sub_set)
    assert pos_set | sub_set == full_set
    assert ABLATION_CONFIGS["A_position_only"]["features"] == POSITION_ONLY_FEATURES
    assert ABLATION_CONFIGS["B_substitution_only"]["features"] == SUBSTITUTION_ONLY_FEATURES
    assert ABLATION_CONFIGS["C_complete"]["features"] == FEATURE_COLUMNS


def test_no_target_or_assay_columns_in_model_or_ablation_features():
    assert set(FEATURE_COLUMNS).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)
    for cfg in ABLATION_CONFIGS.values():
        assert set(cfg["features"]).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)

    df = pd.read_csv(DATASET_PATH)
    assert set(df.columns).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS - {"TransactivationClass", "in_ishioka_dataset"})

    pipeline = joblib.load(MODEL_PATH)
    fitted_features = set(pipeline.feature_names_in_)
    assert fitted_features == set(FEATURE_COLUMNS)
    assert fitted_features.isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)


def test_correct_out_of_fold_prediction_counts_and_baseline():
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["TransactivationClass"]
    groups = df["position"]

    cv = build_cv_splitter()
    dummy_res = evaluate_model_cv(
        lambda: DummyClassifier(strategy="most_frequent"),
        X,
        y,
        groups,
        cv,
    )
    assert dummy_res["oof_balanced_accuracy"] == 0.25
    assert sum(row["support"] for row in dummy_res["per_class"]) == len(df)
    assert np.sum(dummy_res["confusion_matrix"]) == len(df)

    load_model_metadata.cache_clear()
    meta = load_model_metadata()
    assert meta is not None
    diag = meta["diagnostics"]
    assert diag["seeds"] == REPEATED_SEEDS
    assert diag["total_folds_evaluated"] == 15

    rf_rep = diag["repeated_cv_complete_features"]["RandomForest"]
    for seed_entry in rf_rep["per_seed"]:
        assert seed_entry["n_oof"] == len(df)
        assert int(np.sum(seed_entry["confusion_matrix"])) == len(df)
    assert diag["error_analysis_rf_pooled"]["total_oof_predictions"] == len(df) * len(REPEATED_SEEDS)


def test_reproducibility_with_same_random_seed():
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["TransactivationClass"]
    groups = df["position"]

    lr_factory = get_model_factories()["LogisticRegression"]
    res1, oof1, _ = evaluate_seed_cv(
        lr_factory, X, y, groups, feature_subset=FEATURE_COLUMNS, seed=42
    )
    res2, oof2, _ = evaluate_seed_cv(
        lr_factory, X, y, groups, feature_subset=FEATURE_COLUMNS, seed=42
    )
    assert res1 == res2
    assert list(oof1) == list(oof2)


def test_prediction_output_and_class_score_ordering():
    result = predict_variant("Y220C")
    returned_classes = [item["class"] for item in result["class_scores"]]
    assert returned_classes == CLASS_ORDER

    scores = [item["score"] for item in result["class_scores"]]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert abs(sum(scores) - 1.0) <= 0.01
    assert "not been calibrated" in result["score_note"]


def test_benchmark_experiments_leakage_audit_and_artifacts():
    import json
    from src.benchmark_experiments import (
        FEATURE_SETS,
        MERGED_DATASET_PATH,
        SUMMARY_JSON_PATH,
        audit_leakage_and_missingness,
        build_preprocessor,
    )

    df = pd.read_csv(MERGED_DATASET_PATH)
    audit = audit_leakage_and_missingness(df)
    assert audit["n_variants"] == 2308
    assert audit["n_positions"] == 391
    assert audit["zero_leakage_columns"] is True
    assert audit["nan_preserved_pre_cv"] is True

    # Ensure build_preprocessor imputes inside fold with add_indicator=False
    pre = build_preprocessor(list(FEATURE_SETS["seq_plus_4hje_f3"]["features"]))
    num_pipe = {name: trans for name, trans, _ in pre.transformers}["num"]
    assert num_pipe.named_steps["imputer"].strategy == "median"
    assert num_pipe.named_steps["imputer"].add_indicator is False

    # Verify benchmark summary JSON exists and production model stays Config C (26 features)
    assert SUMMARY_JSON_PATH.exists()
    summary = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    assert summary["seeds"] == [42, 123, 2026]
    pipeline = joblib.load(MODEL_PATH)
    assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS


def test_tuned_config_c_production_model_and_all_four_classes():
    from src.predictor import _load_pipeline

    load_model_metadata.cache_clear()
    _load_pipeline.cache_clear()

    pipeline = joblib.load(MODEL_PATH)
    clf = pipeline.named_steps["classifier"]
    assert clf.n_estimators == 500
    assert clf.max_depth == 12
    assert clf.min_samples_leaf == 3
    assert clf.max_features == 0.50
    assert clf.class_weight == "balanced"
    assert clf.random_state == 42
    assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS

    meta = load_model_metadata()
    assert meta is not None
    assert meta["model_params"]["n_estimators"] == 500
    assert meta["model_params"]["max_depth"] == 12
    assert meta["model_params"]["min_samples_leaf"] == 3
    assert meta["model_params"]["max_features"] == 0.50
    assert meta["model_params"]["class_weight"] == "balanced"
    assert meta["feature_columns"] == FEATURE_COLUMNS
    assert any("Supertrans" in lim and "precision" in lim.lower() for lim in meta["validation"]["limitations"])

    # Representative canonical variants covering all four NCI classes
    cases = [
        ("E2K", "Functional"),
        ("V147L", "Partially functional"),
        ("Y220C", "Non-functional"),
        ("E2V", "Supertrans"),
    ]
    for aa_change, expected_nci in cases:
        res1 = predict_variant(aa_change)
        res2 = predict_variant(aa_change)
        assert res1 == res2
        assert res1["nci_reference"]["observed_nci_class"] == expected_nci
        assert res1["predicted_class"] in set(CLASS_ORDER)
        assert [c["class"] for c in res1["class_scores"]] == CLASS_ORDER
        assert abs(sum(c["score"] for c in res1["class_scores"]) - 1.0) <= 0.01
        assert "Supertrans" in res1["disclaimer"]
        assert "not a clinical diagnostic tool" in res1["disclaimer"].lower()
