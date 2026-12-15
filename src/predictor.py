"""Inference and dataset lookup utilities for the FIELDNOTES Flask app."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd

from src.features import FEATURE_COLUMNS, featurize_variant, parse_aachange

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELLED_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "tp53_functional_dataset.csv"
UNLABELLED_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "tp53_unlabelled_missense.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "tp53_rf_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

RESEARCH_PREDICTION_DISCLAIMER = (
    "Experimental research model trained on NCI TP53 yeast transactivation labels using "
    "sequence and physicochemical features only. Not a clinical diagnostic tool or a "
    "drug-resistance predictor."
)


def artifacts_ready() -> Dict[str, bool]:
    """Return whether processed datasets and trained model artifacts exist on disk."""
    return {
        "datasets_loaded": LABELLED_DATASET_PATH.exists(),
        "models_trained": MODEL_PATH.exists() and METADATA_PATH.exists(),
    }


@lru_cache(maxsize=1)
def load_model_metadata() -> Optional[Dict[str, object]]:
    """Load saved model metadata JSON if available."""
    if not METADATA_PATH.exists():
        return None
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_pipeline():
    """Load the serialized scikit-learn Random Forest pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python src/train_model.py` first."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _load_corpus_dataframe() -> pd.DataFrame:
    """Load combined audited canonical missense corpus for lookup and exploration."""
    frames = []
    if LABELLED_DATASET_PATH.exists():
        df_lab = pd.read_csv(LABELLED_DATASET_PATH)
        df_lab["corpus_status"] = "Labelled (MutationView)"
        frames.append(df_lab)
    if UNLABELLED_DATASET_PATH.exists():
        df_unlab = pd.read_csv(UNLABELLED_DATASET_PATH)
        df_unlab["TransactivationClass"] = None
        df_unlab["corpus_status"] = "Unlabelled"
        frames.append(df_unlab)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(by=["position", "wt_aa", "mut_aa"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def _load_corpus_index() -> Dict[str, Dict[str, object]]:
    """Map AAchange -> audited NCI metadata for fast exact variant lookup."""
    df = _load_corpus_dataframe()
    if df.empty:
        return {}
    index: Dict[str, Dict[str, object]] = {}
    for row in df.to_dict(orient="records"):
        aa = str(row["AAchange"])
        nci_label = row.get("TransactivationClass")
        index[aa] = {
            "observed_nci_class": None if pd.isna(nci_label) else str(nci_label),
            "in_ishioka_dataset": bool(row.get("in_ishioka_dataset", False)),
            "corpus_status": str(row.get("corpus_status", "")),
        }
    return index


def predict_variant(aa_change: object) -> Dict[str, object]:
    """Validate a TP53 missense mutation, engineer features, and predict functional class."""
    features = featurize_variant(aa_change)
    canonical_aa = str(features["AAchange"])

    pipeline = _load_pipeline()
    metadata = load_model_metadata() or {}
    class_order: List[str] = metadata.get("dataset", {}).get(
        "class_order", list(pipeline.classes_)
    )

    input_df = pd.DataFrame([{col: features[col] for col in FEATURE_COLUMNS}])
    predicted_class = str(pipeline.predict(input_df)[0])
    proba_arr = pipeline.predict_proba(input_df)[0]
    proba_map = {str(cls): float(p) for cls, p in zip(pipeline.classes_, proba_arr)}

    class_scores = [
        {
            "class": cls,
            "score": round(proba_map.get(cls, 0.0), 4),
            "percent": round(proba_map.get(cls, 0.0) * 100.0, 1),
        }
        for cls in class_order
    ]

    corpus_info = _load_corpus_index().get(
        canonical_aa,
        {
            "observed_nci_class": None,
            "in_ishioka_dataset": False,
            "corpus_status": "Not present in audited NCI r21 missense corpus",
        },
    )

    return {
        "input_aa_change": canonical_aa,
        "parsed": {
            "wt_aa": features["wt_aa"],
            "position": features["position"],
            "mut_aa": features["mut_aa"],
            "domain": features["domain"],
        },
        "features": features,
        "predicted_class": predicted_class,
        "predicted_score": round(proba_map.get(predicted_class, 0.0), 4),
        "class_scores": class_scores,
        "score_note": (
            "Model output scores come from uncalibrated Random Forest predict_proba "
            "(ensemble class-vote proportions). They have not been calibrated and are "
            "not probabilities of biological function or clinical confidence."
        ),
        "nci_reference": corpus_info,
        "model_name": metadata.get("model_name", "RandomForestClassifier"),
        "disclaimer": RESEARCH_PREDICTION_DISCLAIMER,
    }


def search_mutations(
    query: str = "",
    domain: str = "",
    label_filter: str = "all",
    limit: int = 40,
) -> Dict[str, object]:
    """Filter audited canonical missense variants and compute features if a novel valid AAchange is queried."""
    df = _load_corpus_dataframe()
    query_clean = query.strip().upper()
    domain_clean = domain.strip()
    label_clean = label_filter.strip()

    filtered = df
    if not filtered.empty:
        if query_clean:
            if query_clean.isdigit():
                pos_val = int(query_clean)
                filtered = filtered[filtered["position"] == pos_val]
            else:
                filtered = filtered[
                    filtered["AAchange"].str.contains(query_clean, na=False, regex=False)
                ]
        if domain_clean:
            filtered = filtered[filtered["domain"] == domain_clean]
        if label_clean == "labelled":
            filtered = filtered[filtered["TransactivationClass"].notna()]
        elif label_clean == "unlabelled":
            filtered = filtered[filtered["TransactivationClass"].isna()]
        elif label_clean in {"Functional", "Partially functional", "Non-functional", "Supertrans"}:
            filtered = filtered[filtered["TransactivationClass"] == label_clean]

    total_matches = int(len(filtered))
    records = []
    if total_matches > 0:
        for row in filtered.head(limit).to_dict(orient="records"):
            nci_val = row.get("TransactivationClass")
            row["TransactivationClass"] = None if pd.isna(nci_val) else str(nci_val)
            records.append(row)

    # Also compute live features if query_clean is a single valid canonical missense variant
    parsed_query_features = None
    query_error = None
    if query_clean and not query_clean.isdigit():
        try:
            parse_aachange(query_clean)
            parsed_query_features = featurize_variant(query_clean)
        except ValueError as exc:
            # Only surface syntax errors when user clearly entered a specific variant-like token
            if total_matches == 0:
                query_error = str(exc)

    return {
        "total_corpus_variants": int(len(df)),
        "total_matches": total_matches,
        "shown_count": len(records),
        "records": records,
        "parsed_query_features": parsed_query_features,
        "query_error": query_error,
    }
