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
    "sequence and physicochemical features only. Minority Supertrans predictions have low "
    "precision (~0.18) with frequent false positives. Not a clinical diagnostic tool or a "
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


AMINO_ACID_NAMES: Dict[str, str] = {
    "A": "Alanine",
    "C": "Cysteine",
    "D": "Aspartic acid",
    "E": "Glutamic acid",
    "F": "Phenylalanine",
    "G": "Glycine",
    "H": "Histidine",
    "I": "Isoleucine",
    "K": "Lysine",
    "L": "Leucine",
    "M": "Methionine",
    "N": "Asparagine",
    "P": "Proline",
    "Q": "Glutamine",
    "R": "Arginine",
    "S": "Serine",
    "T": "Threonine",
    "V": "Valine",
    "W": "Tryptophan",
    "Y": "Tyrosine",
}

DOMAIN_PLAIN_DESCRIPTIONS: Dict[str, str] = {
    "TAD": "Transactivation domain (TAD, residues 1–61) — activates target gene transcription",
    "PRD": "Proline-rich domain (PRD, residues 62–93) — regulatory and protein-interaction region",
    "DBD": "DNA-binding domain (DBD, residues 94–292) — core folded domain that recognizes target DNA",
    "NLS_Linker": "Nuclear localization linker region (residues 293–324)",
    "OD": "Oligomerization domain (OD, residues 325–356) — helps p53 assemble into active tetramers",
    "Linker": "C-terminal linker region (residues 357–363)",
    "CTD": "C-terminal regulatory domain (CTD, residues 364–393) — modulates DNA binding and stability",
}

ASSAY_CLASS_EXPLANATIONS: Dict[str, str] = {
    "Functional": (
        "Experimental yeast assay observation: keeps normal wild-type gene-activation "
        "activity in the NCI r21 dataset (not a measurement of drug resistance)."
    ),
    "Partially functional": (
        "Experimental yeast assay observation: shows reduced or partial gene-activation "
        "activity compared with wild-type p53."
    ),
    "Non-functional": (
        "Experimental yeast assay observation: loses normal p53 gene-activation "
        "activity in the NCI r21 dataset (distinct from drug-specific resistance)."
    ),
    "Supertrans": (
        "Experimental yeast assay observation: exhibits higher-than-wild-type "
        "reporter activity in NCI yeast transactivation assays."
    ),
}


def describe_substitution_plain(features: Dict[str, object]) -> str:
    """Build a beginner-friendly plain-language summary from audited substitution features."""
    wt = str(features["wt_aa"])
    mut = str(features["mut_aa"])
    pos = int(features["position"])
    domain = str(features["domain"])
    wt_name = AMINO_ACID_NAMES.get(wt, wt)
    mut_name = AMINO_ACID_NAMES.get(mut, mut)
    domain_desc = DOMAIN_PLAIN_DESCRIPTIONS.get(domain, domain)

    delta_mw = float(features["delta_mw"])
    delta_hydro = float(features["delta_hydrophobicity"])
    delta_charge = float(features["delta_charge"])

    shifts = []
    if delta_mw <= -15:
        shifts.append("much smaller side chain")
    elif delta_mw >= 15:
        shifts.append("larger side chain")
    else:
        shifts.append("similar molecular weight")

    if delta_hydro >= 1.5:
        shifts.append("more water-repelling (hydrophobic)")
    elif delta_hydro <= -1.5:
        shifts.append("more water-attracting (hydrophilic)")

    if delta_charge != 0:
        sign = "more positive" if delta_charge > 0 else "more negative"
        shifts.append(f"{sign} electrical charge")

    shift_text = ", ".join(shifts)
    return (
        f"Replaces wild-type {wt_name} ({wt}) with {mut_name} ({mut}) at residue {pos}, "
        f"located in the {domain_desc}. Biochemically, the replacement has a {shift_text}."
    )


def get_mutation_detail(aa_change: object) -> Dict[str, object]:
    """Return parsed metadata, engineered descriptors, and NCI corpus label status for one variant."""
    features = featurize_variant(aa_change)
    canonical_aa = str(features["AAchange"])
    corpus_info = _load_corpus_index().get(canonical_aa)
    if corpus_info is None:
        in_corpus = False
        is_labelled = False
        observed_nci_class = None
        in_ishioka = False
        corpus_status = "Not present in audited NCI r21 missense corpus"
    else:
        in_corpus = True
        observed_nci_class = corpus_info.get("observed_nci_class")
        is_labelled = observed_nci_class is not None
        in_ishioka = bool(corpus_info.get("in_ishioka_dataset", False))
        corpus_status = (
            "Labelled (NCI MutationView r21)"
            if is_labelled
            else "Unlabelled (NCI MutationView r21)"
        )

    assay_explanation = (
        ASSAY_CLASS_EXPLANATIONS.get(str(observed_nci_class), "")
        if observed_nci_class is not None
        else (
            "No experimental NCI transactivation label is recorded for this variant; "
            "its lab functional status is unmeasured in the training dataset."
        )
    )

    return {
        "AAchange": canonical_aa,
        "features": features,
        "in_corpus": in_corpus,
        "is_labelled": is_labelled,
        "observed_nci_class": observed_nci_class,
        "in_ishioka_dataset": in_ishioka,
        "corpus_status": corpus_status,
        "wt_name": AMINO_ACID_NAMES.get(str(features["wt_aa"]), str(features["wt_aa"])),
        "mut_name": AMINO_ACID_NAMES.get(str(features["mut_aa"]), str(features["mut_aa"])),
        "domain_plain": DOMAIN_PLAIN_DESCRIPTIONS.get(
            str(features["domain"]), str(features["domain"])
        ),
        "substitution_summary": describe_substitution_plain(features),
        "assay_explanation": assay_explanation,
    }


def search_mutations(
    query: str = "",
    domain: str = "",
    label_filter: str = "all",
    limit: int = 25,
    page: int = 1,
) -> Dict[str, object]:
    """Filter audited canonical missense variants with pagination and single-variant feature computation."""
    df = _load_corpus_dataframe()
    query_clean = query.strip().upper()
    domain_clean = domain.strip()
    label_clean = label_filter.strip()
    per_page = max(1, int(limit))

    parsed_query_features = None
    query_error = None
    filtered = df

    if not filtered.empty:
        if query_clean:
            if query_clean.isdigit():
                pos_val = int(query_clean)
                if 1 <= pos_val <= 393:
                    filtered = filtered[filtered["position"] == pos_val]
                else:
                    filtered = filtered.iloc[0:0]
                    query_error = (
                        f"Residue position {pos_val} is outside canonical human TP53 (1–393)."
                    )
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
    total_pages = (total_matches + per_page - 1) // per_page if total_matches > 0 else 1
    current_page = max(1, min(int(page), total_pages))
    offset = (current_page - 1) * per_page

    records = []
    if total_matches > 0:
        page_df = filtered.iloc[offset : offset + per_page]
        for row in page_df.to_dict(orient="records"):
            nci_val = row.get("TransactivationClass")
            is_labelled = not pd.isna(nci_val)
            row["TransactivationClass"] = str(nci_val) if is_labelled else None
            row["is_labelled"] = is_labelled
            row["in_ishioka_dataset"] = bool(row.get("in_ishioka_dataset", False))
            records.append(row)

    # Compute live descriptors if query_clean is a single canonical missense variant
    if query_clean and not query_clean.isdigit() and query_error is None:
        try:
            parse_aachange(query_clean)
            parsed_query_features = featurize_variant(query_clean)
        except ValueError as exc:
            if total_matches == 0:
                query_error = str(exc)

    return {
        "total_corpus_variants": int(len(df)),
        "total_matches": total_matches,
        "shown_count": len(records),
        "page": current_page,
        "per_page": per_page,
        "total_pages": total_pages,
        "has_prev": current_page > 1,
        "has_next": current_page < total_pages,
        "start_index": offset + 1 if total_matches > 0 else 0,
        "end_index": offset + len(records) if total_matches > 0 else 0,
        "records": records,
        "parsed_query_features": parsed_query_features,
        "query_error": query_error,
    }
