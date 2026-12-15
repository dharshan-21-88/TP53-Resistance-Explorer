"""Dataset preprocessing script for TP53 missense functional classification.

Reads:
- data/MutationView_r21.csv
- data/FunctionIshiokaDownload_r21.csv

Outputs:
- data/processed/tp53_functional_dataset.csv
- data/processed/tp53_unlabelled_missense.csv
- reports/preprocessing_audit.md

Does not modify either original CSV file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

# Allow running directly as `python src/prepare_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import FEATURE_COLUMNS, featurize_variants, parse_aachange  # noqa: E402

RAW_MUTATION_VIEW = PROJECT_ROOT / "data" / "MutationView_r21.csv"
RAW_ISHIOKA = PROJECT_ROOT / "data" / "FunctionIshiokaDownload_r21.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT_LABELLED = PROCESSED_DIR / "tp53_functional_dataset.csv"
OUT_UNLABELLED = PROCESSED_DIR / "tp53_unlabelled_missense.csv"
OUT_AUDIT = PROJECT_ROOT / "reports" / "preprocessing_audit.md"

LABEL_NORMALIZATION: Dict[str, str] = {
    "functional": "Functional",
    "partially functional": "Partially functional",
    "non-functional": "Non-functional",
    "supertrans": "Supertrans",
}

CLASS_ORDER = [
    "Functional",
    "Partially functional",
    "Non-functional",
    "Supertrans",
]


def is_canonical_missense(val: object) -> bool:
    """Return True if val is a valid single-residue canonical missense AAchange."""
    try:
        parse_aachange(val)
        return True
    except ValueError:
        return False


def main() -> None:
    if not RAW_MUTATION_VIEW.exists():
        raise FileNotFoundError(f"Missing required input file: {RAW_MUTATION_VIEW}")
    if not RAW_ISHIOKA.exists():
        raise FileNotFoundError(f"Missing required input file: {RAW_ISHIOKA}")

    mv = pd.read_csv(RAW_MUTATION_VIEW, encoding="utf-8-sig", low_memory=False)
    fi = pd.read_csv(RAW_ISHIOKA, encoding="utf-8-sig", low_memory=False)

    mv_raw_rows = len(mv)
    fi_raw_rows = len(fi)

    # 1. Select canonical single-amino-acid missense variants from MutationView
    mv_valid_mask = mv["AAchange"].map(is_canonical_missense)
    mv_missense = mv[mv_valid_mask].copy()
    mv_missense["AAchange"] = mv_missense["AAchange"].astype(str).str.strip().str.upper()

    mv_excluded_non_missense = mv_raw_rows - len(mv_missense)

    # 2. Check label consistency across duplicate AAchange rows before deduplicating
    labeled_rows = mv_missense[mv_missense["TransactivationClass"].notna()].copy()
    labeled_rows["TransactivationClass"] = (
        labeled_rows["TransactivationClass"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(LABEL_NORMALIZATION)
    )
    if labeled_rows["TransactivationClass"].isna().any():
        bad = labeled_rows[labeled_rows["TransactivationClass"].isna()]["TransactivationClass"].unique()
        raise ValueError(f"Unexpected TransactivationClass values encountered: {bad}")

    conflicts = labeled_rows.groupby("AAchange")["TransactivationClass"].nunique()
    conflicting_aa = conflicts[conflicts > 1]
    if len(conflicting_aa) > 0:
        raise ValueError(
            f"Conflicting TransactivationClass labels for AAchange: {conflicting_aa.index.tolist()}"
        )

    # Deduplicate canonical missense variants by AAchange
    # Keep deterministic sort order by parsed position and AAchange
    mv_missense_dedup = (
        mv_missense.sort_values(by=["AAchange", "MUT_ID"])
        .drop_duplicates(subset=["AAchange"], keep="first")
        .copy()
    )
    mv_missense_dedup["TransactivationClass"] = (
        mv_missense_dedup["TransactivationClass"]
        .where(mv_missense_dedup["TransactivationClass"].notna(), None)
    )
    mv_missense_dedup["TransactivationClass"] = mv_missense_dedup["TransactivationClass"].map(
        lambda x: LABEL_NORMALIZATION.get(str(x).strip().lower()) if pd.notna(x) else None
    )

    # 3. Validate FunctionIshiokaDownload_r21.csv and check join consistency
    fi_valid_mask = fi["AAchange"].map(is_canonical_missense)
    if not fi_valid_mask.all():
        raise ValueError("FunctionIshiokaDownload_r21.csv contains non-canonical AAchange entries.")
    fi["AAchange"] = fi["AAchange"].astype(str).str.strip().str.upper()
    if fi["AAchange"].duplicated().any():
        raise ValueError("FunctionIshiokaDownload_r21.csv contains duplicate AAchange rows.")

    # Check consistency between parsed position and Ishioka Codon_Number, and shared assay cols
    fi_lookup = fi.set_index("AAchange")
    shared_assay_cols = [
        "WAF1nWT",
        "MDM2nWT",
        "BAXnWT",
        "h1433snWT",
        "AIP1nWT",
        "GADD45nWT",
        "NOXAnWT",
        "P53R2nWT",
    ]
    joined_check = mv_missense_dedup.merge(
        fi[["AAchange", "Codon_Number"] + shared_assay_cols],
        on="AAchange",
        how="left",
        suffixes=("_mv", "_fi"),
    )
    matched_fi = joined_check[joined_check["Codon_Number"].notna()].copy()
    matched_fi["parsed_pos"] = matched_fi["AAchange"].map(lambda s: parse_aachange(s)[1])

    codon_pos_mismatches = int((matched_fi["parsed_pos"] != matched_fi["Codon_Number"]).sum())
    assay_mismatches = 0
    for col in shared_assay_cols:
        c_mv, c_fi = f"{col}_mv", f"{col}_fi"
        both = matched_fi[matched_fi[c_mv].notna() & matched_fi[c_fi].notna()]
        assay_mismatches += int((both[c_mv].astype(float) != both[c_fi].astype(float)).sum())

    if codon_pos_mismatches != 0 or assay_mismatches != 0:
        raise ValueError(
            f"Join consistency failure: codon_pos_mismatches={codon_pos_mismatches}, "
            f"assay_mismatches={assay_mismatches}"
        )

    # Record whether each unique missense variant is present in FunctionIshioka
    mv_missense_dedup["in_ishioka_dataset"] = mv_missense_dedup["AAchange"].isin(fi_lookup.index)

    # 4. Separate labelled vs unlabelled canonical missense variants
    labelled_df = mv_missense_dedup[mv_missense_dedup["TransactivationClass"].notna()].copy()
    unlabelled_df = mv_missense_dedup[mv_missense_dedup["TransactivationClass"].isna()].copy()

    # 5. Compute strictly independent sequence & physicochemical features
    labelled_features = featurize_variants(labelled_df["AAchange"])
    labelled_features["TransactivationClass"] = labelled_df["TransactivationClass"].values
    labelled_features["in_ishioka_dataset"] = labelled_df["in_ishioka_dataset"].values
    labelled_features = labelled_features.sort_values(
        by=["position", "wt_aa", "mut_aa"]
    ).reset_index(drop=True)

    unlabelled_features = featurize_variants(unlabelled_df["AAchange"])
    unlabelled_features["in_ishioka_dataset"] = unlabelled_df["in_ishioka_dataset"].values
    unlabelled_features = unlabelled_features.sort_values(
        by=["position", "wt_aa", "mut_aa"]
    ).reset_index(drop=True)

    # Verify zero target-leaking columns exist in processed feature dataset
    allowed_cols = set(["AAchange", "TransactivationClass", "in_ishioka_dataset"] + FEATURE_COLUMNS)
    if set(labelled_features.columns) != allowed_cols:
        raise AssertionError("Unexpected columns detected in processed ML dataset.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    labelled_features.to_csv(OUT_LABELLED, index=False)
    unlabelled_features.to_csv(OUT_UNLABELLED, index=False)

    # 6. Write concise preprocessing audit report
    class_counts = labelled_features["TransactivationClass"].value_counts().to_dict()
    pos_counts = (
        labelled_features.groupby("TransactivationClass")["position"].nunique().to_dict()
    )

    lines = [
        "# Preprocessing Audit Report",
        "",
        "Generated automatically by `src/prepare_dataset.py` without modifying original CSV files.",
        "",
        "## 1. Record Filtering & Deduplication Summary",
        "",
        "| Stage | Count | Notes |",
        "| --- | ---: | --- |",
        f"| Raw `MutationView_r21.csv` rows | {mv_raw_rows:,} | Original download untouched |",
        f"| Excluded non-canonical / non-missense rows | {mv_excluded_non_missense:,} | Missing `AAchange`, frameshifts, indels, synonymous, 688 nonsense `X` rows, etc. |",
        f"| Retained canonical single-AA missense rows | {len(mv_missense):,} | Strict 20 canonical AAs, `WT != MUT`, position 1–393 |",
        f"| Deduplicated unique canonical missense variants (`AAchange`) | {len(mv_missense_dedup):,} | Zero `TransactivationClass` conflicts across duplicates |",
        f"| **Labelled ML dataset (`tp53_functional_dataset.csv`)** | **{len(labelled_features):,}** | Across **{labelled_features['position'].nunique()}** unique residue positions |",
        f"| Unlabelled canonical missense (`tp53_unlabelled_missense.csv`) | {len(unlabelled_features):,} | Kept strictly separate (includes 6 codon-72 variants in Ishioka) |",
        "",
        "## 2. Dataset Join Consistency (`FunctionIshiokaDownload_r21.csv`)",
        "",
        f"- `FunctionIshiokaDownload_r21.csv` rows: **{fi_raw_rows:,}** (100% canonical missense, 0 duplicates).",
        f"- Matched in labelled ML dataset: **{int(labelled_features['in_ishioka_dataset'].sum()):,}**.",
        f"- Matched in unlabelled missense set: **{int(unlabelled_features['in_ishioka_dataset'].sum()):,}** (codon 72 substitutions).",
        f"- Parsed residue position vs `Codon_Number` mismatches: **{codon_pos_mismatches}**.",
        f"- Shared yeast promoter assay value mismatches: **{assay_mismatches}**.",
        "",
        "## 3. Preserved `TransactivationClass` Distribution",
        "",
        "| Class | Variants | Share | Unique Residue Positions |",
        "| --- | ---: | ---: | ---: |",
    ]
    total_lab = len(labelled_features)
    for cls in CLASS_ORDER:
        cnt = int(class_counts.get(cls, 0))
        pct = (cnt / total_lab * 100.0) if total_lab else 0.0
        npos = int(pos_counts.get(cls, 0))
        lines.append(f"| {cls} | {cnt:,} | {pct:.2f}% | {npos:,} |")

    lines.extend(
        [
            "",
            "## 4. Anti-Leakage Verification",
            "",
            "- Retained input feature columns only: `" + "`, `".join(FEATURE_COLUMNS) + "`.",
            "- Excluded all experimental yeast/Saos2 transactivation columns (`WAF1nWT`..`SubG1nWT_Saos2`), `SA`, `StructureFunctionClass`, `DNE*`, third-party predictors (`REVEL`, `BayesDel`, `SIFTClass`, `Polyphen2`, `AGVGDClass`), and cohort/clinical counts.",
            "- Residue positions are parsed directly from `AAchange` (avoiding the 47 codon-boundary `delins` shifts in raw `MutationView.Codon_number`).",
        ]
    )

    OUT_AUDIT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_LABELLED} ({len(labelled_features)} rows)")
    print(f"Wrote {OUT_UNLABELLED} ({len(unlabelled_features)} rows)")
    print(f"Wrote {OUT_AUDIT}")


if __name__ == "__main__":
    main()
