"""Automated tests for 4HJE structural feature extraction, mapping, and evaluation integrity."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src.features import FEATURE_COLUMNS
from src.predictor import MODEL_PATH
from src.structural_features import (
    ALL_STRUCTURAL_COLUMNS,
    DEFAULT_CIF_PATH,
    OUT_MERGED_CSV,
    OUT_STRUCT_CSV,
    PRIMARY_STRUCTURAL_COLUMNS,
    extract_4hje_structural_features,
    load_canonical_tp53_sequence,
    map_mmcif_chain_to_uniprot,
)
from src.train_model import DATASET_PATH


def test_canonical_residue_mapping_and_wt_validation():
    canonical_seq = load_canonical_tp53_sequence()
    assert len(canonical_seq) == 393
    assert canonical_seq[220] == "Y"
    assert canonical_seq[147] == "V"

    pos_map = map_mmcif_chain_to_uniprot(DEFAULT_CIF_PATH, "A", canonical_seq)
    assert len(pos_map) == 200
    assert min(pos_map) == 92
    assert max(pos_map) == 291
    for pos, (_, aa) in pos_map.items():
        assert aa == canonical_seq[pos]

    # Mutating canonical reference must trigger validation error
    corrupted_seq = dict(canonical_seq)
    corrupted_seq[220] = "C"
    with pytest.raises(ValueError, match="WT sequence mismatch"):
        map_mmcif_chain_to_uniprot(DEFAULT_CIF_PATH, "A", corrupted_seq)


def test_missing_structural_values_are_nan_not_zero():
    df = pd.read_csv(OUT_STRUCT_CSV)
    assert len(df) == 393
    mapped = df[df["has_dbd_structure"] == 1]
    unmapped = df[df["has_dbd_structure"] == 0]
    assert len(mapped) == 200
    assert len(unmapped) == 193

    for col in PRIMARY_STRUCTURAL_COLUMNS + ["rsa_dna_bound_chain_a"]:
        assert mapped[col].notna().all()
        assert unmapped[col].isna().all()


def test_rsa_and_contact_count_validity():
    df = pd.read_csv(OUT_STRUCT_CSV)
    mapped = df[df["has_dbd_structure"] == 1]

    assert ((mapped["rsa_isolated_chain_a"] >= 0.0) & (mapped["rsa_isolated_chain_a"] <= 1.0)).all()
    assert ((mapped["rsa_dna_bound_chain_a"] >= 0.0) & (mapped["rsa_dna_bound_chain_a"] <= 1.0)).all()
    assert (mapped["protein_contact_count_5a"] >= 0).all()
    assert (mapped["protein_dna_contact_count_5a"] >= 0).all()
    assert (mapped["dist_to_dna"] > 0).all()
    assert (mapped["dist_to_zn"] > 0).all()

    # R248 contacts DNA directly; C176 coordinates Zn2+
    r248 = mapped[mapped["position"] == 248].iloc[0]
    assert r248["protein_dna_contact_count_5a"] > 0
    assert r248["rsa_dna_bound_chain_a"] < r248["rsa_isolated_chain_a"]

    c176 = mapped[mapped["position"] == 176].iloc[0]
    assert c176["dist_to_zn"] < 3.0


def test_deterministic_structural_extraction():
    df1 = extract_4hje_structural_features()
    df2 = extract_4hje_structural_features()
    pd.testing.assert_frame_equal(df1, df2)


def test_merged_dataset_no_residue_overlap_and_no_leakage():
    orig_df = pd.read_csv(DATASET_PATH)
    merged_df = pd.read_csv(OUT_MERGED_CSV)

    # Original functional dataset must remain untouched (29 cols)
    assert orig_df.shape == (2308, 29)
    assert len(merged_df) == len(orig_df)
    for col in ALL_STRUCTURAL_COLUMNS:
        assert col in merged_df.columns

    forbidden = {
        "StructureFunctionClass",
        "SA",
        "REVEL",
        "BayesDel",
        "SIFTClass",
        "Polyphen2",
        "WAF1nWT",
    }
    assert set(ALL_STRUCTURAL_COLUMNS).isdisjoint(forbidden)
    assert set(merged_df.columns).isdisjoint(forbidden)

    y = merged_df["TransactivationClass"]
    groups = merged_df["position"]
    for seed in [42, 123, 2026]:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, va in cv.split(merged_df[FEATURE_COLUMNS], y, groups):
            assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[va]))


def test_training_and_inference_feature_columns_consistent():
    pipeline = joblib.load(MODEL_PATH)
    assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS
    # Structural columns are strictly isolated from the unchanged Config C production model
    assert set(ALL_STRUCTURAL_COLUMNS).isdisjoint(set(pipeline.feature_names_in_))
