# Development Roadmap

This roadmap divides **TP53-Resistance-Explorer** into clear, beginner-friendly phases so every step can be understood, verified, and explained during a college project evaluation.

---

## Phase 0: Project Setup & Environment Verification *(Current Phase)*

- **Goal:** Establish a clean repository structure, dependency list, documentation, scientific guardrails, and a minimal runnable Flask entry point.
- **Deliverables:** Directory tree, `README.md`, `ROADMAP.md`, `requirements.txt`, `.gitignore`, `src/__init__.py`, and minimal `app.py`.
- **Exit Criteria:** Flask starts cleanly and serves the initial setup status endpoint without any fabricated data or dummy models.

---

## Phase 1: Dataset Inspection & Leakage-Safe Preprocessing

- **Goal:** Load `MutationView_r21.csv` and `FunctionIshiokaDownload_r21.csv` from `data/`, audit schema/missing values, filter to valid TP53 missense variants, and inspect `TransactivationClass` distribution.
- **Key Guardrails:**
  - Do not merge `Supertrans` with `Functional`.
  - Document exact filtering counts (total rows, missense rows, unique residue positions, class counts).
  - Separate non-leakage metadata (e.g., codon/residue number) from experimental measurements and third-party prediction columns.
- **Planned Files:** `src/data_loader.py`, `notebooks/01_data_exploration.ipynb`, `tests/test_data_loader.py`.

---

## Phase 2: Independent Sequence & Physicochemical Feature Engineering

- **Goal:** Compute deterministic, sequence- and chemistry-derived features purely from `(wild_type_aa, position, mutant_aa)`.
- **Planned Features:**
  - Residue position and TP53 protein domain annotation (e.g., TAD, PRD, DBD, OD, CTD)
  - Wild-type and mutant amino-acid identity (one-hot / categorical encoding inside pipeline)
  - BLOSUM62 substitution score (via Biopython)
  - Grantham distance
  - Signed and/or absolute deltas in molecular weight, hydrophobicity, polarity, side-chain volume, and charge
- **Key Guardrails:** Zero experimental assay values or external predictor scores allowed in feature columns.
- **Planned Files:** `src/features.py`, `tests/test_features.py`.

---

## Phase 3: Residue-Grouped ML Training & Evaluation

- **Goal:** Evaluate whether independently derived features predict `TransactivationClass` on **unseen residue positions**.
- **Methodology:**
  - Build scikit-learn `Pipeline` / `ColumnTransformer` objects (preventing preprocessing leakage across folds).
  - Use `StratifiedGroupKFold` with `groups=residue_position`.
  - Compare **Logistic Regression** and **Random Forest** baselines.
  - Compute macro-F1, balanced accuracy, per-class precision/recall, and confusion matrices (saved to `reports/`).
  - Save final reproducible pipeline artifacts with `joblib` to `models/`.
- **Planned Files:** `src/train.py`, `src/evaluate.py`, `tests/test_leakage_splits.py`.

---

## Phase 4: Structural Mapping Module (PDB `9BR4`)

- **Goal:** Map TP53 Y220C and secondary variants onto p53 Y220C structural coordinates (PDB `9BR4`, complexed with PC-9859) using Biopython.
- **Key Guardrails:**
  - Compute structural descriptors (e.g., residue depth/chain presence or distance to the Y220C pocket/ligand) strictly as **exploratory structural context**.
  - Explicitly note that PC-9859 is not identical to clinical rezatapopt and that structural proximity does not prove altered drug binding or clinical resistance.
- **Planned Files:** `src/structure.py`, `tests/test_structure.py`.

---

## Phase 5: Literature & Resistance Evidence Module

- **Goal:** Curate structured, citation-backed evidence summaries for TP53 Y220C secondary variants and rezatapopt (including de la Cruz et al., 2026, *Cancer Discovery*).
- **Key Guardrails:** Clearly tag each evidence item as **Established Finding**, **Preclinical/Model Observation**, **Mechanistic Hypothesis**, or **Unknown / Open Question**.
- **Planned Files:** `src/evidence.py`.

---

## Phase 6: Flask Web Application, Interactive UI & Documentation Polish

- **Goal:** Connect the backend modules to clean Flask routes and beginner-friendly HTML/CSS/JS views:
  - Variant feature & general p53 functional classifier explorer (with research-only disclaimers)
  - Model evaluation dashboard (real metrics & confusion matrices from Phase 3)
  - 3D structural viewer for PDB `9BR4` highlighting selected positions
  - Evidence explorer separating established facts from hypotheses
- **Planned Files:** Updated `app.py`, `templates/`, `static/css/`, `static/js/`.
