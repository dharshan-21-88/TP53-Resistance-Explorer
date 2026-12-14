# Evidence-Integrated TP53 Y220C Secondary Variant Analysis and Structural Visualization System

> **Research-Support Disclaimer:** This project is an educational and research-oriented machine learning and bioinformatics prototype. It is **not** a clinical diagnostic system and **not** a validated drug-resistance predictor.

---

## 1. Project Overview & Objectives

This Python/Flask web application is designed to explore **TP53 missense mutations**, with a focused evidence module on **TP53 Y220C** and secondary alterations studied in the context of resistance to the p53-Y220C reactivator **rezatapopt (PC14586)**.

Planned capabilities across upcoming development phases:

1. **Sequence & Physicochemical Feature Analysis:** Compute independently derived amino-acid substitution, positional, and physicochemical features for TP53 missense variants.
2. **NCI TP53 Functional Exploration:** Inspect experimental functional classifications (`TransactivationClass`) from the official NCI TP53 Database.
3. **Leakage-Safe Machine Learning Experiments:** Train and evaluate interpretable classifiers to test whether independently derived mutation features generalize across **previously unseen residue positions**.
4. **Structural Visualization:** Inspect mutation locations in the p53 Y220C protein structure (e.g., PDB `9BR4`, p53 Y220C in complex with PC-9859) with clear scientific context.
5. **Evidence Synthesis:** Present published findings on TP53 Y220C secondary alterations and rezatapopt resistance while explicitly separating **established experimental/clinical evidence**, **mechanistic hypotheses**, and **unknowns**.

---

## 2. Planned Machine Learning Experiment

**Research Question:**  
*"Can independently derived amino-acid sequence, physicochemical and positional features predict general TP53 functional classification when evaluated on previously unseen residue positions?"*

- **Target Variable:** `TransactivationClass` (keeping all official classes distinct; for example, `Supertrans` will **not** be silently merged with `Functional`).
- **Candidate Models:**
  - Logistic Regression (interpretable linear baseline)
  - Random Forest (non-linear tree ensemble baseline)
- **Independently Derived Input Features (Planned):**
  - Residue position and protein domain
  - Original amino acid and replacement amino acid
  - BLOSUM62 substitution score
  - Grantham distance
  - Changes in molecular weight, hydrophobicity, polarity, side-chain volume, and charge
  - *Strict anti-leakage rule:* Existing experimental assays or third-party prediction scores from the dataset will **not** be used as input features in the primary experiment.
- **Validation Strategy:**
  - Residue-grouped cross-validation using `StratifiedGroupKFold` (grouped by residue position) so variants at the same codon never appear in both training and validation folds.
  - Planned evaluation metrics: macro-F1, balanced accuracy, per-class precision and recall, and confusion matrices.

*Current status:* No datasets are loaded and no models have been trained yet.

---

## 3. Research Datasets

This project is designed for two official datasets from the **NCI TP53 Database** (r21):

- `data/MutationView_r21.csv`
- `data/FunctionIshiokaDownload_r21.csv`

These files are intentionally excluded from version control (via `.gitignore`) and must be placed manually in the `data/` directory before running preprocessing in Phase 1.

---

## 4. Scientific Accuracy & Limitations

Part of the biological motivation and evidence framing is informed by:

> de la Cruz et al. (2026), *"Acquired On-Target Alterations Drive Clinical Resistance to p53-Y220C Reactivators"*, *Cancer Discovery*, 16:677–685.

This application enforces five core scientific distinctions:

1. **General p53 function vs. drug resistance:** General loss of p53 transactivation function is **not** equivalent to drug-specific resistance to rezatapopt.
2. **Preclinical models vs. clinical proof:** A secondary mutation associated with resistance in a laboratory/preclinical model is **not** automatically proven to drive clinical resistance in patients.
3. **Hypotheses vs. established mechanisms:** Proposed changes to the Y220C drug-binding pocket remain mechanistic hypotheses unless directly demonstrated experimentally.
4. **Structural proximity vs. causation:** Proximity of a mutated residue to a ligand-binding pocket in a 3D structure does **not** by itself prove altered drug binding or resistance.
5. **PDB `9BR4` context:** Structural visualizations referencing PDB `9BR4` show p53 Y220C bound to tool/related compound **PC-9859**, which is **not** identical to clinical rezatapopt (PC14586), and structural coordinates alone do not prove a resistance mechanism.

---

## 5. Planned Modules & Project Structure

```text
TP53-Resistance-Explorer/
├── app.py                  # Flask application entry point
├── requirements.txt        # Python package dependencies
├── README.md               # Project overview, scientific scope, and setup guide
├── ROADMAP.md              # Phase-by-phase development plan
├── .gitignore              # Git exclusions for venvs, raw CSVs, models, and caches
├── data/                   # Place NCI TP53 CSV datasets (and optional PDB files) here
├── src/                    # Core Python package (preprocessing, features, ML, structure, evidence)
├── models/                 # Serialized ML models (joblib) saved in later phases
├── reports/                # Saved evaluation plots, confusion matrices, and summaries
├── templates/              # Flask HTML templates (Jinja2)
├── static/
│   ├── css/                # Stylesheets
│   ├── js/                 # Frontend scripts (UI and structural viewer integration)
│   └── images/             # Static assets / generated figures
├── tests/                  # Automated unit and data-leakage tests (pytest)
└── notebooks/              # Exploratory notebooks for data inspection and prototyping
```

---

## 6. Environment & Quick Start (Windows / Conda)

See [ROADMAP.md](ROADMAP.md) for the phased implementation plan.

This project uses a dedicated local **Conda environment** at `.conda-env` (Python 3.13, installed from the official Anaconda `defaults` channel so compiled scientific binaries such as `scikit-learn` comply with Windows Application Control policies).

### Creating the Environment (if setting up from scratch)

```powershell
C:\Users\dhars\anaconda3\Scripts\conda.exe create --prefix "C:\Code\TP53-Resistance-Explorer\.conda-env" --override-channels -c defaults -y python=3.13 flask pandas numpy scikit-learn matplotlib biopython joblib pytest
```

### Activating and Running the Application

**In Anaconda Prompt:**

```bat
conda activate C:\Code\TP53-Resistance-Explorer\.conda-env
python app.py
```

**In Windows PowerShell** (when `conda` is not yet on `PATH`):

```powershell
& "C:\Users\dhars\anaconda3\shell\condabin\conda-hook.ps1"
conda activate "C:\Code\TP53-Resistance-Explorer\.conda-env"
python app.py
```

**Or run directly without activating:**

```powershell
.\.conda-env\python.exe app.py
```

Then open `http://127.0.0.1:5000/` in your browser to verify the Flask setup status JSON response.
