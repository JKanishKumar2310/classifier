# Project Brief

## Goal
Classify chemical structures (SMILES) as siderophore-like or non-siderophore compounds, and support siderophore discovery from natural-product libraries.

## Core Scope
- Deterministic RDKit standardization of SMILES.
- Feature set: ECFP4 (2,048) + MACCS (167) + Chelation2D (18) = 2,233 features.
- Models: LogisticRegression, RandomForest, XGBoost, and calibrated XGBoost.
- Guarded prediction: OOD abstain when max Tanimoto to positive training set is below 0.35.
- Fe(III) motif and donor-atom annotation plus structural analog retrieval.

## Data Sources
- SIDERITE 2023 and SIDERITE 2025 siderophore records.
- COCONUT natural product background pool.
- MIBiG 4.0 and NPBDetect hard negatives.

## Main Deliverables
- Production model bundle: `models/siderophore_models.joblib`.
- Benchmark report: `docs/RESULTS.md`.
- Prediction CLI: `src/predict.py`.
- Novel candidate shortlist and validation results under `results/` and `archive/`.

## Scope Limit
Metrics measure ligand-motif and physicochemical classification from SMILES. They do not prove biological siderophore function.
