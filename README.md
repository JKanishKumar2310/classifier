# Siderophore vs. Non-Siderophore SMILES Classifier

A machine learning pipeline for classifying chemical structures (SMILES) as **siderophore-like** vs. **non-siderophore** compounds using **ECFP4 + MACCS + Chelation2D** features, deterministic RDKit standardization, positive-only applicability-domain (OOD) abstention, Fe(III) donor-atom/motif annotation, and structural analog retrieval.

For all accuracy numbers, calibration results, ablations, and per-compound summaries, see **[docs/RESULTS.md](docs/RESULTS.md)**.

---

## What Is Included

- `src/` — data preparation, training, prediction, and analog retrieval scripts.
- `models/` — trained v2 model bundle (`siderophore_models.joblib`) and reference fingerprints.
- `data/raw/` — raw SIDERITE, COCONUT, and ligand source files.
- `data/processed/` — processed train, validation, and benchmark CSV files.
- `data/mibig/` — MIBiG 4.0 and NPBDetect reference files.
- `results/benchmarks/` — benchmark metric tables.
- `results/predictions/` — per-compound prediction tables.
- `results/candidates/` — ranked novel candidate tables.
- `results/figures/` — result plots.
- `docs/` — `RESULTS.md`, `LIMITATIONS.md`, and the project report.
- `scripts/` — helper shell scripts such as `test_2025_smiles.sh`.
- `requirements.txt` — exact package versions used for training and testing.
- `tests/` — automated tests for data, standardization, prediction, and training.
- `archive/` — earlier genomic, screening, and candidate-discovery work.
- `README.md` — this guide.

---

## Environment Setup

Python **3.14.4** was used. To recreate the environment on a new machine:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

A ready `.venv` is included in this folder, so this step is only needed after moving the project to a new machine.

---

## Directory Structure

```text
./
├── .venv/                              # Python virtual environment (rdkit, scikit-learn, xgboost, joblib)
├── data/
│   ├── raw/                            # Raw source files (do not edit)
│   │   ├── Sid_tmap20230306.csv            # Raw SIDERITE 2023 SMILES
│   │   ├── Sider_database_web20230605.xlsx # SIDERITE 2023 metadata table
│   │   ├── COCONUT_r.txt                   # COCONUT natural products background pool
│   │   ├── Ligand01.txt / Ligand02.txt / Ligand_N0.txt # SIDERITE inclusion/exclusion ligand SMILES
│   │   └── siderite_2025/                  # SIDERITE 2025 release files
│   ├── mibig/                          # MIBiG 4.0 / NPBDetect reference files
│   └── processed/
│       ├── siderite_2025_v2_train.csv          # v2 production training set (4,048 rows: 991 pos / 3,057 neg)
│       ├── siderite_2025_full_matched.csv      # 2025 property-matched set (1,982 rows)
│       ├── siderite_2025_temporal_test.csv     # Temporal 2025 holdout (742 rows: 371 pos / 371 neg)
│       ├── siderite_vs_coconut_matched.csv     # 2023 1:1 property-matched set (1,250 rows)
│       ├── siderite_vs_coconut_random.csv      # 2023 1:1 random set (1,250 rows)
│       ├── mibig_hard_benchmark.csv            # MIBiG 4.0 hard negatives & unseen siderophores (2,215 rows)
│       ├── external_siderophores.csv           # Unseen external chelators/siderophores
│       └── imbalanced_screen_1_50.csv          # 1:50 imbalanced screening benchmark
├── models/
│   ├── siderophore_models.joblib       # Production v2 bundle (LR, RF, XGBoost, XGBoost_Calibrated)
│   ├── train_reference.npz             # Training ECFP4 fingerprints, InChIKey[:14], and labels
│   └── mibig_reference.npz             # Cached MIBiG 4.0 ECFP4 fingerprints for analog retrieval
├── src/
│   ├── prepare_data.py                 # 2023 SIDERITE vs. COCONUT standardization & matching
│   ├── prepare_temporal_2025.py        # 2025 temporal holdout & full matched dataset builder
│   ├── prepare_mibig_hard.py           # MIBiG 4.0 hard-negative benchmark builder
│   ├── train.py                        # Clean CLI trainer (pos/neg or combined CSV -> models/)
│   ├── train_v2.py                     # v2 HardNeg + Chelation2D benchmark & production trainer
│   ├── train_final.py                  # Wrapper delegating to train_v2.main()
│   ├── train_eval.py                   # 5-fold Butina & Murcko scaffold CV benchmark
│   ├── predict.py                      # Guarded inference CLI & Chelation2D feature helper
│   └── retrieve_analogs.py             # Top-k SIDERITE 2025 + MIBiG 4.0 ECFP4 analog retriever
├── results/
│   ├── benchmarks/                     # Benchmark metric tables
│   ├── predictions/                    # Per-compound prediction tables
│   ├── candidates/                     # Ranked novel candidate tables
│   └── figures/                        # Plots
├── docs/
│   ├── RESULTS.md                      # Complete accuracy and validation report
│   ├── LIMITATIONS.md                  # Scope and limitation notes
│   └── Siderophore_Project_Report.docx # Project report
├── scripts/
│   └── test_2025_smiles.sh             # Run saved model on every SMILES in a CSV
├── tests/
│   └── test_pipeline.py                # Unit & end-to-end tests
├── archive/                            # Archived exploratory, genomic, screening, and v1 artifacts
├── README.md
└── requirements.txt
```

---

## Workflow

Run all commands from the project root with `.venv/bin/python`:

1. **Build processed datasets (optional, files are already present):**
   ```bash
   .venv/bin/python src/prepare_data.py
   .venv/bin/python src/prepare_temporal_2025.py
   .venv/bin/python src/prepare_mibig_hard.py
   ```
2. **Train or retrain the production model:**
   ```bash
   .venv/bin/python src/train.py
   ```
3. **Predict one SMILES or a CSV:**
   ```bash
   .venv/bin/python src/predict.py --smiles "CC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCN"
   .venv/bin/python src/predict.py --input-csv data/processed/external_siderophores.csv --output-csv results/predictions/external_predictions.csv
   ```
4. **Retrieve similar known compounds:**
   ```bash
   .venv/bin/python src/retrieve_analogs.py --smiles "CC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCN" --top-k 5
   ```
5. **Run tests:**
   ```bash
   .venv/bin/python -m unittest discover -s tests -v
   ```

---

## Dataset Format

`src/train.py` accepts either:

1. **Combined labeled CSV (`--dataset-csv`):** defaults to `data/processed/siderite_2025_v2_train.csv` (`4,048` deduplicated compounds: `991` SIDERITE 2025 positives, `991` PU-filtered property-matched COCONUT negatives, and `2,066` non-conflicting MIBiG 4.0 hard negatives). Required columns: `smiles` (`--smiles-col`) and binary `label` (`--label-col`, `1` = siderophore, `0` = non-siderophore).
2. **Separate positive and negative CSVs (`--pos-csv` and `--neg-csv`):** each containing a `smiles` column (`--smiles-col`).

During loading, all SMILES are standardized (`MetalDisconnector`, `LargestFragmentChooser`, `Uncharger`, `TautomerEnumerator(50, 50)`), re-parsed with RDKit, and deduplicated by `InChIKey[:14]` with strict positive-label precedence.

---

## Training (`src/train.py`)

Trains `LogisticRegression`, `RandomForest`, `XGBoost`, and group-calibrated `XGBoost_Calibrated` on `ECFP4+MACCS+Chelation2D` features (`2,048 + 167 + 18 = 2,233` dims), evaluates 5-fold Butina-cluster (`Tc >= 0.6`) `StratifiedGroupKFold` CV, and writes `siderophore_models.joblib` and `train_reference.npz` to `--output-dir`:

```bash
# Train on the default v2 dataset (data/processed/siderite_2025_v2_train.csv -> models/)
.venv/bin/python src/train.py

# Train on a custom combined CSV
.venv/bin/python src/train.py \
  --dataset-csv path/to/labeled.csv --smiles-col smiles --label-col label --output-dir models/

# Train from separate positive and negative CSVs (skipping CV with --skip-cv if desired)
.venv/bin/python src/train.py \
  --pos-csv path/to/positives.csv --neg-csv path/to/negatives.csv --output-dir path/to/out_models/
```

---

## Inference (`src/predict.py`) & Analog Retrieval (`src/retrieve_analogs.py`)

`src/predict.py` defaults to the bundle's `default_model` (`XGBoost` in v2) and reports `prob_siderophore`, `max_tanimoto` (computed against **positive** training rows only), `prediction`, `detected_motifs`, `donor_atoms`, and `caveat`:

- `max_tanimoto < 0.35` → `OUT_OF_DOMAIN / ABSTAIN`
- `0.35 <= prob_siderophore <= 0.65` → `UNCERTAIN`
- `prob_siderophore > 0.65` → `SIDEROPHORE_LIKE`
- `prob_siderophore < 0.35` → `NON_SIDEROPHORE`

```bash
# Predict a single SMILES (with optional top-k SIDERITE analogs)
.venv/bin/python src/predict.py \
  --smiles "CC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCN" --top-k 3

# Batch CSV inference
.venv/bin/python src/predict.py \
  --input-csv data/processed/external_siderophores.csv \
  --output-csv results/predictions/external_predictions.csv

# Retrieve top-k structural analogs across SIDERITE 2025 and MIBiG 4.0
.venv/bin/python src/retrieve_analogs.py \
  --smiles "CC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCN" --top-k 5
```

---

## Key v2 Benchmark Results (`results/benchmarks/v2_upgrade_benchmark.csv`)

Leak-free 2023→2025 + MIBiG evaluation (`0` training overlap on `Temporal_2025`, `NPBDetect_test_unseen`, and `Table_S7`):

| Evaluation Set | Variant (`Features`, `n_train`) | Model | AUROC | PR-AUC | MCC | Brier | ECE | HardNeg FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NPBDetect_test_unseen`** (`n=690`, `18` pos) | `Baseline_v1_2023` (`ECFP4+MACCS`, `1,250`) | `XGBoost` | 0.9856 | 0.7721 | 0.5271 | 0.0427 | 0.0630 | 0.0476 |
| **`NPBDetect_test_unseen`** (`n=690`, `18` pos) | `v2_HardNeg` (`ECFP4+MACCS`, `2,648`) | `XGBoost` | 0.9946 | 0.8700 | 0.6948 | 0.0109 | 0.0144 | 0.0089 |
| **`NPBDetect_test_unseen`** (`n=690`, `18` pos) | `v2_HardNeg_Chelation2D` (`+Chelation2D`, `2,648`) | `XGBoost` | 0.9942 | 0.8831 | 0.7951 | 0.0088 | 0.0071 | 0.0045 |
| **`Temporal_2025`** (`n=742`, `371` pos) | `Baseline_v1_2023` (`ECFP4+MACCS`, `1,250`) | `XGBoost` | 0.9910 | 0.9892 | 0.9329 | 0.0270 | 0.0181 | 0.0216 |
| **`Temporal_2025`** (`n=742`, `371` pos) | `v2_HardNeg_Chelation2D` (`+Chelation2D`, `2,648`) | `XGBoost` | 0.9899 | 0.9889 | 0.8876 | 0.0447 | 0.0443 | 0.0135 |
| **`Temporal_2025`** (`n=742`, `371` pos) | `v2_HardNeg_Chelation2D` (`+Chelation2D`, `2,648`) | `XGBoost_Calibrated` | 0.9902 | 0.9889 | 0.8897 | 0.0407 | 0.0376 | 0.0162 |
| **`Table_S7`** (`n=48`, `40` CAS+) | `Baseline_v1_2023` (`ECFP4+MACCS`, `1,250`) | `XGBoost` | 0.5344 | 0.8899 | 0.1848 | 0.6326 | 0.6729 | 0.0000 |
| **`Table_S7`** (`n=48`, `40` CAS+) | `v2_HardNeg_Chelation2D` (`+Chelation2D`, `2,648`) | `XGBoost` | 0.8094 | 0.9607 | 0.1155 | 0.6239 | 0.7004 | 0.0000 |
| **`Table_S7`** (`n=48`, `40` CAS+) | `v2_HardNeg_Chelation2D` (`+Chelation2D`, `2,648`) | `XGBoost_Calibrated` | 0.8312 | 0.9653 | 0.1155 | 0.5705 | 0.6631 | 0.0000 |
| **`External_Blind_PubChem`** (`n=119`, `65` pos) | `Baseline_v1_2023` (`ECFP4+MACCS`, `1,250`) | `XGBoost` | 0.9875 | 0.9893 | 0.8403 | 0.0569 | 0.0649 | 0.1852 |
| **`External_Blind_PubChem`** (`n=119`, `65` pos) | `v2_HardNeg_Chelation2D` (`+Chelation2D`, `2,648`) | `XGBoost` | 0.9923 | 0.9941 | 0.8819 | 0.0433 | 0.0419 | 0.0926 |
| **`External_Blind_PubChem_unseen`** (`n=53`, `9` pos) | `v2_HardNeg_Chelation2D` (`+Chelation2D`, `2,648`) | `XGBoost_Calibrated` | 0.9747 | 0.9211 | 0.6810 | 0.0650 | 0.0725 | 0.0682 |

---

## Testing & Archived Artifacts

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Previous genomic, BGC, antiSMASH, COCONUT screening, and v1 backup artifacts are preserved under `archive/`.
