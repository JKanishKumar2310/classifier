# System Patterns

## Architecture
- `src/prepare_*.py` build processed datasets from `data/raw/` and `data/mibig/` into `data/processed/`.
- `src/train*.py` train models and write to `models/`.
- `src/predict.py` scores SMILES and can retrieve analogs.
- `src/retrieve_analogs.py` finds top-k ECFP4 analogs from SIDERITE 2025 and MIBiG 4.0.
- `scripts/test_2025_smiles.sh` batches prediction on a CSV.
- `tests/test_pipeline.py` checks data, prediction, and training.

## Folder Layout
- `data/raw/` — untouched source files.
- `data/processed/` — train and benchmark CSVs.
- `data/mibig/` — MIBiG 4.0 JSON and NPBDetect labels.
- `results/benchmarks/`, `results/predictions/`, `results/candidates/`, `results/figures/` — outputs by type.
- `docs/` — `RESULTS.md`, `LIMITATIONS.md`, project report.
- `archive/` — old genomic, screening, and v1 work.
- `memory-bank/` — session context files.

## Key Technical Decisions
- Standardize SMILES with MetalDisconnector, LargestFragmentChooser, Uncharger, and TautomerEnumerator.
- Deduplicate by InChIKey[:14] with positive labels taking priority.
- Compute applicability domain with max Tanimoto against positive training rows only.
- Use group cross-validation (Butina clusters, Tc >= 0.6) to reduce leakage.

## Important Paths
- Model bundle: `models/siderophore_models.joblib`
- Training reference: `models/train_reference.npz`
- Default training table: `data/processed/siderite_2025_v2_train.csv` (4,048 rows: 991 pos / 3,057 neg)
- Main benchmark: `results/benchmarks/v2_upgrade_benchmark.csv`
