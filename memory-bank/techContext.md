# Tech Context

## Language and Environment
- Python 3.14.4 in `.venv/` at project root.
- Use `.venv/bin/python` for all commands.
- Operating system: Linux.

## Main Libraries
- RDKit (fingerprints, standardization, Chelation2D features).
- scikit-learn (LogisticRegression, RandomForest, CV, metrics).
- XGBoost.
- pandas and numpy.
- joblib for model bundle.
- matplotlib for plots.

## Commands
- Predict one SMILES: `.venv/bin/python src/predict.py --smiles "<SMILES>"`
- Predict CSV: `.venv/bin/python src/predict.py --input-csv <in.csv> --output-csv <out.csv>`
- Retrieve analogs: `.venv/bin/python src/retrieve_analogs.py --smiles "<SMILES>" --top-k 5`
- Train: `.venv/bin/python src/train.py`
- Tests: `.venv/bin/python -m unittest discover -s tests -v`

## Constraints
- Keep paths relative to project root in scripts.
- Raw data in `data/raw/` is read only.
- Report only observed results; do not claim unverified behavior.
- The external test set and Table S7 are hard; probabilities there are not well calibrated.
