#!/usr/bin/env bash
# Test the saved model on every SMILES row in the 2025 test CSV.
# Usage:
#   ./scripts/test_2025_smiles.sh
#   ./scripts/test_2025_smiles.sh data/processed/siderite_2025_full_matched.csv results/custom/my_output.csv
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

PY="$PROJECT_DIR/.venv/bin/python"
INPUT_CSV="${1:-data/processed/siderite_2025_temporal_test.csv}"
OUTPUT_CSV="${2:-results/predictions/2025_each_smiles_predictions.csv}"
SMILES_COL="${SMILES_COL:-smiles}"

if [ ! -x "$PY" ]; then
  echo "Error: Python not found at $PY" >&2
  exit 1
fi

if [ ! -f "$INPUT_CSV" ]; then
  echo "Error: input CSV not found: $INPUT_CSV" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_CSV")"

echo "Model: $PROJECT_DIR/models/siderophore_models.joblib"
echo "Input: $INPUT_CSV"
echo "Output: $OUTPUT_CSV"
echo

# Run the model once on the whole CSV. predict.py scores every row (each SMILES).
"$PY" src/predict.py \
  --input-csv "$INPUT_CSV" \
  --smiles-col "$SMILES_COL" \
  --output-csv "$OUTPUT_CSV"

# Add the true label and metadata to the prediction file, then print a summary.
"$PY" - "$INPUT_CSV" "$OUTPUT_CSV" "$SMILES_COL" <<'PY'
import sys
from pathlib import Path
import pandas as pd

input_path, output_path, smiles_col = sys.argv[1], sys.argv[2], sys.argv[3]
inp = pd.read_csv(input_path)
out = pd.read_csv(output_path)

if len(inp) != len(out):
    raise SystemExit(f"Row count mismatch: input={len(inp)}, output={len(out)}")

keep = [c for c in ["source_id", "Siderophore name", "Ligand Type", "Biosynthetic Type", "label"] if c in inp.columns]
merged = out.copy()
for col in keep:
    merged[col] = inp[col].to_numpy()

merged.to_csv(output_path, index=False)

print(f"Scored rows: {len(merged)}")
print("Prediction counts:")
for k, v in merged["prediction"].fillna("ERROR").value_counts().items():
    print(f"  {k}: {v}")

if "label" in merged.columns:
    y = merged["label"].astype(int)
    p = merged["prob_siderophore"].astype(float)
    called_pos = p >= 0.5
    pos = y == 1
    neg = y == 0
    print()
    print("Comparison with true labels:")
    print(f"  Positives: {int(pos.sum())}")
    print(f"  Negatives: {int(neg.sum())}")
    if pos.any():
        print(f"  Positive recall at 0.5: {float(called_pos[pos].mean()):.4f} ({int((called_pos & pos).sum())}/{int(pos.sum())})")
    if neg.any():
        print(f"  False-positive rate at 0.5: {float(called_pos[neg].mean()):.4f} ({int((called_pos & neg).sum())}/{int(neg.sum())})")

print()
print(f"Saved full per-SMILES results to: {Path(output_path).resolve()}")
PY
