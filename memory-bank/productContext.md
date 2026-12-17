# Product Context

## Why This Project Exists
Siderophores are iron-chelating natural products. Finding them in large natural-product libraries by hand is slow. This project scores SMILES and ranks candidate molecules for follow-up.

## Problem It Solves
- Screens large libraries such as COCONUT (about 406k compounds) quickly.
- Separates likely siderophores from non-chelating natural products and microbial hard negatives.
- Flags out-of-domain compounds instead of making overconfident predictions.
- Explains predictions with chelating motifs, donor atom counts, and nearest known analogs.

## User Goals
- Get a clear label and probability for one SMILES or a CSV file.
- Understand why a compound is flagged.
- Find close known siderophores for comparison.
- Reproduce benchmarks on temporal, external, and hard-negative test sets.

## Output Labels
- `OUT_OF_DOMAIN / ABSTAIN` when max Tanimoto < 0.35.
- `UNCERTAIN` when probability is 0.35 to 0.65.
- `SIDEROPHORE_LIKE` when probability > 0.65.
- `NON_SIDEROPHORE` when probability < 0.35.
