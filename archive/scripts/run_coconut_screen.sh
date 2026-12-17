#!/bin/bash
#SBATCH --job-name=siderophore_coconut_screen
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=./logs/coconut_screen_%A_%a.out
#SBATCH --error=./logs/coconut_screen_%A_%a.err

# =============================================================================
# PARAM Smriti (paramsmriti.nabi.res.in) SLURM Job Script
# Note: All Phase 1-3 benchmarks and the 406k COCONUT screen already ran
# locally (~217s) without needing PARAM Smriti. This script is provided for
# reproducible HPC re-runs with conservative, policy-compliant defaults.
# Screen COCONUT_r.txt (~406k natural products) using src/predict.py
#
# Usage (Single-node run):
#   sbatch ./scripts/run_coconut_screen.sh
#
# Usage (Parallel Array Job for faster throughput):
#   1. Split COCONUT_r.txt into chunks (e.g., 10 chunks of ~41k lines):
#      mkdir -p ./data/chunks
#      split -l 41000 -d -a 2 --additional-suffix=.txt \
#          ./data/COCONUT_r.txt \
#          ./data/chunks/coconut_chunk_
#   2. Uncomment `#SBATCH --array=0-9` below and use `CHUNK_FILE` in the command.
# =============================================================================

set -euo pipefail

PROJECT_DIR="."
VENV_PYTHON="${PROJECT_DIR}/.venv/bin/python"
INPUT_FILE="${PROJECT_DIR}/data/COCONUT_r.txt"
OUTPUT_DIR="${PROJECT_DIR}/results/coconut_screen"
LOG_DIR="${PROJECT_DIR}/logs"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# Optional: load site modules if required on PARAM Smriti
# module load python/3.10

# Threading controls for BLAS/OpenMP
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

echo "[$(date)] Starting COCONUT siderophore screen on $(hostname)"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-16}"

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    TASK_ID_PAD=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")
    CHUNK_INPUT="${PROJECT_DIR}/data/chunks/coconut_chunk_${TASK_ID_PAD}.txt"
    CHUNK_OUTPUT="${OUTPUT_DIR}/coconut_predictions_chunk_${TASK_ID_PAD}.csv"
    echo "Array task ${SLURM_ARRAY_TASK_ID}: ${CHUNK_INPUT} -> ${CHUNK_OUTPUT}"
    "${VENV_PYTHON}" "${PROJECT_DIR}/src/predict.py" \
        --input-csv "${CHUNK_INPUT}" \
        --output-csv "${CHUNK_OUTPUT}"
else
    OUTPUT_FILE="${OUTPUT_DIR}/coconut_predictions_full.csv"
    echo "Full run: ${INPUT_FILE} -> ${OUTPUT_FILE}"
    "${VENV_PYTHON}" "${PROJECT_DIR}/src/predict.py" \
        --input-csv "${INPUT_FILE}" \
        --output-csv "${OUTPUT_FILE}"
fi

echo "[$(date)] Completed COCONUT siderophore screen."
