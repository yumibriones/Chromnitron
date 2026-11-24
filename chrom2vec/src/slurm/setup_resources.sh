#!/bin/bash
# One-time download of shared Chrom2Vec resources (hisat2 index, cPeaks). submit_batch.py runs this
# once before the per-sample jobs when the files are missing, so concurrent samples don't race to
# download and unpack the same files. Mirrors the first-run logic in chrom2vec/src/main.py.
#
# Usage: sbatch setup_resources.sh <use_singularity> <bind_path> <module_path> \
#                                  <hisat2_index_root> <assembly> <peaks_path> <non_peaks_path>
#SBATCH -J chrom2vec_setup
#SBATCH -c 2
#SBATCH --mem=8gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

USE_SINGULARITY=$1
BIND_PATH=$2
MODULE_PATH=$3
INDEX_ROOT=$4
ASSEMBLY=$5
PEAKS=$6
NON_PEAKS=$7

if [ -n "${ENV_SETUP_FILE:-}" ] && [ -f "$ENV_SETUP_FILE" ]; then
    # shellcheck disable=SC1090
    source "$ENV_SETUP_FILE"
fi

if [ ! -d "$INDEX_ROOT/$ASSEMBLY" ]; then
    echo "Downloading hisat2 index for $ASSEMBLY"
    bash "$MODULE_PATH/alignment/hisat2_download_index.sh" "$USE_SINGULARITY" "$BIND_PATH" "$INDEX_ROOT" "$ASSEMBLY"
fi

if [ ! -f "$PEAKS" ]; then
    echo "Downloading cPeaks"
    bash "$MODULE_PATH/post_processing/normalization/download_atac_seq_peaks.sh" \
        "$USE_SINGULARITY" "$BIND_PATH" "$PEAKS" "$NON_PEAKS"
fi
echo "setup done"
