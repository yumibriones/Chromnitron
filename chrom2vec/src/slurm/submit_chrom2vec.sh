#!/bin/bash
# Chrom2Vec ATAC-seq pipeline for ONE sample (all of its replicates). Normally submitted by
# scripts/submit_batch.py, which overrides the directives below from config/config.yaml
# (slurm.chrom2vec) and sets REPO_ROOT / ENV_SETUP_FILE.
#
# Usage: sbatch submit_chrom2vec.sh <task_config.yaml>
#
# Resource notes: the samtools steps in Chrom2VecModules use 16 threads, so keep -c >= 16.
# No partition is set here (cluster default); set slurm.chrom2vec.partition in the config.
#SBATCH -J chrom2vec
#SBATCH -c 16
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

CONFIG=$1
: "${REPO_ROOT:?REPO_ROOT must be set (submit via scripts/submit_batch.py)}"

# Set up environment
if [ -n "${ENV_SETUP_FILE:-}" ] && [ -f "$ENV_SETUP_FILE" ]; then
    # shellcheck disable=SC1090
    source "$ENV_SETUP_FILE"
fi

set -euo pipefail

echo "[$(date '+%F %T')] host=$(hostname) config=$CONFIG"
python "$REPO_ROOT/chrom2vec/src/main.py" "$CONFIG"
echo "[$(date '+%F %T')] done"
