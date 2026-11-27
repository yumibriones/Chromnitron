#!/bin/bash
# Chromnitron inference for ONE sample (all of its CAPs). Normally submitted by scripts/submit_batch.py,
# which overrides the directives below from config/config.yaml (slurm.chromnitron) and sets
# REPO_ROOT / ENV_SETUP_FILE.
#
# Usage: sbatch submit_infer.sh <task_config.yaml> <atac_zarr> <atac_link>
#   <atac_zarr>: ATAC-seq .zarr to use for this sample
#   <atac_link>: where inference.py looks for it: <input_resource.root>/<atac>/<sample>.zarr
#SBATCH -J infer_chromnitron
#SBATCH -c8
#SBATCH -p a100_short,a100_long,gpu4_short,gpu4_medium,gpu4_long,gpu8_short,gpu8_medium,gpu8_long,gl40s_long,gl40s_short
#SBATCH --gres=gpu:1
#SBATCH --mem=100gb
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --exclude=a100-4047,a100-4041,a100-4040,a100-4045,a100-4028,gn-0020,gpu-0001,a100-4034,a100-4018,a100-4005

CONFIG=$1
ATAC_ZARR=$2
ATAC_LINK=$3
: "${REPO_ROOT:?REPO_ROOT must be set (submit via scripts/submit_batch.py)}"

# Set up env
if [ -n "${ENV_SETUP_FILE:-}" ] && [ -f "$ENV_SETUP_FILE" ]; then
    # shellcheck disable=SC1090
    source "$ENV_SETUP_FILE"
fi

set -euo pipefail

echo "[$(date '+%F %T')] host=$(hostname) config=$CONFIG"

# In 'both' mode the zarr only exists once chrom2vec has finished, so check here, not at submit time.
if [ ! -d "$ATAC_ZARR" ]; then
    echo "ERROR: ATAC zarr not found: $ATAC_ZARR" >&2
    exit 1
fi

# Expose the zarr under the sample name, the way inference.py expects it.
mkdir -p "$(dirname "$ATAC_LINK")"
if [ -e "$ATAC_LINK" ] && [ ! -L "$ATAC_LINK" ]; then
    if [ "$(readlink -f "$ATAC_LINK")" != "$(readlink -f "$ATAC_ZARR")" ]; then
        echo "ERROR: $ATAC_LINK exists and is not a symlink; refusing to overwrite" >&2
        exit 1
    fi
else
    ln -sfn "$ATAC_ZARR" "$ATAC_LINK"
fi

cd "$REPO_ROOT/chromnitron"
python inference.py "$CONFIG"
echo "[$(date '+%F %T')] done"
