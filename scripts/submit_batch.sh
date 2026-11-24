#!/bin/bash
# Thin wrapper: scripts/submit_batch.sh --mode {chrom2vec|chromnitron|both} [--config ...] [--dry-run] [--force]
# Needs python3 with pyyaml on the login node (e.g. your chromnitron conda env).
exec python3 "$(dirname "$(readlink -f "$0")")/submit_batch.py" "$@"
