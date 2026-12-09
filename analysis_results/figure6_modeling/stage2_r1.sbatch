#!/usr/bin/env bash
#SBATCH --job-name=figure6-stage2-r1
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=02:00:00
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/figure6-stage2-r1-cache-${USER}"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$MPLCONFIGDIR"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    set -- --shard "$SLURM_ARRAY_TASK_ID"
else
    set -- --summarize
fi
exec .venv/figure6-pcntoolkit-1.3.0/bin/python -m analysis_results.figure6_modeling.stage2_r1 --mode full "$@"
