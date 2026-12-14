#!/usr/bin/env bash
# Run inside one allocated GPU job. Set WORKERS below the CPU allocation.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKERS=${WORKERS:-2}
python -u run.py smoke
python -u run.py audit
python -u run.py preflight --cohort pilot
python -u run.py extract --cohort pilot
python -u run.py review
python -u run.py perturb --cohort pilot
python -u gate.py
python -u crossed.py --tokens-only
python -u masked.py pilot
python -u parallel_run.py equivalence index --workers "$WORKERS"
python -u score_many.py index
python -u run.py analyze --cohort train
python -u run.py explain
python -u crossed.py
python -u run.py latent --limit 20
python -u summarize.py latent
python -u run.py analyze --cohort index
python -u benchmark.py
python -u summarize.py index
python -u run.py global --cohort index
python -u masked.py index
python -u mask_comparison.py
for group in all abeta; do
    python -u parallel_run.py "$group" --workers "$WORKERS"
    python -u score_many.py "$group"
    python -u run.py analyze --cohort "$group"
    python -u summarize.py "$group"
    python -u masked.py "$group"
done
python -u run.py global --cohort abeta
python -u upstream_axes.py
python -u followup.py
