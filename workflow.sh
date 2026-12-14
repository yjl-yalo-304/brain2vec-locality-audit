#!/usr/bin/env bash
# Launch in the new source directory, after checking authorized inputs and cache.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test_methods test_grid
python -u finetune.py --run fit --lr 1e-5
python -u finetune.py --run lower --lr 1e-6
python -u adapt.py all abeta
python -u associations.py
python -u challenge.py
python -u probes.py

python -u followup.py
