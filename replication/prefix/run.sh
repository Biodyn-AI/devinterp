#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-"$HOME/anaconda3/envs/autotrainer/bin/python"}
shasum -a 256 -c --quiet design.sha256
"$py" -m unittest -v test_task test_generate test_forecast test_grade > tests.log 2>&1
if [ ! -f donors.npz ]; then
    "$py" generate.py histories > histories.log
fi
"$py" forecast.py
shasum -a 256 DESIGN.md PLAN.md run.sh task.py generate.py forecast.py grade.py test_*.py design.sha256 donors.npz logs-*.npz private-*.pt frozen.npz > lock.sha256
"$py" generate.py outcomes > outcomes.log
"$py" grade.py > scores.log
shasum -a 256 future.txt out-*.npz scores.log by-start-*.npz summary-*.json > outputs.sha256
