#!/usr/bin/env bash
# Run from the extracted directory. The default checks use only NumPy.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=$(command -v "${PYTHON:-python3}")
shasum -a 256 -c --quiet MANIFEST.sha256
for folder in switch prefix crossed branches behavior; do
    (cd "$folder" && shasum -a 256 -c --quiet *.sha256)
done
"$py" verify.py
"$py" pair_check.py
"$py" check_tables.py

case "${1:-data}" in
  data) ;;
  tests)
    for folder in switch prefix crossed branches; do
        (cd "$folder" && "$py" -m unittest -v)
    done
    (cd crossed && "$py" run.py evaluate)
    (cd prefix && "$py" limits.py)
    ;;
  replay)
    # Use isolated runs so the evidence in this directory stays intact.
    work=$(mktemp -d)
    echo "Regenerating in $work"
    mkdir "$work/switch" "$work/crossed" "$work/prefix"
    for folder in switch crossed; do
        cp "$folder"/*.py "$folder"/PLAN.md "$folder"/*.sha256 "$work/$folder/"
    done
    (cd "$work/switch" && "$py" witness.py forecast && "$py" witness.py run &&
        shasum -a 256 -c --quiet outcomes.sha256)
    (cd "$work/crossed" && "$py" run.py freeze && "$py" run.py outcomes &&
        shasum -a 256 -c --quiet outcomes.sha256 && "$py" run.py evaluate)
    source_dir="$PWD/prefix"
    for f in DESIGN.md PLAN.md design.sha256 task.py generate.py forecast.py grade.py \
             run.sh pilot.py pilot.log codepilot.py codepilot.log test_task.py \
             test_generate.py test_forecast.py test_grade.py future.txt; do
        cp "$source_dir/$f" "$work/prefix/"
    done
    (cd "$work/prefix" && PYTHON="$py" bash run.sh &&
        shasum -a 256 -c --quiet "$source_dir/lock.sha256" "$source_dir/outputs.sha256")
    echo "All three studies matched the archived hashes."
    ;;
  *) echo 'Usage: bash check.sh [data|tests|replay]' >&2; exit 2 ;;
esac
