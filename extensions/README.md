# Supplementary experiments

Ihor Kendiukhov, *Predictability of transformer training under parameter symmetries and optimizer changes*

These experiments use different observations from the main study. Their outcomes should be interpreted separately.

| Directory | Observable information | Archived evidence |
| --- | --- | --- |
| [thin](thin/experiment-notes.md) | Effective query–key and value–output products, initial non-head weights and training batches | 768 head and prefix measurements and 24 forecasts |
| [tied](tied/README.md) | Initial backbone, input rows and next-token probabilities, with additional derivatives supplied in the optimizer test | 180 repeated-prompt trials, 48 smaller-step trials and 36 optimizer checks |
| [adam](adam/README.md) | Three weight increments, exact gradients and known optimizer settings, with the next gradient given for the prediction | Joint outcome counts for 98,304 coordinate measurements in three Pythia-14M runs |

## Reproduce the summaries

Start in the directory containing this file in a Python 3.11 environment with the main package dependencies installed. These commands do not fetch models or datasets. Each report should agree with the corresponding archived text file. The design files are local records, without independent time stamps.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1
    (cd thin && shasum -a 256 -c experiment-design.sha256 && python test_transformer.py && python report_transformer.py | diff -u transformer.txt -)
    (cd tied && shasum -a 256 -c design.sha256 follow.sha256 && python test_tied.py && python test_more.py && python report.py | diff -u results.txt -)
    (cd tied && python -c 'from more import report; report()' | diff -u follow.txt -)
    (cd adam && shasum -a 256 -c validation-design.sha256 && python test_validation.py && python report.py counts.csv | diff -u validation.txt -)

## Regenerate the synthetic experiments

Use a fresh scratch directory because the simulation scripts refuse to overwrite records.

    scratch="$(mktemp -d)"
    mkdir "$scratch/thin" "$scratch/tied"
    cp thin/*.py "$scratch/thin/"
    cp tied/*.py "$scratch/tied/"
    (cd "$scratch/thin" && python transformer.py && python report_transformer.py > transformer.txt)
    (cd "$scratch/tied" && python demo.py && python report.py > results.txt && python more.py > follow.txt)
    for record in thin/*.csv thin/*.txt tied/*.csv tied/*.txt
    do
        diff -u "$record" "$scratch/$record"
    done

A fresh run on the reference CPU environment reproduced all five CSVs and three text reports byte for byte. Differences across numerical libraries can be larger for singular vectors in nearly degenerate spaces. See the linked notes for measures to compare. For a fresh Pythia-14M run, see [the separate instructions](adam/README.md).

The main package licenses apply to the original [code](../licenses/MIT.txt) under MIT and the original [data and documentation](../licenses/CC-BY-4.0.txt) under CC BY 4.0. Credit Ihor Kendiukhov and the article above when using the data, link to the license and indicate changes. The licenses of external inputs remain with their respective providers.
