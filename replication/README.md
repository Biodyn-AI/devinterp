# Online Resource 1

*Machine Learning* · Replication guide

**What can a training history predict? Observability and the order of neural learning**

Ihor Kendiukhov · Institute of Medical Genetics and Applied Genomics, University of Tübingen, Tübingen, Germany  
Correspondence to ihor.kendiukhov@student.uni-tuebingen.de

The archive provides three levels of evidence. A reader can recalculate the main numbers directly from arrays, rerun the model and estimation tests, or regenerate four controlled studies. The numerical checks require no internet service or external datasets once the software is installed.

## Figures

Use a fresh extraction. After the numerical checks below, run the following command at the archive root in an environment with NumPy and Matplotlib.

    python3 figures.py

The plotting environment used Python 3.11, NumPy 1.26.4 and Matplotlib 3.10.8. The script writes Fig1.pdf, Fig2.pdf and Fig3.pdf to the working directory. It will replace existing files with these names. Figure 1 reads the two-layer calculation in switch/. Figure 2 aggregates the three digit outcome files in behavior/. Figure 3 combines the fixed forecasts and observed accuracies in crossed/. The script checks the reported leads, reversal counts and example dates as applicable. OpenAI Codex (GPT-6) was used to write the Matplotlib code. The plots are generated from the included numerical records.

## Start with the numerical checks

Extract the ZIP into a new directory and work in the directory containing this guide. Use a standard Python interpreter with assertions enabled. On macOS or Linux with Bash, shasum and NumPy installed, run

    bash check.sh

This verifies the package and study manifests before reading the arrays. It runs the following scripts, which can also be run separately using Python 3.11 and NumPy 2.0.1.

| Script | Checks | Selected results |
|---|---|---|
| `verify.py` | All 864 pretrained adapter paths, 90 pairs of dates in the rate experiment, and the interaction of training and assessment choices | 383 of 421 and 255 of 427 attained milestones match exactly at the two initialization scales. The interaction accounts for 50.4% of centered timing variation. |
| `pair_check.py` | Gap errors, order probabilities, raw and rounded rankings, repeated training and panel changes | Gap error falls from 18.07 to 14.83 updates. Two repeated continuations agree completely in 15 of 128 pairs. Changing only the evaluation panel reverses at least one pair in 93 of 192 comparisons. |
| `check_tables.py` | Partial observations, three-branch errors, dense AdamW replay, task steering and reported attention summaries | In the variable regime at scale 256, recomputing growth reduces mean absolute error from 504.91 to 9.58 updates. Replay catches 69 of 70 reversals. Steering reverses both requested directions at 45 of 48 Optdigits starts and zero of 24 KMNIST starts. |

The tests pool neither evaluation panels nor continuations as independent starting models. The scripts use the unrounded arrays for numerical comparisons. `attention/` contains summary statistics only. The corresponding script checks the reported counts against the stored percentages.

## Run the tests or repeat training

Use a fresh Python 3.11 environment. The reference environment used Python 3.11.9, the package versions in `requirements.txt`, and one CPU thread. Install the CPU version of PyTorch for the platform. For an existing environment, set `PYTHON` to an absolute path to the Python executable. The scripts use the `shasum` command with SHA-256 support.

    python3 -m pip install -r requirements.txt
    export PYTHON="$(command -v python3)"
    bash check.sh tests

The test command runs the array checks, 41 unit tests, the crossed evaluation and additional order diagnostics. Some tests create temporary files in the extracted directory. The archive test recreates the forecasts with only the permitted inputs, then adds outcomes to check the scores. It loads the synthetic PyTorch states on CPU with the restricted weights-only loader. Use a trusted copy of the archive.

For a longer CPU run, the following command checks the supplied files, creates a new temporary directory and prints its location. It reruns the switch calculation, the crossed experiment and the four-query forecast study from the original seeds. It preserves the archived inputs and leaves the regenerated evidence in that temporary directory.

    bash check.sh replay

The fourth study, the three-branch calculation, originally used NumPy 2.3.5 and SciPy 1.17.1 with Python 3.11.9. For a full replay use that separate environment. Copy its folder first, as the programs write their results into the working directory.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
    work=$(mktemp -d)
    cp -R branches "$work/"
    cd "$work/branches"
    shasum -c design.sha256
    python3 study.py predict
    shasum -c predictions.sha256
    python3 study.py score
    shasum -c outcomes.sha256

Checksum comparisons are strict. Library versions, random number generators, linear algebra kernels and checkpoint serialization can change byte hashes. A replay can therefore stop at a manifest mismatch on another platform. The initial NumPy checks remain available on the supplied arrays. Hashes check consistency and provide no independent timestamp or independent scientific replication.

## Data and protocols

| Directory | Contents and interpretation |
|---|---|
| `switch/` | Deterministic two-layer example. The forecast step integrates the limiting times in `limits.csv`. The discrete factor histories give `dates.csv` and diagnostic sensitivities in `norms.csv`. |
| `branches/` | Three coupled branches, 768 starts in each regime and scale. The rows of the actual and predicted arrays are aligned. Columns index the three branches. The main table uses the suffix `_16`. `known` and `constant` have the realized future gains. `mean` receives their law. |
| `prefix/` | Four-query study with 256 historical runs, 128 two-block starts and 64 three-block transfer starts. The forecast sees `donors.npz` and `logs-2.npz`, `logs-3.npz`. The observed losses are in hundredths. `private-*.pt` stores synthetic model and optimizer states at update 32, withheld from the predictor. `future.txt` stores the continuation seed. `frozen.npz` joins the two target groups in that order. `out-*.npz` has axes start, future, grid time, metric and task. The two metrics are accuracy and mean correct-class probability. |
| `crossed/` | Ninety-six other two-block checkpoints. `forecast.npz` holds the four readings and predicted times. In `scores.npz` the accuracy axes are start, future training stream, assessment panel, grid time and task. Both four-query studies assess every four updates from 32 to 168. The event is the third consecutive accuracy of at least 85%. Misses are coded as 172. |
| `partial/` | Noisy partial observation experiment at dimensions four and six. Each of 24 checkpoints per dimension has 64 forecast paths and 32 outcome paths. The final axis indexes tasks. The scripts compare the observed and predicted dates using the empirical continuous ranked probability score. |
| `one/` | Six Pythia outcome files for 14M and 70M models paired with AG News, SST-2 and DBpedia. Reshape each to (12, 2, 3, 2, 50, 9) for support, scale, rank, draw, time and metric. The first three columns are squared correction norm, true loss gain and accuracy. Each following triple is squared matrix error, predicted gain and accuracy, first for the measured shift and then for the prior. |
| `adamw/` | Saved date predictions and outcomes for ten dense replay settings, each containing 192 pairs and two scores. `nominal`, `static`, `replay` and `nonlinear` denote unchanged dates, buffers alone, replay and nonlinear readout. |
| `behavior/` | Three shards for each of Optdigits and Kuzushiji-MNIST. `plans-*` contains example indices, classes, schedules and validation scores. `outcomes-*` holds aggregate test scores, dataset row indices and parameter displacement norms. Interleave the three shards to recover original start order. Test axes are start, method, direction, time, metric, class. The first metric is accuracy. The first method is the five-step rule. Completion requires five checks at 80% or higher. Missing dates are coded as 225. |
| `attention/` | Summary files for the attention split experiments, including multiple learning rates and the randomized training control. |

The original design documents, local study manifests and logs listed in those manifests are preserved. The local plans describe planned analyses. Additional checks such as the strict reversal counts are retrospective. The three top-level Python counting scripts do not import the training code. This archive supports reanalysis of selected earlier studies. It excludes third-party model weights, raw benchmark examples, historical data caches and the full training programs for those earlier comparisons. In particular it does not rerun generative language model training. The original data and model distribution terms apply.
