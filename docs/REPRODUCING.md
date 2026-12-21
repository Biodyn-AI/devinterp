# Reproducing the results

Start each section at the repository root in a fresh shell. The commands use Python 3.11, Bash and `shasum` on macOS or Linux. Run Python with assertions enabled. Use a writable checkout, because some tests create temporary directories. The experiments run on CPU.

| Goal | Environment | Work performed |
|---|---|---|
| Check published numbers against saved arrays | [Checks](../environments/checks.txt) | Verifies the package and study manifests, then runs three numerical checks |
| Generate Figs. 1–3 | [Figures](../environments/figures.txt) | Reads saved measurements and writes three PDFs |
| Run 41 tests or repeat the rate-change and four-query studies | [Training](../replication/requirements.txt) | Includes CPU PyTorch, scikit-learn and SciPy |
| Repeat Table 3 | [Branches](../environments/branches.txt) | Simulates four settings of a three-branch model |

## 1. Verify the archive and recompute the main numbers

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r environments/checks.txt
(cd replication && bash check.sh)
```

The final lines report digit reversals, missed transfer milestones and agreement on the attention monitor. Earlier lines give the paired order counts, probabilities and gap errors. The [results map](RESULTS.md) explains the denominators. For an integrity check without Python, run `(cd replication && shasum -a 256 -c MANIFEST.sha256)`.

## 2. Draw the three figures

```bash
python3.11 -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r environments/figures.txt
(cd replication && python figures.py)
```

This writes `replication/Fig1.pdf`, `replication/Fig2.pdf` and `replication/Fig3.pdf`, replacing any existing plots with those names. Git ignores these outputs. The plotting environment pins FontTools because different versions can embed the same glyphs differently. Compare the plotted values when PDF bytes differ across systems.

## 3. Run the tests and replay three studies

Use a separate environment for the original experiments. The reference runs used Python 3.11.9 and a single CPU thread. Install a CPU build of PyTorch 2.5.0 appropriate to your platform. On Linux the CPU wheels can be installed from the PyTorch CPU index before installing the remaining requirements.

```bash
python3.11 -m venv .venv-training
source .venv-training/bin/activate
if [ "$(uname -s)" = Linux ]; then
  python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cpu
fi
python -m pip install -r replication/requirements.txt
export PYTHON="$(command -v python)"
(cd replication && bash check.sh tests)
```

The four suites contain 3 rate-change tests, 26 training-history tests, 4 crossed-evaluation tests and 8 branch tests. The test command also checks the saved arrays. Some tests use the synthetic checkpoint files supplied with the release. They load tensors with PyTorch's restricted loader after checking the hashes.

To regenerate the two-layer calculation, crossed evaluation and historical forecast study, continue in the same environment.

```bash
(cd replication && bash check.sh replay)
```

This command uses the recorded seeds, prints its working directory and retains the new runs there. It can take considerably longer than the array checks. Forecasts are generated before scoring. The original arrays remain unchanged.

## 4. Repeat the three-branch calculation

The original simulation used a different NumPy and SciPy combination. The commands below copy the study into a temporary directory, generate the predictions, check the frozen hashes and then score the trajectories.

```bash
python3.11 -m venv .venv-branches
source .venv-branches/bin/activate
python -m pip install -r environments/branches.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
cp -R replication/branches "$work/"
(
  set -e
  cd "$work/branches"
  shasum -a 256 -c design.sha256
  python study.py predict
  shasum -a 256 -c predictions.sha256
  python study.py score
  shasum -a 256 -c outcomes.sha256
)
```

## Interpreting a failed check

- A manifest failure on the saved archive means the file contents differ. Check the version and start from a clean checkout. Git attributes preserve the recorded line endings of files under `replication/`.
- A hash mismatch after retraining can arise from numerical kernels, library versions or serialization. Keep the regenerated output, record the first differing file and compare the numerical arrays with the original. Avoid replacing a manifest to make a run pass.
- The [continuous integration workflow](../.github/workflows/replication.yml) verifies the archived numbers and builds the plots. Full training is a separate local check. Replaying a seed verifies reproducibility and supplies no independent evidence about generalization.
