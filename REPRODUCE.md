# Reproducing the missing-batch experiments

The study has 32 training sequences, called panels. Each panel starts from the same pretrained Pythia-14M checkpoint and uses its own training, probe and evaluation articles. The two development studies used 16 panels with a known change time and eight with two candidate times. The final comparison used eight new panels. Several analyses reuse each panel.

## 1. Replay the tables offline

Use Python 3.11 in a clean environment with assertions enabled. Start in the directory containing this file. The suggested output paths are outside the source tree. Choose new directory names if those paths already exist.

~~~sh
python -m pip install -r requirements-replay.txt
python -B run.py replay ../study-replay
~~~

After dependency installation this command uses only local files, NumPy and SciPy. It verifies checksums, runs synthetic checks, recreates the 16 core CSV files from numerical records and compares them with the included references. The numerical tolerance for CSV comparisons is relative 1e-6 or absolute 1e-9. A separate QR and singular value decomposition in [confirmation/verify.py](confirmation/verify.py) reconstructs probe selection, decoders and all 128 budget comparisons. The runner leaves the archive unchanged. It can also rebuild the core tables in a copy with the two reference table directories omitted.

Inspect `../study-replay/confirmation/tables/bounds.csv`. Restrict to `design=greedy` and `budget=6e-05`. Seven of eight panels meet both conditions. Panel 2 fails the overlap test. No contrast signs or winning classes changed between the two chosen trajectories on the 128 evaluation articles. The four designs and four budgets use the same eight panels. A successful comparison concerns the specified first five readings, the sixth reading and that particular pair of trajectories.

| Column | Meaning |
|---|---|
| threshold | Half the Euclidean distance between the first five readings. A common report is possible when this is at most the budget. |
| lower | Half the root mean squared distance between the two future score vectors. This lower bound applies when a common report is possible. |
| bias | Larger of the two realized noiseless prediction errors in root mean square units. |
| gain | Largest singular value of the six-reading decoder divided by four for the 16 target articles. |
| upper | Bias plus budget times gain. |
| success | The calibration has full rank, the five readings permit a common report and the upper bound is strictly below the lower bound. |
| first, sixth | Whether the first article at step 1 or the chosen sixth reading alone separates the two known options at that budget. |

For the known-time result, select `group=all`, `method=greedy`, `mode=double`, `radius=0.01` and `k=3` in [summary.csv](development/tables/summary.csv). The median panel relative error is 6.54% and the pooled ratio is 48.68%. Pooling sums squared errors and squared signals separately before taking the square root of the ratio. One panel accounts for 98.15% of the squared error.

For the additional post hoc comparisons run `python -B empirical.py ../study-replay/confirmation`. These reuse the same eight panels. To draw the two-panel figure from the rebuilt table, install Matplotlib and run `(cd ../study-replay && python -B "$OLDPWD/plot.py")` from the directory containing this guide. The figure is written to `../study-replay/Figure_1.pdf`.

## 2. Rebuild the inputs and retrain

Install the full dependencies. The following commands fetch four files from Hugging Face, check their SHA-256 digests, reconstruct all 32 input arrays using the archived source IDs, check the exact token and label digests, and run training on one CPU thread. Expect roughly 149 MB of third-party downloads, excluding dependencies. The original training phases took about 37 minutes in total on the study machine. Hardware and library versions can materially change elapsed time.

~~~sh
python -m pip install -r requirements-training.txt
python -B rebuild_inputs.py ../study-cache ../study-run --download
python -B run.py train ../study-run --cache ../study-cache
~~~

Training operates offline. It refuses to start in a directory with prior training records. To repeat, rebuild the inputs in a new directory. You can omit `--download` when the cache directory already contains the four files below. [rebuild_inputs.py](rebuild_inputs.py) pins URLs and expected digests.

| File in cache | Public source |
|---|---|
| db-train.parquet | [DBpedia 14 training split](https://huggingface.co/datasets/fancyzhx/dbpedia_14/blob/9abd46cf7fc8b4c64290f26993c540b92aa145ac/dbpedia_14/train-00000-of-00001.parquet) |
| tokenizer.json | [Pythia-70M tokenizer used for the inputs](https://huggingface.co/EleutherAI/pythia-70m/blob/a39f36b100fe8a5377810d56c3f4789b9c53ac42/tokenizer.json) |
| config.json and model.safetensors | [Pythia-14M model revision](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac) |

The two Pythia sizes have distinct roles. Only the tokenizer comes from the 70M repository. All model updates use the 14M weights. The package excludes the original articles, token sequences and checkpoint files. Third-party terms apply to those materials. Keep the downloaded files and rebuilt inputs separate from the distributable archive.

The training command creates new records and tables in the corresponding subdirectories of `../study-run`. Compare the numerical results with the reference tables using the same design and budget filters. The study used Python 3.11.9, NumPy 2.0.1, SciPy 1.14.0, PyTorch 2.5.0, Transformers 4.45.2 and tokenizers 0.20.1 on macOS, with eager attention, binary64 parameters, evaluation mode and gradients enabled. The training scripts restore weights and both AdamW moments at each branch point. The rerun checks nominal score equality within a run. Across machines, numerical differences can alter null vector choices, selected probes, rounding or later trajectories. Report differences in success indicators and the size of any changes to the two inequalities.

## 3. Trace the data and measurements

The three files under `plans/` are frozen row lists. Each `ids` entry indexes the public training parquet from zero. The `classes` entries use the dataset labels plus one. Each panel contains 40 ordered four-article batches, then 16 probe articles and 16 evaluation articles. Inputs use the content field, collapse whitespace to single spaces, take the first 32 tokens without special tokens and add a newline followed by the Category cue and a colon. A leading space makes each category label one token. The input digest covers the concatenated row-major bytes of the input and label arrays as little-endian 64-bit integers.

The rebuild verifies all 6,144 distinct IDs and token prefixes, category order, the absence of the direct label tokens in prefixes, and the marker tokens used at candidate updates and in reading prompts. It reproduces the selected inputs directly. Recreating the original selection from random seeds alone would require earlier private exclusion manifests. Those earlier row lists are outside this release. At allocation the 1,536 final rows were checked against 26,856 earlier identifiers, including the development rows. The earlier texts were unavailable for 1,688 of those IDs, limiting the historical six-word overlap check. This release permits direct checks across the 32 included panels. Pretraining exposure and semantic overlap remain possible.

The known-time perturbation occurs at update 16 or 8, alternating in pairs of panel indices starting at 16. The two-time designs compare update 8 with update 16. The next 24 steps form the continuation. Half of each series use a fixed rate and half use a varying continuation schedule. Each perturbation modifies relative loss weights within a batch. Radius is measured in the three coordinates used in the code and equals four times the Euclidean norm of the change in normalized weights.

Each NPZ file contains numeric arrays. Load them with `numpy.load(path, allow_pickle=False)`. Final score axes are time, 32 articles and four category logits. The first 16 articles are probes. The last 16 are evaluation articles. The contrast weights are `[1, -1, 0.5, -0.5]`. Continuation times are 1, 2, 3, 4, 8 and 24, with step 12 inserted before 24 for the two-time designs. Array indices start at zero.

| Records and plans | Contents |
|---|---|
| development/plans/history_ids.json | Sixteen panels with known change time. |
| development/plans/pair_ids.json | Eight development panels with two candidate times. |
| confirmation/plans/pair_ids.json | Eight new panels used for the fixed-budget comparison. |
| cal, paircal | Nominal logits in `ref` and calibration paths for the negative and positive coordinate changes, in that order. The two-time design uses three early axes then three late axes. |
| test | Six directions per panel. The first axis of `truth` indexes radii 0.04 then 0.01. |
| pairplan | Probe choices, perturbation directions and derived calibration quantities. |
| pairtest | Nominal scores and paired outcomes. Development uses designed then random pairs at both radii. Confirmation uses designed, random and static-probe pairs at 0.01 only. The same-time design reuses the first pair. |
| refined | Two rounds of residual corrections on the development pairs at radius 0.01. |

Calibration uses the entire nominal recipe and future evaluation articles on known perturbations. The held-out responses measure errors on the unknown perturbations. Estimation here is conditional on access to calibration runs.

## 4. Find secondary analyses

- In `development/tables/`, `forecast.csv`, `panels.csv`, `summary.csv` and `bootstrap.csv` give the known-time designs, outcomes, aggregates and paired panel resampling intervals. The three `extra_*` tables cover alternative calibration, two-reading competitors and earlier horizons. `affine.csv` gives the error floor for affine decoders of two readings on the finite test set.
- `joint.csv` describes designed and random pairs. `warning.csv`, `warn_error.csv` and `warn_summary.csv` cover an exploratory warning based on calibration. `refine.csv` records the random pair, original design and two corrections at iterations −1, 0, 1 and 2. `timing.csv` tests other probe times.
- `development_checks.csv` gives the exploratory budget window and the contrast rounding check. A row is feasible from its minimum through, but excluding, its maximum. The seven successful development panels shared a window of approximately 0.00005958 to 0.00006222. The selected 0.00006 budget was then held fixed on the eight new panels. For the four corrected pairs with equal rounded readings and a distinct sixth reading, all 300 unselected readings distinguished the pairs.
- `confirmation/tables/bounds.csv` holds all 128 comparisons. The primary condition was chosen before these eight runs. Checksums in `reference_digests.json` verify file integrity. They cannot establish an external preregistration date.

