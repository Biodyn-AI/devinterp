# Optional CPU retraining

This folder reconstructs the inputs and reruns the two Pythia experiments that use three consecutive training updates. It covers 36 double-precision runs, 12 single-precision runs and eight Pythia-14M continuations. The ordinary replay in the parent folder takes much less time. The older 80-step probe experiment, SST-2 reset comparison and rotary attention tests are outside the scope of this trainer.

## Start with the inputs

Run the following commands from the supplement root. Use a separate Python 3.11 environment because training and replay used different NumPy versions. On Windows use the corresponding executable in the virtual environment's Scripts directory.

```sh
python3.11 -m venv ../training-env
../training-env/bin/python -m pip install -r training/requirements.txt
../training-env/bin/python -B training/inputs.py ../cache --download --models 14m 70m
```

This last command requests the original source files and model revisions from public repositories. Third-party terms apply. For offline use, place local files in the cache according to the paths in `sources.json` and omit `--download`. Omitting `--models 14m 70m` checks the three corpora and two tokenizers alone. Both tokenizers are required even for a single run. The code checks file hashes before reading the inputs. If a download changes, find a copy with the recorded checksum.

Each entry in `batches.json` gives zero-based row numbers in the original training split, in chronological order. The DBpedia IDs refer directly to the complete Parquet file. The AG News CSV has no header, so row 0 is the first article. The precision entries also give the positions in the smaller historical training pools for matching the saved measurements. The original sampling and deduplication steps are fixed by these lists. The script reconstitutes those exact inputs without repeating the search for examples. Neither raw articles nor token arrays are in the distribution.

- The 24 precision draws each contain 12 two-example batches. Both model sizes use the same draw. The script uses the Pythia-14M tokenizer and the first 16 tokens of each text with its task cue appended. Short sentences may include part of the cue. Odd seeds turn clipping on. The coordinate sample uses the draw seed plus 1,000 in the model's parameter order.
- The eight continuations use a different preparation procedure. The script unescapes HTML, normalizes Unicode and spacing, replaces backslashes with spaces and tokenizes with the Pythia-70M tokenizer. It takes 32 tokens before adding the cue and verifies label order. Each panel has 32 four-example batches followed by 16 held-out examples.
- Each SHA-256 digest covers consecutive little-endian 64-bit integers in row-major order. It includes the four label token IDs after the examples for a continuation. A mismatch stops the run. All 32 input digests and the 1,152 distinct continuation prefixes must pass before training.

## Rerun a subset or the full study

Use an unused output path for each invocation. For a small FP64 and FP32 check with one complete continuation, run

```sh
../training-env/bin/python -B training/train.py ../cache ../smoke --run 14m-sst-122110 --run 14m-news-132011 --run panel32
```

For all 56 runs, use

```sh
../training-env/bin/python -B training/train.py ../cache ../rerun
```

The trainer uses local files, runs one job at a time and updates every parameter. Allow several GB of RAM and substantially more time than for statistical replay. The model weights are loaded afresh for each run. Each continuation branches six times from the same checkpoint and recomputes subsequent gradients. The code uses the inverse from `analysis/precision.py` and derives the weight measurements with `analysis/channels.py`. It discards the absolute weight snapshots.

After each run the program writes a numerical record and compares every field with the supplied record. It lists any fields that differ. Processors and numerical libraries can affect the results. A complete run also executes the three scoring programs against the new records. Compare `analysis/precision.csv`, `analysis/native.csv` and `continuation/scores.csv` in the output folder with the corresponding tables under `results/` after statistical replay. A subset produces only the selected NPZ files and comparisons. A shared environment and matching rerun establish repeatability on those inputs. Generalization to new data and independent replication require additional tests.
