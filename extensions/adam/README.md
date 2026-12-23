# Three AdamW updates in Pythia-14M

## Rebuild the table offline

Run the following command in this directory with standard Python 3.11. It checks group sizes, then sums the count column over each group and outcome. The expected output is [validation.txt](validation.txt).

    python -B report.py counts.csv | diff -u validation.txt -

The 65 rows of [counts.csv](counts.csv) are nonempty combinations of task, parameter family, initial activity and outcomes in **both** logging conditions. The column `n` counts sampled coordinates. Each task contributes 32,768 observations from a single training trajectory. Coordinates within a trajectory are dependent. Outcomes at the two precisions are paired. Group rows in the printed table overlap.

- `task` identifies AG News (news), SST-2 (sst) or DBpedia 14 (db). The families are input embeddings, output embeddings and remaining parameters.
- `silent` means zero initial moments and three zero gradients. `new` means zero initial moments and at least one nonzero gradient. All other coordinates are `warm`. The table's active group combines new and warm. The `silent_activated` flag marks silent coordinates with a nonzero fourth gradient.
- The suffixes 64 and 32 describe logged **weights**. Training, gradient observations and the arithmetic after reading the logs use float64. The float32 condition rounds each weight snapshot before differencing.
- `rank` requires a smallest-to-largest singular value ratio of at least 1e-10 for the scaled two-by-two system. A zero matrix fails. `valid` additionally requires finite estimated moments and a nonnegative estimated second moment.
- `state` requires a valid solve with error below 0.01 times max(1e-8, |m|, √v), taking the larger absolute error in m and √v at the end of warm-up. `step` requires a valid solve with absolute error below 0.01 in the fourth adaptive step divided by the learning rate, excluding decay. This prediction uses the true fourth gradient. It tests the optimizer response conditional on that gradient.

[The design record](validation-plan.md) specifies clocks, seeds, scales and the objective. Parameter values, gradients, optimizer states, coordinate identifiers, tokenized sequences and source examples are omitted. Counts suffice for the published thresholds. New thresholds or alternative inversion rules require a fresh run.

## Rebuild from source

The optional commands below start in this directory in a Python 3.11 environment. Review the respective model and dataset terms before obtaining the files. The references are [EleutherAI Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m), [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv), [DBpedia 14](https://huggingface.co/datasets/fancyzhx/dbpedia_14) and [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2). The AG News URL points to a mutable branch. Require all seven original file hashes to match before continuing.

    set -e
    base="$PWD"
    work="$(mktemp -d)"
    raw="$work/raw"
    mkdir "$raw"
    python -m pip install -r ../../study/requirements.txt pyarrow==26.0.1 huggingface-hub==0.26.1
    model=https://huggingface.co/EleutherAI/pythia-14m/resolve/cf967c0a9a04383db6f7b1108d86b2962634b4ac
    for f in config.json generation_config.json model.safetensors tokenizer.json
    do
        curl -fLsS "$model/$f" -o "$raw/$f"
    done
    curl -fLsS https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv -o "$raw/news-train.csv"
    curl -fLsS https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/9abd46cf7fc8b4c64290f26993c540b92aa145ac/dbpedia_14/train-00000-of-00001.parquet -o "$raw/db-train.parquet"
    curl -fLsS https://huggingface.co/datasets/stanfordnlp/sst2/resolve/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data/train-00000-of-00001.parquet -o "$raw/sst-train.parquet"
    (cd "$raw" && shasum -a 256 -c "$base/SOURCES.sha256")

For previously obtained inputs, set `raw` to the directory holding these seven files, set `work` to a new scratch directory, and check the same hashes. No network access is required once the inputs and packages are available.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
    export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
    python test_validation.py
    python validation.py "$raw" "$work/counts.csv"
    python report.py "$work/counts.csv" > "$work/validation.txt"
    diff -u counts.csv "$work/counts.csv"
    diff -u validation.txt "$work/validation.txt"

[pools.py](pools.py) samples 8,000 DBpedia rows first. Each task then uses a seeded permutation and an equal quota per class, with whitespace normalization, the original task suffix and deduplication after tokenization. AG News, SST-2 and DBpedia yield 1,024, 1,024 and 1,022 sequences respectively. Of these, 1,024, 362 and 1,014 contain at least 16 live tokens. [validation.py](validation.py) draws 20 eligible rows per task, trains a fresh copy for ten updates and writes only the aggregate CSV. The two precision conditions share the same training run.

The release check used locally cached copies of these seven inputs. The reconstructed pools matched the original token IDs and masks. A fresh CPU replay reproduced the joint counts and every row of the table exactly. Numerical outcomes close to thresholds can change across hardware or library versions.
