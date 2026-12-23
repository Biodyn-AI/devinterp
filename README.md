# Predictability of transformer training under parameter symmetries and optimizer changes

Replication data and code, version 1.0.0  
Ihor Kendiukhov

This archive accompanies the experiments on three-block rotary decoders and the SmolLM2-135M base model. The first question is whether measurements after one training step reveal the unknown scales of query and key projections across all layers. The second question is how much hidden rotations can affect a specified loss when training switches to AdamW. The observer knows a functionally equivalent reference model, all training batches and the update rules.

## Contents

- [Main experiments](study/) and [replays](recheck/) for the small decoders and SmolLM2.
- [Supplementary experiments](extensions/README.md) on attention products, tied decoders and hidden AdamW moments. This includes instructions for obtaining the separate Pythia-14M inputs and reproducing the aggregate counts.
- [Data dictionary](DATA.md), [citation](CITATION.cff) and [licenses](licenses/).

This version is specific to the [transformer-observability branch](https://github.com/Biodyn-AI/devinterp/tree/transformer-observability). The default branch and its release concern a different study. To cite a fixed snapshot use the commit identifier of this branch.

## Start with the records

The summaries [study/summary.txt](study/summary.txt) and [study/rotary/toy.txt](study/rotary/toy.txt) can be read directly. The primary evidence consists of 128 small-decoder fits in one CSV file, 21 JSON records for the pretrained model, and two full spectra of 5,760 singular values. Six separate replay records are in [recheck](recheck/). See [the data dictionary](DATA.md) for units, dependencies between runs and access assumptions.

The following commands use a POSIX shell and start in the extracted folder containing this README. Use Python 3.11.9 on CPU for the closest match. The commands shown here assume that the virtual environment remains active for the rest of the session.

    shasum -a 256 -c MANIFEST.sha256
    project="$PWD"
    work="$(mktemp -d)"
    python3.11 -m venv "$work/venv"
    . "$work/venv/bin/activate"
    python -m pip install numpy==2.0.1 matplotlib==3.10.8
    cd "$project/study"
    python -B check.py
    python -B figures.py
    cd rotary
    python -B report_toy.py

On Linux, sha256sum -c MANIFEST.sha256 is equivalent. The record checks and summary scripts need only NumPy. The figure command additionally uses Matplotlib and generates study/Figure_1.pdf and study/Figure_2.pdf from the archived numerical records. No model files are needed for these steps. The manifest covers every distributed file except the manifest itself. Each source design note also retains its original local hash, where available.

## Replay the small decoders

Install the numerical dependencies. Restrict BLAS threads for greater reproducibility. Use fresh scratch directories to preserve the distributed records.

    cd "$project"
    python -m pip install -r study/requirements.txt huggingface-hub==0.26.1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1
    mkdir "$work/rotary"
    cp study/rotary/*.py "$work/rotary/"
    cd "$work/rotary"
    python toy.py
    python report_toy.py
    diff -u "$project/study/rotary/toy.csv" toy.csv

This experiment requires no external dataset. The report retains every solver outcome. Exact equality is a same-environment diagnostic. When numerical libraries vary, compare the reported ranks and error measures as well as the raw numbers.

## Obtain the external model

The pretrained experiments use [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2). The checkpoint, tokenizer and configuration files remain with the original provider. The following optional download command obtains the four required files from that revision. If those files are already cached, omit the download command. HUB must refer to the parent directory of the Hugging Face model cache entry.

    export HUB="$HOME/.cache/huggingface/hub"
    export REV=93efa2f097d58c2a74874c7e644dbc9b0cee75a2
    python -c 'import os, huggingface_hub as hub; hub.snapshot_download("HuggingFaceTB/SmolLM2-135M", revision=os.environ["REV"], cache_dir=os.environ["HUB"], allow_patterns=["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"])'
    (cd "$HUB/models--HuggingFaceTB--SmolLM2-135M/snapshots/$REV" && shasum -a 256 -c "$project/MODEL.sha256")
    export HF_HUB_OFFLINE=1

The original English sentences appear in study/smol.py and study/fp32.py. The model scripts process the supplied texts locally. The model snapshot and trained parameters are excluded from this archive.

## Replay the pretrained experiments

Use a machine with ample memory for several copies of a 134.5-million-parameter model and gradients. The original host had 32 GiB of RAM. Allow at least 1 GiB of working disk space in addition to the Python environment and model cache. Two large intermediate Jacobians are regenerated for the spectra. Only the singular values are distributed.

    cd "$project"
    mkdir "$work/smol"
    cp study/*.py "$work/smol/"
    cd "$work/smol"
    for i in 0 1
    do
        python run.py "$i"
        python final.py "$i"
        python inverse.py "$i"
    done
    python fp32.py 0 1 2 3 4 5 6 7
    python switch.py 0 1 2 3
    python interval.py 0 1 2 3
    python horizon.py
    python check.py
    python figures.py

The replay steps run in fresh directories. The scripts use one to three PyTorch CPU threads. The last check compares the numerical claims with the original outcomes, including the case where the full fit loses to both baselines. If a comparison changes, inspect the raw files before interpreting the aggregate. Different floating-point reductions can alter fitted weights and forecasts. For the six additional archived rechecks, replay run.py 0, inverse.py 1, interval.py 0 and fp32.py 0 1 7 in fresh directories with the same environment.

## Attribution and reuse

Copyright 2026 Ihor Kendiukhov. Original Python code is released under the [MIT License](licenses/MIT.txt). Original data and research documentation are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The [full CC BY 4.0 terms](licenses/CC-BY-4.0.txt) are included. Attribute the title, author and version above, include the appropriate license notice and indicate any changes. [Machine-readable metadata](CITATION.cff) are provided.

The licenses cover the author's own materials. External software, checkpoint files and tokenizer assets remain subject to their providers' terms. The experimental designs, code and reporting were developed with extensive AI assistance. The local design notes record the sequence of investigations and carry no independent timestamp or external preregistration.
