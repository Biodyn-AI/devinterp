# Recovering AdamW moments from three consecutive updates

Replication files by Ihor Kendiukhov. Use the adamw-reconstruction branch of [Biodyn-AI/devinterp](https://github.com/Biodyn-AI/devinterp/tree/adamw-reconstruction). This package runs offline on a CPU once the three Python dependencies are installed. It reconstructs sampled optimizer moments, scores saved continuations and checks small mathematical examples. It contains no pretrained checkpoint, raw reading passages or independent replication.

## Quick start

From the extracted directory use a writable local folder and CPython 3.11. The tested versions are pinned in `requirements.txt`. On macOS or Linux run

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python replay.py
```

On Windows use `py -3.11` for the first command and `.venv\Scripts\python.exe` thereafter. Keep assertions enabled. Use a binary-preserving extraction of the archive. The runner verifies SHA-256 digests, runs in a fresh temporary directory inside the package and writes a report, figure and tables under `results/`. No original input is changed. Each run replaces any previous output of the same name. Allow a few minutes on a laptop. The only network-dependent step is installing the dependencies, which can also be supplied locally.

## What to check

- The runner checks five scalar examples of the observation-error bound and compares the recomputed CSV byte for byte with [the supplied table](bounds/bounds.csv). See [instructions and definitions](bounds/README.md). These examples use exact gradients and decimal rounding of observations. They give no bound for rounding inside a training algorithm.

- `results/report.txt` ends with verified totals. In the 12 native FP32 runs, the logged directions recover 112,461 of 115,575 sampled active coordinates. The matched weight differences recover 60,852. The denominator excludes silent and newly active coordinates. Near a numerical cutoff, small differences across linear algebra libraries are possible. The runner displays the actual counts and allows up to three deviations per aggregate precision cell.
- `results/analysis/precision.csv` and `native.csv` give one record per run, method and activity group. `n` is the group size, `rank` counts usable systems, `valid` counts feasible finite estimates, `success` counts estimates within the 1% criterion, and `response` counts next-direction agreements with the next gradient given. Pool numerators and denominators before computing percentages. Rejected estimates remain in the denominator.
- `results/continuation/scores.csv` compares the complete paths over 13 further updates. The expected totals are 126 of 128 for the direction method, 116 for matched weights and 64 for the last-direction baseline. The `accepted` column counts coordinates that passed the inversion checks before fallback. `results/source/replay.pdf` plots the precision and continuation comparisons.
- The separate 48-step test uses disposable optimizer copies. See the [original local design](analysis/endpoints-plan.md), with the registration label clarified. The script [endpoints.py](analysis/endpoints.py) checks choice errors at step 48 from the starting and final four-way logits in endpoints.npz. The two fixed probes miss 1 of 384 choices in FP32 and 21 after rounding the readout to bfloat16. Only 45 reference choices changed. The stored logits cover the endpoint comparison, without intermediate checkpoints or training inputs.
- `results/analysis/paths.csv` concerns a separate experiment that probes copies of the optimizer. The two-probe method matches 76 of the 83 repeatedly changing paths exactly. This missed the 95% target. The experiment involves stronger access than passive observation.
- `analysis/history.py` recounts the two-update ambiguities at high precision from the rows in `history.npz`. `linear/check.py` tests the rank formula on generated matrices over a finite field. `rotation/check.py` checks the reported ratios against saved loss summaries. Numerical checks do not prove the theorems.

## Inputs and limits

The precision files in `analysis/logs/` and `analysis/native/` cover 36 FP64 runs and 12 FP32 runs. The filenames encode model size, task and seed. Each file has 16,384 sampled coordinates. The first three rows of `gradients` and direction observations are used to solve the inverse. The fourth row supplies a separate next-response check. The arrays `m0` and `v0` are incoming moments used to score recovery. The inverse receives no reference moments. The remaining fields describe learning rates, row indices in the study pools, clipping and observed norms. Indices need the original pools to reconstruct a training batch.

Absolute weight snapshots are excluded. The supplied channels already contain increments calculated from those snapshots. `analysis/channels.py` gives the exact preprocessing function. It uses W64 for original FP64 snapshots, W32 for FP32 snapshots with double-precision decay arithmetic, shrunk for matched FP32 shrinkage, and delta for the simulated net-step record. The D32 method reads `u` rounded to FP32. The runner recomputes the scaled linear inverse and its scores from these observations. It cannot independently derive those increments from the omitted snapshots.

The continuation files `panel32.npz` through `panel39.npz` contain starting and future logits, loss traces, label identifiers and accepted counts. The file `analysis/paths.npz` contains the separate controlled trajectories. The runner scores trained outputs. The optional trainer below reproduces the inputs for the 48 precision runs and eight continuations. The older controlled probes and auxiliary examples remain replay studies. The design notes in `analysis/experiment.md`, `analysis/actual-design.md` and `continuation/plan.md` describe the local plans. A workspace identifier was removed from the continuation note. The digest manifest checks this distribution and provides no evidence of when a plan was written.


## Optional retraining

[Training instructions](training/README.md) cover the 36 FP64 and 12 FP32 precision runs and all eight passive continuations. Use the separate environment described there. The code verifies public input files and reconstructs the exact examples from row identifiers. It needs no other project branch. On the original computer the 56 reruns matched the supplied numerical arrays exactly. These reruns used cached sources and three batches of jobs with the same model revisions, examples and seeds. They test repeatability, without adding observations to the study.

## Provenance and reuse

Cite Ihor Kendiukhov (2026), *Recovering AdamW moments from three consecutive updates. Replication data and analysis code*, version 1.1, with the exact commit. See [CITATION.cff](CITATION.cff). The original scripts are available under the [MIT license](LICENSE). Original data and research documentation use [CC BY 4.0](LICENSE-data.txt). Third-party software, data and models retain their own terms. Obtain external inputs from their providers as described in the training instructions.

An earlier [three-update pilot](https://github.com/Biodyn-AI/devinterp/tree/d755ae053f44a168059239a6abaee5a5ff21a197/extensions/adam) by the same author tested an inverse using weight histories. The new precision panels exclude the pilot examples. Each of the 24 draws is shared between model sizes. The 12 native runs use different examples from the 36 double-precision runs. The eight continuations use a separate design. Counts of coordinates or tasks within one run should not be treated as counts of independent trials.

The [earlier linear example](https://github.com/Biodyn-AI/devinterp/blob/1998f2af1f6a99189002d710c40d0ba50ddcb2a2/docs/RESULTS.md) and [rotary study](https://github.com/Biodyn-AI/devinterp/blob/d755ae053f44a168059239a6abaee5a5ff21a197/DATA.md) also predate this package. The nine rotary JSON files are unchanged numerical records from Ihor Kendiukhov's earlier release (CC BY 4.0). Their reanalysis and the linear checks support the supplementary examples.
