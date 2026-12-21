# What can a training history predict?

**Observability and the order of neural learning**

Ihor Kendiukhov · University of Tübingen

[![Replication checks](https://github.com/Biodyn-AI/devinterp/actions/workflows/replication.yml/badge.svg)](https://github.com/Biodyn-AI/devinterp/actions/workflows/replication.yml) · [Results and code](docs/RESULTS.md) · [Reproduction guide](docs/REPRODUCING.md) · [Data sources and licenses](docs/PROVENANCE.md) · [Citation](CITATION.cff)

Can a short record of training tell us which task a neural network will learn first? This repository contains the research software and numerical evidence for the paper. It lets you investigate two different sources of uncertainty. Early measurements can hide a difference between the models. Even for a fixed model, the examples chosen for evaluation can change which task appears to finish first.

For example, consider one training run from the four-query study. On the first test panel, query 1 reached its target at update 104 and query 3 at 108. On another panel, their times were 108 and 92. **The same weights gave opposite winners.** You can reproduce this example and the complete comparison from the saved measurements.

## Quick start

Use Python 3.11 on macOS or Linux with Git, Bash and `shasum`. Only NumPy is needed for the numerical checks. They use the included data and run on CPU.

```bash
git clone https://github.com/Biodyn-AI/devinterp.git
cd devinterp
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r environments/checks.txt
(cd replication && bash check.sh)
```

The command verifies the file hashes and recomputes selected results. Look for the following values in the output.

| Question | Result | Where to check |
|---|---|---|
| Can four early loss readings predict the gaps between learning times? | On 128 two-block starts the error fell from 18.07 to 14.83 updates relative to a common historical mean. A linear model with 32 readings scored 14.75. | [Table 5](replication/pair_check.py) |
| How often did two continuations agree on the entire four-task order, including ties? | 15 of 128 pairs agreed. | [Section 5.4](replication/pair_check.py) |
| How often did changing only the test panel reverse a strict comparison? | 93 of 192 comparisons across 96 other checkpoints. The 93 reversals came from 62 distinct checkpoints. | [Figure 3](replication/figures.py) |
| Did choosing a training schedule work equally well on a second benchmark? | The schedule put the requested task first in both directions at 45 of 48 digit starts. It failed at all 24 transfer starts. | [Figure 2 and Table 13](replication/check_tables.py) |

The observation-count theorem concerns a specified class of linear networks. The transformer experiments use small synthetic tasks to study forecast accuracy and repeatability. They do not establish a general three-update rule for transformers.

## Explore the evidence

| Path | Contents |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | Paper sections and tables mapped to code, data and assumptions |
| [docs/REPRODUCING.md](docs/REPRODUCING.md) | Commands for the 41 tests, three figures and four controlled studies |
| [replication/](replication/) | The unmodified contents of Online Resource 1, including study plans, predictions, measurements and checksums |
| [replication/README.md](replication/README.md) | Array definitions, forecast inputs and the scope of each study |
| [environments/](environments/) | Separate dependencies for quick checks, plots and three-branch simulation |
| [docs/PROVENANCE.md](docs/PROVENANCE.md) | Data origins, exclusions, AI use and reuse terms |

**Scope.** The rate-change calculation, three-branch simulation and two four-query experiments include regeneration code. Selected earlier results can be checked from stored measurements. The repository excludes raw third-party datasets, pretrained model weights and the full training pipelines for the earlier experiments.

## Citation and reuse

Cite the software and data version you used. The [citation file](CITATION.cff) supplies the author, version and repository address. For the original release, use the following citation.

> Kendiukhov, I. (2026). *What can a training history predict? Observability and the order of neural learning* (Version 1.0.0) [Research software and data]. [Biodyn-AI/devinterp](https://github.com/Biodyn-AI/devinterp/tree/v1.0.0).

The original code uses the [MIT License](LICENSE). Original data and documentation use [CC BY 4.0](licenses/CC-BY-4.0.txt). See the [attribution and third-party terms](docs/PROVENANCE.md).

To report a discrepancy, [open an issue](https://github.com/Biodyn-AI/devinterp/issues) with the version or commit, operating system, Python and package versions, command and first failing check. Please omit credentials and private data.
