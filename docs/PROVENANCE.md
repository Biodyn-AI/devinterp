# Data origin, access and reuse

Ihor Kendiukhov · University of Tübingen · December 2026

Version 1.0.0 preserves the 114 files of Online Resource 1 under [replication/](../replication/), including its [manifest](../replication/MANIFEST.sha256). The manuscript studies learning order. This repository distributes the underlying code and numerical records. It makes no claim of peer review or independent replication.

## What is in this release?

- The [rate-change study](../replication/switch/), [branch simulation](../replication/branches/), [four-query forecasts](../replication/prefix/) and [crossed evaluations](../replication/crossed/) use generated observations. Their code, experimental plans and saved measurements are included. For the last two studies, starting models differ and the assessment pools overlap.
- The [Pythia arrays](../replication/one/) contain derived measurements from 864 runs. The [digit files](../replication/behavior/) contain indices, schedules, summary outcomes and parameter changes. [Dense replay](../replication/adamw/), [partial observation](../replication/partial/) and [attention](../replication/attention/) contain selected numerical results. The [results map](RESULTS.md) lists the available comparisons and limitations.
- The files named `private-2.pt` and `private-3.pt` contain synthetic model and optimizer states at the forecasting cutoff. Their names indicate that these states were hidden from the predictor. Only load checkpoint files from a trusted source. Use the supplied restricted loader and verify the checksums first.
- The archived plans and seeds document the experimental design. Local hashes establish file integrity. They cannot establish an external timestamp. Some comparisons, including the breakdown of strict reversals and changes through ties, were computed retrospectively.

## Sources for earlier experiments

The archived numerical checks run offline once the dependencies are installed. Original benchmark examples and third-party model weights are excluded. The following links document inputs used in the paper. Access and redistribution are governed by the respective providers.

| Study | Original sources |
|---|---|
| Handwritten characters | [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) and [Kuzushiji-MNIST](https://github.com/rois-codh/kmnist) |
| Pretrained adapter measurements | [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m), [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m), [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv), [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) and [DBpedia](https://huggingface.co/datasets/fancyzhx/dbpedia_14) |
| Other comparisons in the paper | [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine), [UCI Human Activity Recognition](https://doi.org/10.24432/C54S4K), [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html), [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html) and [GPT-2](https://huggingface.co/openai-community/gpt2) |
| Language-model replay in Appendix N.5, outside the released experiments | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) |

## Rights and citation

Copyright © 2026 Ihor Kendiukhov. Original software, tests, scripts, environment files and workflow code are distributed under the [MIT License](../LICENSE). The original research data, generated measurements, synthetic checkpoints, experimental plans, plots and documentation are distributed under [Creative Commons Attribution 4.0 International](../licenses/CC-BY-4.0.txt). Those licenses apply only to material the author can license. Third-party works and trademarks remain subject to their own terms.

When reusing the research data or documentation, credit Ihor Kendiukhov, identify the [version](https://github.com/Biodyn-AI/devinterp/tree/v1.0.0), link the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) and describe any changes. Keep the copyright and MIT license notice with copies of the software. Machine-readable citation information is in [CITATION.cff](../CITATION.cff).

## Use of AI

OpenAI Codex was used extensively to develop mathematical arguments, design and run experiments, write code, analyze results and draft documentation. This included autonomous work on proofs and interpretations. Figure code renders the saved numerical records. Recomputations using the same tooling are internal checks.
