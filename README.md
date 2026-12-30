# Predicting transformer outputs from training logs with missing example weights

Replication code and numerical records by Ihor Kendiukhov, version 1.0.

What can an observer predict if a training log omits the loss weights used in one batch? These experiments use a fully trainable Pythia-14M checkpoint and 6,144 distinct DBpedia 14 article identifiers. The observer knows the nominal run, including future batches, and calibrates on separate perturbations. No training speedup is assumed.

## Start with the numerical checks

Use Python 3.11 in a clean environment. Run from the repository root with a new output directory.

```sh
python -m pip install -r requirements-replay.txt
python -B run.py replay ../study-replay
python -B empirical.py confirmation
```

[Reproduction instructions](REPRODUCE.md) include source revisions, rebuilding the exact model inputs, retraining, seeds and a table dictionary. The first command installs dependencies. Both checks then run offline. To reproduce the plot, install Matplotlib 3.11.2 and run `python -B plot.py` from this directory. The script writes `Figure_1.pdf` from the saved numerical bounds.

## What to check

| Study | Units | Main comparison |
|---|---:|---|
| Known time | 16 panels | [Relative error](development/tables/summary.csv) at radius 0.01 fell from 21.74% to 6.54% for the median panel with a third score. The pooled error remained 48.68%. A planned scaling test failed. |
| Two possible times, development | 8 panels | [Development checks](development/tables/development_checks.csv) include a noise budget selected after inspection. Both a scaling test and a forecast tolerance failed. |
| Two possible times, fixed test | 8 new panels | [Bound comparison](confirmation/tables/bounds.csv) at total Euclidean noise 0.00006 passed on seven panels. Panel 2 failed the overlap condition. |

The primary comparison uses a pair constructed to be hard for **five specified scores**. On a passing panel, a fixed linear predictor using six has a smaller error bound on that pair than the unavoidable worst-case error of any predictor restricted to those five. Repeated budgets and controls on the same panel are dependent. No winning class changed on the 128 final evaluation articles. The selected pairs cannot measure the frequency of such ambiguities in ordinary training.

[Additional analyses](empirical.py) are exploratory. They test a different early prompt with the two possibilities disclosed, separate least-squares fits on random pairs, scalar and centered targets, and a tighter sufficient bound. The early prompt identified both possibilities in all eight panels. With random changes, five readings and separate fits gave 10.26% pooled relative error versus 12.25% for the joint linear inverse with six. These comparisons clarify the importance of the observer's prior information and choice of predictor.

## Provenance and reuse

The release contains original code, selected public row identifiers, digests and computed numerical records. Inputs can be reconstructed from their identifiers. The historical exclusion lists for unrelated experiments remain outside this release. The experiments were conducted on the same checkpoint and task design. The internal plans were not externally registered.

Cite the author, title, version, repository URL and exact commit used. [Citation metadata](CITATION.cff) is provided. Original software uses the [MIT license](LICENSE). Original numerical results and documentation use [CC BY 4.0](LICENSE-data.txt). Third-party rights remain with their respective holders. See [the source table](REPRODUCE.md) for links to the original dataset, model and tokenizer. No model weights, tokenized articles or article texts are included.
