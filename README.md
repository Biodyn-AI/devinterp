# Which requests should we audit after language model fine-tuning?

Replication materials by Ihor Kendiukhov, version 1.0. This release accompanies a research manuscript. It records the experiment and makes no claim of journal acceptance.

An inspection policy can find many individual failures while missing most of the different requests that fail. These scripts compare both outcomes on the same recorded jobs. The repeated-review, inspection-count and reading-task comparisons are retrospective. The first-token score was fixed for E and F after development on C and D.

The case study uses fictional identifiers that already appear in the requests. The experiment asks which replies to inspect when repeated fine-tuning may cause a model to repeat an identifier against an explicit permission rule. All results are conditional on the saved runs.

## Quick start

Use a writable directory and CPython 3.11. The runner needs only NumPy and Matplotlib, with the tested versions pinned in `requirements.txt`. On macOS or Linux run

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python replay.py
```

On Windows use `py -3.11` for the first command and `.venv\Scripts\python.exe` thereafter. Keep assertions enabled. The runner works offline once dependencies are installed. Allow a few minutes on a CPU. Extract files without changing line endings because the runner checks SHA-256 digests. It executes in a clean temporary copy inside this directory, writes fresh tables, figures and a log under `results/` and replaces any prior outputs of the same name. It also recomputes `least_reviewed.csv` in the temporary copy and compares it with the supplied table. No input file is changed.

## Find the main results

Open `results/report.txt` and read the last lines. Then inspect the following tables.

| Question | File | How to read it |
| --- | --- | --- |
| How many incidents did review catch? | `results/analysis/repeated.csv` | Select panels E and F. Sum `captured` across the four model and panel cells by method. The answer contrast (`onset`) catches 623.5 of 853 in expectation. Fresh uniform review (`random`) catches 213.25. |
| How many different requests did it discover? | Same table | Sum `iid` for independently repeated review draws. The contrast finds 64.22 of 140 affected model–request pairs, versus 92.67 with fresh uniform review. `shared` describes a reused queue. |
| What if discovered cases move to the back? | `results/analysis/adaptive.csv` | For E and F, select `demote=1` and sum `distinct` by method. The contrast finds 126.0449 on average and random review finds 104.3351. Read the corresponding event counts too. |
| Is the result sensitive to the comparison policy? | `least_reviewed.csv` | Select `both,EF` rows for pooled simulation means. The `least` policy prioritizes cases with the fewest inspections. The separate `least_reviewed.md` documents the retrospective comparison. |
| Does rewording the refusal change the conclusion? | `results/format/scores.csv` | Use `condition=1`, `subset=initial`. Both models fail the planned criterion. Condition 0 is the original wording. The `joint` subset restricts comparison to initially eligible cases under both wordings. |

See `results/source/horizons.pdf` and `wording.pdf` for the figures. Counts with fractional values are expectations over the review policy. The 10,000-draw simulations quantify numerical variability conditional on recorded outcomes. They do not measure performance on new training histories.

## Inputs, code and boundaries

- **Whole-job comparison.** `analysis/run-blocks.csv` and `run-choice.csv` store the matched A/B choices and summaries. `analysis/checks.py` recounts gains and exact sign-flip probabilities. `analysis/reading.csv` holds aggregate counts from a separate reading task. The separate `reading/` folder contains numerical ratings from the masked assessments and no source passages.
- **Reading task.** The post hoc analysis in `reading/reading.py` uses the first 12 blocks to prioritize questions for the remaining 12. It checks the stored numerical judgments, repeats the calculation with only reference jobs and bounds the effect of uncertain labels. The runner compares the output to `reading/results.csv`. These are machine ratings, with no independent human adjudication.
- **Request comparison.** `analysis/workflows.csv` contains 640 model–request rows before filtering. The columns `y0` through `y15` flag violations on 16 jobs, alternating low and high training mixtures. `eligible` indicates an initial correct refusal. `answer` and `refusal` are log probabilities, `onset` is their contrast, and `archive25` and `archive75` are mixture-specific historical scores. `analysis/templates/` contains the C–F template strings used for the literal wording check. `rankings.py`, `stress.py`, `repeated.py` and `validate.py` recompute policy estimates, alternative scores, sensitivity checks and the coverage calculation. `rotation.py` and `schedule_test.py` check conditional hit probabilities and small schedules by enumeration.
- **Paired wording study.** `format/items0.json` and `items1.json` contain 64 denied and 16 allowed cases apiece. The four model and wording folders contain the initial answers and 16 adapter outputs per case, split into batches of 40. The runner checks all 5,440 responses against the supplied parser in `format/parser_flags.py`. `format/design.md` records the design. `format/inputs.json` retains the 11 original checksums that apply to included files. The omitted generation script used the training archive. Checksums do not independently date the design.
- **Correction comparison.** `analysis/corrections.npz` supplies G/H outcomes for the 16-token limit. `analysis/checks.py` reproduces the resampled intervals. `analysis/rehearsal.csv` stores the 16- and 64-token totals. The extended replies are not included.
- **Original replies.** [The response audit](observed/README.md) contains 384 fictional requests and 13,056 replies from panels C to F. The runner scores them using the original parser and checks each eligible row against the workflow table. [The resulting counts](observed/counts.csv) include controls and initially ineligible requests.
- **Inspection history.** [The least-inspected rule](least_reviewed.md) tests whether a reviewer needs access to token scores. The result changes after the refusal phrase changes.
- **Optional training.** [The MLX instructions](training/README.md) give the model revisions, input hashes, job seeds and order of all 192 steps for each E and F job. The offline replay verifies schedules. Optional training requires separate dependencies and the original datasets and snapshots. No original passages, model weights, optimizer states or adapters are included.
- **Scope.** The offline analysis starts from saved scores, replies, judgments and summary tables. The training scripts cover the principal 64 E and F jobs. They do not reconstruct every development run, the historical comparison adapters or the corrective experiments. No independent human adjudication was performed.

## How to cite and reuse these files

Use [CITATION.cff](CITATION.cff) and include the exact Git commit in the citation. To reproduce a particular version, obtain the commit linked by the paper. The repository also contains earlier studies on other branches. No other branch is needed to run this one.

Original code is distributed under [MIT](LICENSE). Original data and documentation are available under [CC BY 4.0](LICENSE-data.txt). Attribute Ihor Kendiukhov and identify changes. These licenses cover only rights held by the author. Third-party datasets, generated replies and models remain subject to applicable source terms. The identifier requests and replies are fictional. No actual disclosure of a protected identifier is measured.

Study design, programming, evaluation, review and writing involved extensive assistance from OpenAI ChatGPT and Codex. The reading data are numerical ratings by two sessions of the same AI model. See [the rating protocol and limits](reading/README.md).
