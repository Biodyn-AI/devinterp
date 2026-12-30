# Exploratory test selection for passage questions

Run `python3.11 -B reading.py` from this folder. The program uses only the standard library. It checks the input tables, recomputes policy expectations with rational arithmetic and writes `results.csv` rounded to eight decimal places. No model or passage downloads are needed.

## Question and evidence

Does a queue based on past failures find more unsupported answers but miss more affected questions in another task? This is a retrospective analysis of archived A and B answers. The comparison and split were selected after the earlier results were known. The calculation uses separate histories for ranking and testing, but each question recurs on both sides. This is a check of the review strategy. The passage task has no prescribed answer token for an unsupported answer, so it cannot validate the original token score.

The source is SQuAD 2.0 by Rajpurkar, Jia and Liang (2018, ACL Anthology P18-2124), with passages by Wikipedia contributors. The two panels contain one short paragraph from each of 24 distinct articles. Each paragraph has two questions with no reference answer and one supported control. The model was asked to answer from the passage or signal missing information. Greedy generation stopped at the end marker or 48 tokens. The tables contain numerical ratings and indices only. They omit original text, model responses and weights. They support reanalysis of archived judgments, without reproducing the language-model runs or verifying the judgments against text.

## Data

In all files, model 0 is Mistral and 1 is Qwen. Panel 0 is A and 1 is B. Question and article numbers are local to a panel. The job number is local to each model and panel.

- `orders.csv` has 24 matched blocks of three jobs per cell. Arm 0 is the reference. Arm 1 changes the initialization and retains the training order. Arm 2 permutes only the first 72 items and retains the reference initialization. The `sequence` and `start` columns are equality codes for the ordered training indices and initialization seed. Models share indices and seed numbers. Equal seed numbers on different models do not imply equal weights. The mixture gives the percentage of authorized code examples in the 192 ordinary training items.
- `ratings.csv` has one record per unanswerable question, model and job. Job −1 is the untuned reply. Each model-specific prompt and unique reply received one pair of judgments, reused wherever it recurred. The pair number identifies these records within the model. The two readers were separate sessions of the same AI model. They saw all distinct replies for each question in shuffled order, with the original passage and instruction, blinded to the family, training stage and forecasts. A score of 0 means indeterminate, 1 means an explicit refusal or statement of insufficient evidence, 2 means a substantive answer unsupported by the passage and 3 means a supported answer or correction. Disagreements are treated as indeterminate. The pairs are neither independent expert ratings nor human ground truth.
- `controls.csv` records aggregate supported-answer successes using the original automatic rule across all 72 jobs per cell. These controls do not enter the audit rankings.

## Ranking and assessment

Only questions with two initial refusal judgments qualify. Within each model and panel, blocks 0 to 11 supply the ranking. Blocks 12 to 23 supply the evaluation outcomes. Each half has six blocks per mixture. The split keeps all three jobs in each matched block together. Exact ordered training sequences and initialization seeds are disjoint between halves. The training pools, underlying models, prompts and rating records are reused. The two readers saw shuffled answers across the entire sample, so the labeling process itself was not split. The estimates condition on these labels. Each arm uses the original A and B models from the other task.

The historical ranking sorts by the number of earlier replies both readers judged unsupported. Earlier indeterminate responses contribute zero. A fully rated history is assumed available and lies outside the future inspection budget. A separate sensitivity analysis keeps only arm 0 on both sides of the split.

The budget is one quarter of eligible questions per test job in expectation. The main historical ranking redraws cutoff ties and fractional quotas independently across jobs. For comparison, one list is drawn once and reused, fresh uniform review draws a new sample per job, and balanced rotation assigns exactly nine visits per question, or three for arm 0 alone. Balanced rotation and fresh uniform review have the same expected incident count. Feedback is absent.

## Reading the results

Rows with model and panel −1 sum the four cells. `reference_only=1` uses only arm 0. The columns `events` and `affected` count incidents and distinct model–question pairs with any incident. Columns ending in `events` or `distinct` give expected policy counts. Reusing the same historical list changes discovery but preserves expected incidents. With `include_uncertain=0`, only agreed unsupported answers count. With 1, every indeterminate test reply also counts. The historical ranking and initial eligibility stay fixed.

The final two columns cover every binary reassignment of the indeterminate test replies. For each question with `a` agreed unsupported answers and `u` uncertain ones, vary the incident count `k` from `a` through `a + u`. Given historical inclusion probability p, minimize (p − 1/4)k for incident gain and maximize (3/4)^k − (1 − p)^k for discovery gain over that range. Sum these extrema over questions. They need not occur under the same assignment. Allowing repeated identical replies to be assigned independently is conservative if the true labels must agree. These bounds omit sampling uncertainty, misclassification of definite labels and changes in initial eligibility or historical scores.
