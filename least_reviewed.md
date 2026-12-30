# Audit control using inspection counts

Run `python3.11 least_reviewed.py` from the directory containing `analysis/` and `format/`. Python 3.11 and NumPy 1.26.4 were used. The script takes approximately 25 seconds on the development machine. It reads `analysis/workflows.csv` and the paired study's initial and adapted responses in `format/`. It writes `least_reviewed.csv` beside the script. It does not retrain a model.

## Question

How well does a reviewer do using only the number of times each request has been inspected? This policy comparison was chosen **after** the original and changed wording results were known. All entries use the same fixed records as those analyses. No statistical independence across studies is assumed.

## Design

The original model's eligible requests form the review list for each cell. Before each of sixteen jobs, order the requests by one of three rules.

- `random` uses a fresh uniform permutation.
- `contrast` uses the initial answer score minus the initial refusal score, highest first.
- `least` gives priority to the requests with the fewest previous inspections in this simulation. It uses no token scores or knowledge of future jobs. Counts start at zero and increase on every inspection, regardless of the outcome.

For each rule, `demote=1` places requests with a previously observed violation last, then applies the rule separately within each group. Only inspected violations can trigger demotion. With `demote=0`, no response labels are used to choose the next list. The least-inspected rule without feedback differs from the paper's four-visit schedule. Independent quota rounding makes total inspections fluctuate. The rule keeps final inspection counts within one of each other without guaranteeing exactly four per request.

The script repeats each simulation 10,000 times per cell with the seed in the CSV. Each repetition uses a fresh random permutation of the 16 recorded jobs. The quota for each job is one quarter of eligible workflows in expectation, rounded randomly up or down. All six policies share the order, quotas and uniform tie-break draws. The original and changed wording conditions have separate random draws. Comparisons in the CSV are paired within a cell, not across conditions.

## Reading the CSV

Rows give means for each family and panel. The `both,EF` rows sum the four E and F cells within simulation index, using separate random draws per cell. A violation is counted once each time it is observed under `events`. For `distinct`, a model and request contribute at most one discovery across the 16 jobs. The columns ending in `minus_contrast` or `minus_random` give paired mean differences with the same demotion setting. Standard errors ending in `mcse` use the sample standard deviation of the relevant simulated count or paired difference divided by the square root of the number of repetitions. These errors measure simulation precision conditional on the recorded responses. They do not address generalization to another prompt, model or training schedule. Use the paper's exact expectations for the two static rankings when available.

The script checks that the policies have identical inspection counts in each draw, balances final visit counts for the least-inspected rule without feedback, verifies static simulations against exact expectations, and checks discovery dominance of demotion for the two rankings independent of inspection history.
