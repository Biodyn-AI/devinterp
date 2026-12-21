# From paper results to code

The paper asks how early we can tell which task a network will learn first. A **milestone** is the first time a task meets its evaluation rule. The gap between two milestones measures the lead in training updates. Predicting that gap accurately and getting the entire order right are different tests.

Start in `replication/` and run `bash check.sh` to check the saved measurements. The [replication guide](../replication/README.md) gives installation instructions, commands to repeat training and array definitions. [figures.py](../replication/figures.py) generates all three figures from those measurements.

## An example you can trace by hand

In Fig. 3b, take the first checkpoint, the first training stream and queries 1 and 3. Only the evaluation questions change between the rows.

| Test panel | Query 1 | Query 3 | Gap, query 3 minus query 1 |
|---|---:|---:|---:|
| P1 | 104 | 108 | +4 updates |
| P2 | 108 | 92 | −16 updates |

The same sequence of weights yields opposite winners. [pair_check.py](../replication/pair_check.py) reconstructs these dates from [scores.npz](../replication/crossed/scores.npz). It also checks the results across all 96 starting models.

## Experiments with code to regenerate outcomes

| Paper | What to check | Source |
|---|---|---|
| §2.3, Fig. 1 | Two linear networks agree through two updates. Doubling the output layer's learning rate in both reveals opposite orders for the two endpoints of the constructed family. The 90 date pairs come from nine hidden coordinates, two rate choices and five step sizes. | [Design](../replication/switch/PLAN.md) · [Calculation](../replication/switch/witness.py) · [Dates](../replication/switch/dates.csv) |
| §3.3, Table 3, Appendix K | In the variable regime at scale 256, recomputing growth reduced mean absolute timing error from 504.91 to 9.58 updates. Both methods knew the realized future gains. With only their distribution the error was 44.97. Each of four settings has 768 starts. | [Forecast](../replication/branches/forecast.py) · [Simulation](../replication/branches/study.py) · [Scores](../replication/branches/scores.json) |
| §§5.3–5.4, Table 5 | The predictor learned from 256 historical runs. Across 128 new two-block starts the gap error fell from 18.07 updates with a common mean to 14.83 with four noisy losses at update 32. A linear model with 32 readings scored 14.75. The same predictors were also tested at 64 three-block starts. | [Plan](../replication/prefix/PLAN.md) · [Forecast](../replication/prefix/forecast.py) · [Scoring](../replication/prefix/grade.py) |
| §5.5, Table 6, Fig. 3 | At 96 further starts, each of two training streams was scored on both panels. Changing only the panel preserved the entire order in 43 of 192 comparisons, changed only ties in 56 and reversed a strict comparison in 93. Those reversals occurred at 62 distinct starts. | [Design](../replication/crossed/PLAN.md) · [Runner](../replication/crossed/run.py) · [Variance check](../replication/verify.py) |

In the four-query experiments, the third consecutive check at or above 85% accuracy sets the date. Evaluations occur every four updates from 32 to 168. A miss scores 172. Gap error is root mean squared error over six pairs. A complete order requires all six signs to match, including ties.

The four-reading forecast matched 19 of 256 complete orders. Two fresh continuations of the same checkpoint agreed in 15 of 128 pairs. The first count measures prediction accuracy and the second measures repeatability. The same checkpoint contributes multiple observations, so the analyses resample whole checkpoints. Strict reversal counts are retrospective.

## Earlier studies with saved evidence

| Paper | Available checks | Scope |
|---|---|---|
| §2.4, Table 1 | [Partial observations](../replication/partial/) | Two-factor row only. Under noise, spreading readings across updates gave a worse probability score than concentrating them at the endpoint, 2.512 versus 2.405. |
| §3.2, Table 2 | [Pythia protocol](../replication/one/PROTOCOL.md) · [Recount](../replication/verify.py) | 864 adapter trajectories. Exact matches among attained events were 383/421 and 255/427 at the two initialization scales. |
| §4.3, Table 10 | [AdamW replay arrays](../replication/adamw/) | Dense classifier experiment. Replay detected 69 of 70 reversals in 1,920 pairs with one false alarm. The eight-schedule transformer comparison in Table 4 is separate. |
| §4.4, Fig. 2, Table 13 | [Digit schedules and outcomes](../replication/behavior/) | The five-step rule reversed the winner as requested in 45/48 Optdigits starts, largely by delaying the rival. All 96 dates were missed on the 24 Kuzushiji-MNIST transfer starts. |
| Appendix E.3 | [Attention summaries](../replication/attention/) | Counts reconstructed from reported fractions measure agreement on the one-step monitor choice. Raw predictions are unavailable here. |

[check_tables.py](../replication/check_tables.py) recomputes selected entries in these comparisons and Table 3. The archive excludes third-party weights, raw benchmark examples and historical training pipelines for the earlier studies, including the language-model replay in Appendix N.5. The three-update theorem concerns linear regression under stated assumptions. The synthetic transformer experiments test how useful and repeatable the forecasts are in a different setting.
