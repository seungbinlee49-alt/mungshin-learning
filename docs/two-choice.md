# Two-choice evaluation of the final logistic model

We reused the 15 saved logistic models without retraining or changing their settings. Training averages three photos; **evaluation uses single photos**. The original five-fold × three-seed splits and three cyclic photo routes are retained.

| Evaluation | Accuracy | Random expectation |
|---|---:|---:|
| Actual dog vs one other test dog, averaged over 39 distractors separately | 67.66% | 50% |
| Actual dog vs each of the nine distractors in the original 10-candidate task | 68.07% | 50% |

The main result is **67.66%**. Within each outer test fold’s 40 relationships, the actual dog is compared with each other dog separately. This averages 39 distinct two-choice problems; it is not accuracy for choosing among 40 dogs at once. Ties count as 0.5.

This is the expected accuracy when uniformly choosing one distractor from the test pool. It neither selects a favorable distractor nor converts the 10-candidate accuracy arithmetically.

The 1,800 single-photo queries yield 70,200 two-choice comparisons. There are still only 200 independent relationship units, not 70,200 independent participants. After averaging repetitions within relationships, the conditional bootstrap 95% interval is 65.05–70.22%. Models are not refitted in each bootstrap replicate, and intervals do not adjust for earlier exploration.

The original 10-candidate Top-1 22.22% and Top-3 53.89% were reproduced and matched the existing metrics across all 1,800 queries. Different candidate counts and difficulty prevent interpreting two-choice results as a direct performance improvement.

This differs from choosing between sheets containing two sets of human–dog pairs, or finding a complete one-to-one assignment between two people and two dogs. It also does not rule out photographic source cues in HSV.

Code: `final_logistic_two_choice.py`. Detailed results are in `runs/final_logistic_two_choice_v1/`: summary.csv, query_results.csv, pair_results.csv, by_seed.csv, and checks.json. The experiment is complete.
