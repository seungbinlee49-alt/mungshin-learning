# Final model comparisons under a unified protocol

This comparison replaces earlier tables using 19 negatives and inner hyperparameter selection. All classifiers, training sizes, and photo counts now share one protocol. Values are Top-1 / Top-3 (%).

## Main findings

- The selected logistic model was reproduced: 22.22/53.89% with single-photo evaluation and 26.67/61.50% with three-photo mean evaluation, using 160 training pairs and three training photos.
- Linear SVM and RankSVM were similar. RankSVM reached 22.33/54.06% in single-photo evaluation. Its three-photo result, 27.17/60.17%, has slightly higher Top-1 but lower Top-3 than logistic regression; it does not establish superiority.
- More training photos did not improve every metric monotonically. Logistic three-photo mean evaluation changed from 27.67/58.33% with two training photos to 26.67/61.50% with three.
- Increasing training photos from one to three changed logistic single-photo results from 21.06/50.28% to 22.22/53.89%. Holding three-photo training fixed and increasing evaluation inputs from one to three changed 22.22/53.89% to 26.67/61.50%. These are different effects.
- With three-photo training, increasing training relationships from 40 to 160 improved logistic single-photo results from 17.39/44.70% to 22.22/53.89%, and three-photo evaluation from 18.50/47.89% to 26.67/61.50%. This curve does not guarantee performance at 300 pairs.

## Shared fixed settings

- Global HOG + multi-scale LBP + HSV (2,724 dimensions), plus aligned eye LBP20. Preprocessing, scale, coordinates, and per-photo fusion are fixed.
- Average selected 1/2/3 training photo features → separate human/dog PCA8 fitted on training data → L2 → cross-products64.
- All classifiers use **all training negatives**: n positive and n(n−1) negative pairs. Each class has total weight 0.5, summing to 1.
- The weighted StandardScaler is fitted on the same training pairs. Scaler statistics are checked for equality across the four classifiers in every condition.
- Logistic, Linear SVM, and RankSVM use λ=0.01. RBF-SVM uses C=1,000, gamma=scale, with weights summing to 1. No inner selection or setting changes after outer evaluation are used in this comparison.
- Equal regularization numbers do not imply equal model capacity across different losses. This is a fixed-setting comparison, not extensive optimization of each classifier.
- RankSVM uses symmetric positive-minus-negative differences for the same owner, without an intercept and with total weight 1. Its source relationships, negatives, features, and pair scaler are identical to the other models.
- Treat 200 relationships as independent sets. Retain fixed five-fold × three-seed splits, 40 test relationships per fold, and the same 10 candidates in every condition.
- Training uses the original path0 selection. Single-photo evaluation averages metrics across three cyclic routes. Three-photo mean evaluation scores averaged vectors once. Both evaluation modes apply to every training photo count.
- Training sizes are 40/80/120/160 relationships. Smaller sizes use three shared nested permutations and the same subsets across models. The repeated 160-pair subset is fitted once.
- For two dog photos with invisible eyes, replace only the eye vector with the corresponding role’s valid selected **training-photo** mean. Retain the relationship and global features.

## Classifier × training photo count — single-photo evaluation

160 training relationships per fold. Evaluation uses one photo per subject per score.

| Model | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| Logistic regression | 21.06 / 50.28 | 22.11 / 52.50 | 22.22 / 53.89 |
| Linear SVM | 20.72 / 49.72 | 22.11 / 52.17 | 21.72 / 53.61 |
| RBF-SVM | 18.11 / 47.67 | 20.28 / 50.50 | 20.56 / 51.39 |
| RankSVM | 20.78 / 50.39 | 22.50 / 53.22 | 22.33 / 54.06 |

## Classifier × training photo count — three-photo mean evaluation

Evaluation uses three photos in every training condition, unlike evaluation using the same photo count as training.

| Model | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| Logistic regression | 22.00 / 55.17 | 27.67 / 58.33 | 26.67 / 61.50 |
| Linear SVM | 22.50 / 54.83 | 27.67 / 58.00 | 26.50 / 61.50 |
| RBF-SVM | 21.83 / 52.33 | 25.83 / 59.00 | 25.67 / 58.50 |
| RankSVM | 22.33 / 54.67 | 27.50 / 57.17 | 27.17 / 60.17 |

## Training-size curve — Logistic regression, single-photo evaluation

| Training relationships | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| 40 pairs | 15.46 / 41.94 | 16.83 / 43.39 | 17.39 / 44.70 |
| 80 pairs | 17.78 / 47.46 | 19.59 / 48.61 | 20.78 / 49.11 |
| 120 pairs | 19.78 / 49.50 | 20.59 / 50.28 | 20.98 / 51.33 |
| 160 pairs | 21.06 / 50.28 | 22.11 / 52.50 | 22.22 / 53.89 |

## Training-size curve — Logistic regression, three-photo mean evaluation

| Training relationships | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| 40 pairs | 16.67 / 44.61 | 17.83 / 46.56 | 18.50 / 47.89 |
| 80 pairs | 20.78 / 51.06 | 22.78 / 53.67 | 23.83 / 54.33 |
| 120 pairs | 21.33 / 54.33 | 24.67 / 56.00 | 24.72 / 57.56 |
| 160 pairs | 22.00 / 55.17 | 27.67 / 58.33 | 26.67 / 61.50 |

## Training-size curve — Linear SVM, single-photo evaluation

| Training relationships | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| 40 pairs | 15.44 / 41.96 | 16.76 / 43.15 | 17.26 / 44.00 |
| 80 pairs | 17.93 / 47.17 | 19.39 / 48.39 | 20.94 / 49.09 |
| 120 pairs | 19.78 / 49.41 | 20.56 / 50.13 | 21.17 / 51.41 |
| 160 pairs | 20.72 / 49.72 | 22.11 / 52.17 | 21.72 / 53.61 |

## Training-size curve — Linear SVM, three-photo mean evaluation

| Training relationships | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| 40 pairs | 16.94 / 44.17 | 17.89 / 46.78 | 17.83 / 47.83 |
| 80 pairs | 20.33 / 51.22 | 22.33 / 53.89 | 23.94 / 54.28 |
| 120 pairs | 21.06 / 54.56 | 24.44 / 55.33 | 24.83 / 57.67 |
| 160 pairs | 22.50 / 54.83 | 27.67 / 58.00 | 26.50 / 61.50 |

## Training-size curve — RBF-SVM, single-photo evaluation

| Training relationships | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| 40 pairs | 14.81 / 39.87 | 15.74 / 41.04 | 17.00 / 44.22 |
| 80 pairs | 16.28 / 45.02 | 17.54 / 46.19 | 18.81 / 47.67 |
| 120 pairs | 18.13 / 46.78 | 19.63 / 49.22 | 19.44 / 50.83 |
| 160 pairs | 18.11 / 47.67 | 20.28 / 50.50 | 20.56 / 51.39 |

## Training-size curve — RBF-SVM, three-photo mean evaluation

| Training relationships | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| 40 pairs | 15.89 / 42.56 | 16.50 / 43.44 | 18.22 / 46.89 |
| 80 pairs | 17.39 / 47.50 | 20.44 / 50.61 | 22.28 / 53.78 |
| 120 pairs | 19.11 / 51.39 | 23.22 / 55.61 | 25.67 / 56.11 |
| 160 pairs | 21.83 / 52.33 | 25.83 / 59.00 | 25.67 / 58.50 |

## Training-size curve — RankSVM, single-photo evaluation

| Training relationships | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| 40 pairs | 15.57 / 41.04 | 16.46 / 42.59 | 17.06 / 43.48 |
| 80 pairs | 17.76 / 47.24 | 19.93 / 48.33 | 20.67 / 48.96 |
| 120 pairs | 19.67 / 49.24 | 20.76 / 50.20 | 20.91 / 51.46 |
| 160 pairs | 20.78 / 50.39 | 22.50 / 53.22 | 22.33 / 54.06 |

## Training-size curve — RankSVM, three-photo mean evaluation

| Training relationships | 1 training photo | 2 training photos | 3 training photos |
|---|---:|---:|---:|
| 40 pairs | 16.39 / 43.56 | 17.78 / 45.56 | 19.06 / 46.61 |
| 80 pairs | 20.39 / 50.39 | 22.67 / 53.06 | 23.00 / 53.83 |
| 120 pairs | 20.83 / 54.39 | 24.61 / 56.17 | 25.06 / 57.56 |
| 160 pairs | 22.33 / 54.67 | 27.50 / 57.17 | 27.17 / 60.17 |

## Checks and interpretation

- Existing all-negative, fixed-logistic predictions were reproduced at every training size and photo count. The classifier, photo-count, and learning-curve tables share the same logistic results.
- Training-pair counts, positive counts, and pair-scaler statistics match across models. Nested subset inclusion and test separation were checked.
- Random expectations are 10% Top-1 and 30% Top-3.
- 40/80/120/160 are actual training relationship counts. They are not training on all 200 pairs or experiments with independent datasets of 50/100/150/200 pairs.
- `conditional_intervals.csv` and `paired_vs_LR.csv` contain conditional bootstrap intervals over 200 relationship units. Seeds and photo routes are not independent participants. Models are not refitted per replicate, and earlier exploration is not adjusted for.
- Repeated use of these 200 pairs during development means leakage prevention alone does not provide an independent final validation. Small model differences are not conclusive superiority.
- Fixed splits, photos, model settings, and random seeds make this comparison reproducible rather than arbitrarily changing between runs.

## Result files

`runs/unified_final_comparison_v1/summary.csv` has 96 rows: 4 models × 4 training sizes × 3 training photo counts × 2 evaluation modes. `predictions.csv` contains candidate/relationship-level results; `case_checks.csv` and `checks.json` verify shared conditions; `protocol.json` records fixed settings.

Existing logistic fits were checked and reused without changing settings; they are not counted as a newly retrained full experiment. The other three classifiers were trained with the same all-negative protocol. All runs are complete.
