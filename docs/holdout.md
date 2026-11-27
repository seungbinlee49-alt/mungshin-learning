# Final evaluation: 300 training pairs and 50 test pairs

## Dataset and model

- Training: 300 actual owner–dog relationships × (3 human + 3 dog photos) = 1,800 images.
- Testing: 50 separate relationships × (1 human + 1 dog photo) = 100 images.
- Input: background-removed 256×256 PNG images with aligned eye centers.
- Descriptor: HOG1764 + multi-scale uniform LBP864 + alpha-weighted HSV96 + aligned eye LBP20.
- Representation: normalize photo descriptors → average three training photos per subject → L2 → separate human/dog PCA8 → L2 → outer-product64.
- Classifier: weighted StandardScaler → logistic regression, λ=.01 (C100), lbfgs, max_iter2000, tol1e-8.
- Training pairs: n actual pairs and n(n−1) other combinations. Positive and negative weights each total .5. At n=300 this gives 300 positives and 89,700 negatives.
- Missing-eye feature means, PCA, standardization, and the classifier are fitted only on the selected training data. Retain all global features and relationships.

## Exact ten-candidate average

For each test owner, rank the actual dog against nine uniformly chosen distinct dogs from the other 49 test dogs. The trained model and input photos stay fixed. The reported metric is the average across all possible choices of those nine distractors and across the 50 test relationships.

Let b be the number of other dogs scoring above the actual dog. Then X follows Hypergeometric(M=49, n=b, N=9):

- Expected Top-1 = P(X=0).
- Expected Top-3 = P(X≤2).

The calculation uses this distribution directly rather than enumerating every candidate set. Random expectations are 10% and 30%. The observed score matrices have no off-diagonal ties within 1e-12; the runner rejects such ties rather than assigning an undefined rank. These metrics describe a ten-candidate task, not choosing from all 50 dogs at once.

## Training-size results

| Training relationships | Top-1 | Top-3 |
|---|---:|---:|
| 100 | 13.92% | 44.11% |
| 200 | 19.45% | 48.22% |
| 300 | 22.29% | 53.02% |

For each seed 20261101/20261102/20261103, permute the 300 training rows. Use the first 100 and first 200 as nested subsets, fitting all preprocessing and the model again for each subset. Average the three results at each smaller size. The full 300-pair dataset is fitted once; every condition uses the same 50 test relationships.

Across subsets, Top-1 ranges from 10.30–17.78% at 100 pairs and 16.45–21.04% at 200 pairs. These are ranges across training draws, not confidence intervals. On this test set, the mean rises by 8.37 percentage points for Top-1 and 8.91 points for Top-3 between 100 and 300 pairs.

## Reproduction and checks

Use [`run_holdout.py`](../experiments/run_holdout.py) with the separately supplied local feature archive described in [the experiment instructions](../experiments/README.md). Photos, feature caches, individual predictions, and trained models remain local.

- [Aggregate summary](../site/data/holdout_learning_curve.csv)
- [Seven completed fit results](../site/data/holdout_subset_results.csv)
- [Fixed design](../site/data/holdout_protocol.json)
- [Training counts and exact-expectation checks](../evidence/holdout_checks.json)

The 300-pair fit reproduces the existing saved score matrix exactly. The hypergeometric probabilities were independently checked by counting candidate combinations with binomial coefficients.
