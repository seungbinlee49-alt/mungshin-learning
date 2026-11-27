# Model and evaluation protocol

## Question

Can photo-derived information rank real owner–dog relationships better than chance? The study does not measure causal relationships involving resemblance, personality, preference, or adoption suitability.

## Final 300-pair / 50-pair design

The final model learns from 300 relationships (three human and three dog photos each) and scores 50 separate test relationships (one photo per subject). Evaluation averages exactly over every set containing the actual dog and nine uniformly drawn distractors from the other 49 test dogs. Top-1 / Top-3 is **22.29 / 53.02%**. The same fixed model is trained at 100 and 200 pairs using three nested subsets. See [the complete final design](holdout.md).

## Development data and splits

- 200 relationships × (3 human + 3 dog photos) = 1,200 images. Relationships are treated as independent units.
- All photos of a relationship stay in the same split. Fixed five-fold splits use seeds 20261101/20261102/20261103, with 160 training and 40 test relationships per split.
- Each query has 10 fixed candidates: the actual dog and nine other test dogs.
- The same 200 relationships were repeatedly used during development, so this is not an independent final test. Identity and source duplicates have not been separately ruled out through detection.

## Features

| Branch | Settings | Dimensions |
|---|---|---:|
| Global HOG | White-background composite; 64×64 grayscale; 9 orientations; 8×8 cells; 2×2 blocks; L2-Hys | 1,764 |
| Global multi-scale uniform LBP | (P,R)=(8,1),(16,2),(24,3); 4×4 spatial grid | 864 |
| HSV | 128×128; 32 bins per channel; alpha-weighted | 96 |
| Eye uniform LBP | Align eyes in 96×32; two 32×24 patches; P8/R1; pooled 10-bin descriptor per eye | 20 |

Normalize the global 2,724-dimensional and eye 20-dimensional branches, concatenate, and L2-normalize. Average features from the selected 1, 2, or 3 training photos and L2-normalize. When eye features cannot be computed, replace only the eye vector with the corresponding role’s mean over valid selected **training photos**. Retain the relationship and global features.

## Compression and relationship learning

1. Fit separate human and dog PCA models: n_components=8, svd_solver=full, whiten=False.
2. L2-normalize each output. Flatten all cross-products between the two eight-dimensional vectors into a 64-dimensional pair representation.
3. Use all n actual training pairs as positives and n(n−1) other combinations as negatives.
4. Give positives and negatives total sample weights of 0.5 each, summing to 1. Fit a weighted StandardScaler on these same training pairs.
5. Logistic regression: L2 λ=.01 (C100), lbfgs, max_iter2000, tol1e-8. Linear SVM and RankSVM: λ=.01. RBF-SVM: C1000/gamma=scale. No inner hyperparameter selection is used.

The same regularization number across losses does not imply equal capacity. RankSVM learns positive-minus-negative differences for the same owner, using the same source pairs and pair scaler.

## Development evaluation: 200 pairs

Single-photo evaluation uses one human photo and one photo per dog in each score. Metrics are averaged across three cyclic routes, not every possible 3×3 photo combination. Three-photo mean evaluation averages photo vectors first and evaluates once.

With three training photos, single-photo Top-1 / Top-3 is 22.22 / 53.89%; three-photo mean evaluation is 26.67 / 61.50%. These conditions are reported separately.

Training sizes 40/80/120/160 are actual training relationship counts with the same test sets. Smaller sizes use three shared nested permutations; the identical 160-pair subset is trained only once.

## Development design choices and interpretation

Global + eye PCA8 (22.22/53.89) was promising relative to global PCA8 (19.78/49.11). Global + eye PCA4 gave 19.28/47.67; separate global4 + eye4 gave 19.39/49.89. These are exploratory results on the current data, not proof of a universal optimum.

In final single-photo ablation, removing HSV, global LBP, or eye LBP reduced Top-3. HOG’s additional benefit was unclear. Collection, cutout boundaries, and photographic conditions may affect features; the results do not establish biological resemblance or personality.

Research inputs use background-removed photos and aligned eye centers. The demo automatically processes uploaded photos and ranks 30 dogs from three shelters’ public notices.

## Evidence

- [All 96 conditions](../site/data/model_comparison.csv)
- [Feature and PCA exploration](../site/data/pca_selection.csv)
- [Final ablation](../site/data/feature_ablation.csv)
- [Fixed protocol](../site/data/protocol.json)
- [Source-result checks](../evidence/comparison_checks.json)
