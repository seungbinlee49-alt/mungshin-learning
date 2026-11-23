# Final logistic regression feature ablation

We removed one feature group at a time from global + eye LBP → separate PCA8 by role → cross-products64 → fixed logistic regression. Three training photos, all negatives, λ=0.01, and the same 15 splits/candidates were maintained. PCA, scaler, and classifier were refitted. Evaluation uses single photos only. Values are Top-1 / Top-3 (%).

| Configuration | Single-photo evaluation |
|---|---:|
| All features | 22.22 / 53.89 |
| Without HOG | 22.50 / 52.00 |
| Without global LBP | 20.11 / 49.50 |
| Without HSV | 16.44 / 42.33 |
| Without eye LBP | 19.78 / 49.11 |

## Drop after removal

A positive difference means removal reduced performance. Units are percentage points. Brackets show relationship-level paired bootstrap conditional 95% intervals.

| Removed feature | Evaluation | Top-1 drop [interval] | Top-3 drop [interval] |
|---|---|---:|---:|
| HOG | Single photo | -0.28 [-2.56, +2.06] | +1.89 [-0.78, +4.50] |
| Global LBP | Single photo | +2.11 [+0.00, +4.17] | +4.39 [+1.50, +7.22] |
| HSV | Single photo | +5.78 [+2.11, +9.44] | +11.56 [+6.83, +16.33] |
| Eye LBP | Single photo | +2.44 [+0.39, +4.56] | +4.78 [+2.11, +7.56] |

## Interpretation

- This experiment uses the final model with eye features. It differs from earlier HOG/LBP/HSV ablation before eye fusion.
- PCA is refitted to a fixed eight dimensions after removal. Results include the remaining features’ ability to compensate; this is not a test that zeros selected weights.
- The remaining global features are L2-normalized as before. Relative weights and PCA axes change. These are not pure causal contribution rates or evidence of biological causes.
- Intervals including 0 do not clearly establish improvement despite a positive mean drop. We do not claim all four feature groups improved performance.
- The same 200 relationships were repeatedly used during development. This conditional comparison is neither an independent validation nor a significance test adjusted for all earlier exploration.
- The full model reproduced the existing final logistic predictions in all 15 splits. We also checked that changing evaluation data did not change fitted training preprocessing.

Removing HSV, global LBP, and eye LBP reduced Top-3 by 11.56, 4.39, and 4.78 percentage points, respectively, supporting their usefulness in the current model. The lower bound of global LBP’s Top-1 drop is near 0; distinguish that from its Top-3 evidence.

Without HOG, Top-1 was 0.28 points higher and Top-3 was 1.89 points lower. Both difference intervals include 0. HOG’s additional benefit is unclear and may overlap with other descriptors. Earlier HOG findings before eye fusion should not be transferred directly to this model.

Code: `final_feature_ablation.py`. Raw results: `runs/final_feature_ablation_single_v1/summary.csv`; paired drops: `paired_drops.csv`; relationship-level predictions: `predictions.csv`.
