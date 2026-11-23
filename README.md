# Mungshin Learning

**Can photos match dogs and owners?** A classical machine learning project that learns relationships from photographs of 200 owner–dog pairs.

**[Web report](https://seungbinlee49-alt.github.io/mungshin-learning/)** · [Method and evaluation](docs/method.md) · [Matched comparisons](docs/comparison.md) · [Feature ablation](docs/ablation.md) · [Experiment code](experiments/)

## Main results

The dataset contains 200 relationships, with three human and three dog photos per relationship: 1,200 images in total. Relationship-level five-fold cross-validation is repeated with three seeds. Each split uses 160 training pairs and 40 test pairs, with 10 candidate dogs per query. Training uses the mean of three photo feature vectors per subject.

| Evaluation input | Top-1 | Top-3 | Random expectation |
|---|---:|---:|---|
| Single photo | **22.22%** | **53.89%** | 10% / 30% |
| Three-photo feature mean | 26.67% | 61.50% | 10% / 30% |

Single-photo evaluation uses one human photo and one photo per dog in each score, averaging metrics across three fixed cyclic photo routes. It does not average three photo feature vectors before scoring.

The same 200 pairs were repeatedly used during method development. These are repeated cross-validation results, not a final evaluation on new data untouched by exploration. Relationship prediction is not causal evidence of physical resemblance or a probability of adoption suitability.

## Method

```text
Global HOG1764 + multi-scale uniform LBP864 + alpha-weighted HSV96
                         + aligned eye LBP20
          → normalize and concatenate → training photo feature mean → L2
          → separate human / dog PCA8 → L2
          → cross-products64 → weighted StandardScaler
          → logistic regression (λ=.01) → candidate ranking
```

PCA, imputation, standardization, and relationship learning use the training fold only. Logistic regression, Linear SVM, RBF-SVM, and RankSVM are compared with identical features, splits, candidates, and all training negatives.

## Repository structure

- `site/`: build-free English research report, SVG charts, and aggregate CSV/JSON results
- `docs/`: methods, matched comparisons, final ablation, and supplementary two-choice evaluation
- `experiments/`: feature extraction, PCA, relationship-learning code, and a runner for local research data
- `evidence/`: completed experiment checks and aggregate differences
- `tools/`: public report data assembly and validation
- `.github/workflows/pages.yml`: validation and GitHub Pages deployment

Original training photos, manual eye coordinates, feature caches, relationship-level predictions, and trained models are not public. Aggregate results can be checked without the photo data. Full model reproduction requires local research data; see the [experiment instructions](experiments/README.md). The local demo is a separate project using public notice photos of 30 dogs from three shelters. This static report does not provide server-side inference.

## Preview locally

```bash
python tools/check_report.py
python -m http.server 8000 --directory site
```

Open [localhost:8000](http://localhost:8000). Use HTTP rather than `file://` for charts and evaluation switching. Tables and report text remain readable without JavaScript.

After updating aggregate CSV files, run `python tools/assemble_report_data.py` to regenerate the web JSON. This command does not retrain models.

## GitHub Pages

Set **Settings → Pages → Build and deployment → Source: GitHub Actions**. Pushes to main deploy the report after validation. Only `site/` is deployed; research data and the demo server are not included.

Experiment basis: final matched comparisons and feature ablation recorded from November 2, 2026 onward. English report updated November 23, 2026.
