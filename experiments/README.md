# Reproduction with local research data

Feature extraction, normalization, PCA, cross-product, and classifier functions were copied from the final shared research package. `SOURCE_MAP.json` records their source functions. `run_local.py` is the public-repository runner and trains/evaluates with these fixed functions.

## Without local data

Photos, coordinates, and feature caches are not public. Cloning this repository does not provide a training dataset. Aggregate results in `../site/data/` and `../tools/check_report.py` can be checked without that data.

## Development experiment: local 200-pair data

Copy the following from the shared research package into `data/` **on your own computer only**:

- `features.npz`: human/dog arrays, each global(200,3,2724) and eye(200,3,20).
- `plan.json` and `photo_selection.json` are already included as fixed plans.
- To recheck source-image features, also copy `학습용_200세트.zip` and `eye_annotations.json`.

```bash
python -m venv .venv
# Windows
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_local.py --seed 20261101 --folds 0 --sizes 160 --photos 3 --models logistic
```

For the complete classifier, training-size, and photo-count comparison, run the following. It takes time on CPU and is unnecessary for simply viewing the report.

```bash
python run_local.py --seed 20261101
python run_local.py --seed 20261102
python run_local.py --seed 20261103
python run_local.py --analyze
```

Completed training checkpoints are saved and reused in `outputs/`. Original data and public aggregate tables are not overwritten. Run `--analyze` only after all required combinations finish.

`prepare_features.py --check-samples` recomputes features for 14 actual images and compares them with the cache, in a local environment containing source images and coordinates. It does not generate features without source images.

Research inputs use team-prepared background-removed images and aligned eye centers. The relationship model uses traditional image descriptors. In the final 300-pair experiment, human face landmarks and dog eye contours locate the eye centers. The separate demo also automates uploaded-photo preprocessing.

## Final 300-pair / 50-pair evaluation

`run_holdout.py` trains the fixed logistic model at 100, 200, and 300 relationships and computes exact ten-candidate expected Top-1 / Top-3. `holdout.py` contains the training and evaluation functions. It requires a separately supplied local NPZ feature archive; do not upload it to this repository.

For each role `person` / `dog`, include these arrays, with rows aligned by actual relationship:

| Key | Shape |
|---|---|
| `train_{role}_global` | (300, 3, 2724) |
| `train_{role}_eye` | (300, 3, 20) |
| `test_{role}_global` | (50, 1, 2724) |
| `test_{role}_eye` | (50, 1, 20) |

Global descriptors use the existing extraction functions. Eye vectors use aligned eye centers and the pooled 20-dimensional descriptor in `prepare_features.py`; missing eyes are NaN. Photos retain the supplied local training/test order. The row alignment, preprocessing, and feature values must match the research archive to reproduce its numbers.

```bash
python experiments/run_holdout.py --features /path/to/local/holdout_features.npz --output /path/to/new/local/results
```

Install the dependencies in `requirements-holdout.txt`. Keep outputs outside the public checkout. The output includes seven fitted models, score matrices, a summary, and per-subset aggregate results. Seeds 20261101/20261102/20261103 produce nested 100/200-pair subsets; all 300 pairs are trained once. No parameter selection is performed in this runner.
