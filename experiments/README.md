# Reproduction with local research data

Feature extraction, normalization, PCA, cross-product, and classifier functions were copied from the final shared research package. `SOURCE_MAP.json` records their source functions. `run_local.py` is the public-repository runner and trains/evaluates with these fixed functions.

## Without local data

Photos, coordinates, and feature caches are not public. Cloning this repository does not provide a training dataset. Aggregate results in `../site/data/` and `../tools/check_report.py` can be checked without that data.

## With the team’s local data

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

The reported research model uses manual preprocessing and traditional descriptors. Pretrained models used for automatic cutout/eye detection in the demo are not included here.
