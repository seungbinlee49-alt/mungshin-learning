"""Frozen relationship model and exact ten-candidate evaluation for local features."""
import numpy as np
from scipy.stats import hypergeom
from sklearn.decomposition import PCA
from owner_dog.classifiers import fit_head, score_head

SUBSET_SEEDS = (20261101, 20261102, 20261103)

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def validate_features(raw):
    for split, count, photos in [('train', 300, 3), ('test', 50, 1)]:
        for role in ['person', 'dog']:
            for branch, dimension in [('global', 2724), ('eye', 20)]:
                x = raw[f'{split}_{role}_{branch}']
                if x.shape != (count, photos, dimension):
                    raise ValueError(f'Invalid {split}/{role}/{branch} shape: {x.shape}')
                if branch == 'global' and not np.isfinite(x).all():
                    raise ValueError('Global features must be finite')
                if branch == 'eye' and np.isinf(x).any():
                    raise ValueError('Use NaN, not infinity, for missing eyes')

def fit(raw, training_indices, seed):
    tr = np.asarray(training_indices, dtype=int)
    n = len(tr)
    if n < 8 or len(set(tr)) != n or np.any((tr < 0) | (tr >= 300)):
        raise ValueError('Expected distinct training rows from the 300-pair pool')
    fills, pcas, z = {}, {}, {}
    for role in ['person', 'dog']:
        fills[role] = unit(np.nanmean(raw[f'train_{role}_eye'][tr], axis=(0, 1)))
        if not np.isfinite(fills[role]).all():
            raise ValueError('The training subset has no valid eye mean')
        for split in ['train', 'test']:
            g = raw[f'{split}_{role}_global']
            eyes = raw[f'{split}_{role}_eye']
            e = unit(np.where(np.isfinite(eyes), eyes, fills[role]))
            v = unit(unit(np.concatenate([g, e], axis=-1)).mean(axis=1))
            if split == 'train':
                pcas[role] = PCA(n_components=8, svd_solver='full', whiten=False).fit(v[tr])
                z[split, role] = unit(pcas[role].transform(v[tr]))
            else:
                z[split, role] = unit(pcas[role].transform(v))
    h, d = z['train', 'person'], z['train', 'dog']
    x = (h[:, None, :, None] * d[None, :, None, :]).reshape(n*n, 64)
    y = np.eye(n, dtype=int).ravel()
    weights = np.where(y == 1, .5/n, .5/(n*(n-1)))
    head = fit_head(x, y, weights, 'logistic', {'lambda': .01}, seed)
    h, d = z['test', 'person'], z['test', 'dog']
    scores = score_head(head, (h[:, None, :, None] * d[None, :, None, :]).reshape(2500, 64)).reshape(50, 50)
    return dict(head=head, pcas=pcas, eye_fills=fills, training_indices=tr), scores

def candidate_expectation(scores):
    """Actual dog + nine uniformly drawn distinct dogs from the other 49.

    For b distractors scoring above truth, X~Hypergeom(49,b,9).
    P(Top1)=P(X=0); P(Top3)=P(X<=2). This is not a 50-way accuracy.
    """
    scores = np.asarray(scores)
    if scores.shape != (50, 50) or not np.isfinite(scores).all():
        raise ValueError('Expected finite 50-by-50 scores, with truth on the diagonal')
    delta = scores - np.diag(scores)[:, None]
    if not np.all((np.abs(delta) <= 1e-12).sum(axis=1) == 1):
        raise ValueError('Off-diagonal score ties require an explicit tie-aware evaluator')
    better = (delta > 1e-12).sum(axis=1)
    return hypergeom.pmf(0, 49, better, 9), hypergeom.cdf(2, 49, better, 9)
