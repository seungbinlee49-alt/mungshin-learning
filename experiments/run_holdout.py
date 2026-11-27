"""Reproduce the 100/200/300-pair comparison using separately supplied features."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from holdout import SUBSET_SEEDS, validate_features, fit, candidate_expectation

def main(args):
    if args.output.exists():
        raise SystemExit('Use a new output directory to preserve previous results.')
    raw = dict(np.load(args.features, allow_pickle=False))
    validate_features(raw)
    args.output.mkdir(parents=True)
    protocol = dict(feature_sha256=hashlib.sha256(args.features.read_bytes()).hexdigest(),
                    subset_seeds=SUBSET_SEEDS, train_sizes=[100, 200, 300],
                    evaluation='Exact expectation over ten candidates; same 50 test pairs',
                    nesting='First100 subset of first200 of each seeded permutation of300; full300 once')
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf-8')
    rows = []
    for n in [100, 200, 300]:
        for seed in (SUBSET_SEEDS if n < 300 else SUBSET_SEEDS[:1]):
            tr = np.sort(np.random.default_rng(seed).permutation(300)[:n])
            model, scores = fit(raw, tr, seed)
            p1, p3 = candidate_expectation(scores)
            row = dict(training_pairs=n, subset_seed=seed, top1=float(p1.mean()), top3=float(p3.mean()))
            rows.append(row)
            tag = f'n{n}_seed{seed}'
            joblib.dump(model, args.output/(tag+'.joblib'))
            np.savez_compressed(args.output/(tag+'_scores.npz'), scores=scores)
            print(row, flush=True)
    summary = []
    for n in [100, 200, 300]:
        rr = [r for r in rows if r['training_pairs'] == n]
        summary.append(dict(training_pairs=n, subset_draws=len(rr),
                            **{f'{k}_{agg}': float(fn([r[k] for r in rr]))
                               for agg, fn in [('mean', np.mean), ('min', min), ('max', max)]
                               for k in ['top1', 'top3']}))
    for filename, records in [('per_subset.csv', rows), ('summary.csv', summary)]:
        with (args.output/filename).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    with threadpool_limits(limits=1):
        main(p.parse_args())
