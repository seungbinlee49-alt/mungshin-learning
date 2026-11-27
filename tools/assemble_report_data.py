"""Build the site's data from the public aggregate CSVs; no model fitting."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[1]
def rows(name):
    with (ROOT/'site/data'/name).open(encoding='utf-8-sig',newline='') as f:
        out=list(csv.DictReader(f))
    for row in out:
        for k,v in row.items():
            if k in ['actual_train_size','train_photos','eval_photos','n_eval_photos','training_pairs','subset_draws','subset_seed']:row[k]=int(v)
            elif k in ['top1','top3','mrr','top1_mean','top3_mean','top1_min','top1_max','top3_min','top3_max']:row[k]=float(v)
    return out
if __name__=='__main__':
    result=dict(schema_version=2,primary_study='holdout',units='fraction',candidates=10,
        development=dict(relations=200,train_per_fold=160,test_per_fold=40,folds=5,seeds=3,result_groups=['comparison','ablation','selection']),
        comparison=rows('model_comparison.csv'),ablation=rows('feature_ablation.csv'),selection=rows('pca_selection.csv'))
    result['holdout']=dict(curve=rows('holdout_learning_curve.csv'),subsets=rows('holdout_subset_results.csv'),protocol=json.loads((ROOT/'site/data/holdout_protocol.json').read_text(encoding='utf8')))
    (ROOT/'site/data/results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Built public report data: final 300/50 evaluation and 96 development comparison conditions.')
