"""Dependency-free checks for public results, links and data boundaries."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
import csv,json,math,re
ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'site'
class Page(HTMLParser):
    def __init__(self):super().__init__();self.ids=[];self.links=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:self.ids.append(attrs['id'])
        for key in ['href','src']:
            if attrs.get(key):self.links.append(attrs[key])
def read_csv(name):
    with (SITE/'data'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    obj=json.loads((SITE/'data/results.json').read_text(encoding='utf8'))
    assert len(obj['comparison'])==96 and len(obj['ablation'])==5
    csv_rows=read_csv('model_comparison.csv')
    for a,b in zip(obj['comparison'],csv_rows):
        assert a['model']==b['model']
        for key in ['actual_train_size','train_photos','eval_photos','top1','top3','mrr']:assert math.isclose(a[key],float(b[key]),abs_tol=1e-14)
        assert 0<=a['top1']<=a['top3']<=1
    keys={(r['model'],r['actual_train_size'],r['train_photos'],r['eval_photos']) for r in obj['comparison']};assert len(keys)==96
    for count,t1,t3 in [(1,22.2222222222,53.8888888889),(3,26.6666666667,61.5)]:
        row=next(r for r in obj['comparison'] if (r['model'],r['actual_train_size'],r['train_photos'],r['eval_photos'])==('logistic',160,3,count))
        assert math.isclose(row['top1']*100,t1,abs_tol=1e-8) and math.isclose(row['top3']*100,t3,abs_tol=1e-8)
    assert obj['candidates']==10 and obj['development']['relations']==200
    assert obj['schema_version']==2 and obj['primary_study']=='holdout'
    assert not any(key in obj for key in ['relations','train_per_fold','test_per_fold','folds','seeds'])
    # Final 300/50 results must agree across the seven fits, CSVs, JSON and HTML.
    holdout=obj['holdout'];curve=read_csv('holdout_learning_curve.csv');subsets=read_csv('holdout_subset_results.csv')
    assert len(curve)==3 and len(subsets)==7
    assert [r['training_pairs'] for r in holdout['curve']]==[100,200,300]
    for a,b in zip(holdout['curve'],curve):
        for key,value in b.items():assert math.isclose(a[key],float(value),abs_tol=1e-14)
        fits=[r for r in subsets if int(r['training_pairs'])==a['training_pairs']]
        assert len(fits)==a['subset_draws']==(1 if a['training_pairs']==300 else 3)
        assert {int(r['subset_seed']) for r in fits}==({20261101} if a['training_pairs']==300 else {20261101,20261102,20261103})
        for metric in ['top1','top3']:
            values=[float(r[metric]) for r in fits]
            assert math.isclose(a[metric+'_mean'],sum(values)/len(values),abs_tol=1e-14)
            assert math.isclose(a[metric+'_min'],min(values),abs_tol=1e-14)
            assert math.isclose(a[metric+'_max'],max(values),abs_tol=1e-14)
        assert 0<=a['top1_mean']<=a['top3_mean']<=1
    assert holdout['protocol']==json.loads((SITE/'data/holdout_protocol.json').read_text(encoding='utf8'))
    p=holdout['protocol'];assert (p['training_pairs'],p['test_pairs'],p['candidates'])==(300,50,10)
    assert (p['training_images'],p['test_images'])==(1800,100)
    full=holdout['curve'][-1];assert round(full['top1_mean']*100,2)==22.29 and round(full['top3_mean']*100,2)==53.02
    html=(SITE/'index.html').read_text(encoding='utf8')
    final_table=re.search(r'<tbody id="holdoutLearningRows">(.*?)</tbody>',html,re.S).group(1)
    for r in holdout['curve']:
        for metric in ['top1','top3']:assert f"<td>{r[metric+'_mean']*100:.2f}</td>" in final_table
    ab={r['name']:r for r in obj['ablation']};assert math.isclose((ab['full']['top3']-ab['without_hsv']['top3'])*100,11.5555555556,abs_tol=1e-8)
    page=Page();page.feed((SITE/'index.html').read_text(encoding='utf8'));assert len(page.ids)==len(set(page.ids))
    for link in page.links:
        parsed=urlparse(link)
        if parsed.scheme or parsed.netloc:continue
        if parsed.path:assert (SITE/unquote(parsed.path)).is_file(),link
        elif parsed.fragment:assert parsed.fragment in page.ids,link
    # Only the reviewed UI screenshot may contain public shelter photos; no raw training images.
    images={p.relative_to(SITE).as_posix() for p in SITE.rglob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}}
    assert images=={'assets/demo-preview.webp'},'Unexpected photographic asset in public report.'
    for suffix in ['*.npz','*.joblib','*.zip']:assert not list(ROOT.glob('**/'+suffix)),f'Nonpublic research artifact: {suffix}'
    print('PASS: final 300/50 results and seven fits, 96 development conditions, ablation, unique IDs, local links, and public asset boundary.')
if __name__=='__main__':main()
