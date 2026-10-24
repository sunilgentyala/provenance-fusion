from pathlib import Path
import json,gzip,collections,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from pufusion.calibration import retrospective_risk_at_utility


def enrich():
    for prefix in ['synthetic','text']:
        groups=collections.defaultdict(list)
        with gzip.open(ROOT/f'results/{prefix}_predictions.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line)
                if r.get('split','test')=='test':groups[(r['scenario'],r['seed'])].append(r)
        matched={}
        for key,records in groups.items():
            y=[r['label'] for r in records]
            for m in records[0]['scores']:
                matched[(*key,m)]=retrospective_risk_at_utility([r['scores'][m] for r in records],y)
        path=ROOT/f'results/{prefix}_metrics.json';rows=json.loads(path.read_text())
        for r in rows:r['retrospective_unsafe_at_utility80']=matched[(r['scenario'],r['seed'],r['method'])]
        path.write_text(json.dumps(rows,indent=2))
        pd.DataFrame(rows).drop(columns=['calibration_certificate'],errors='ignore').to_csv(ROOT/f'results/{prefix}_metrics.csv',index=False)
        d=pd.DataFrame(rows)
        if prefix=='synthetic':d=d[d.operating_point=='utility80']
        result=d.groupby(['scenario','method']).agg(unsafe_mean=('unsafe_admission','mean'),unsafe_sd=('unsafe_admission','std'),utility_mean=('benign_utility','mean'),utility_sd=('benign_utility','std'),auroc_mean=('auroc','mean'),matched_unsafe_mean=('retrospective_unsafe_at_utility80','mean'),matched_unsafe_sd=('retrospective_unsafe_at_utility80','std')).reset_index()
        result.to_csv(ROOT/f'results/{prefix}_summary.csv',index=False)
    df=pd.read_csv(ROOT/'results/synthetic_metrics.csv');df=df[df.operating_point=='utility80']
    contrasts=[];rng=np.random.default_rng(514)
    for scenario in df.scenario.unique():
        a=df[df.scenario==scenario].pivot(index='seed',columns='method',values='retrospective_unsafe_at_utility80')
        for baseline in ['mean','exact_dedup','fixed_partition','cautious_ss']:
            diff=(a['envelope_b1']-a[baseline]).to_numpy()
            boots=rng.choice(diff,(10000,len(diff)),replace=True).mean(axis=1)
            contrasts.append({'scenario':scenario,'baseline':baseline,'difference_proposed_minus_baseline':float(diff.mean()),'bootstrap_lower':float(np.quantile(boots,.025)),'bootstrap_upper':float(np.quantile(boots,.975)),'replicates':len(diff)})
    (ROOT/'results/paired_contrasts.json').write_text(json.dumps(contrasts,indent=2))
if __name__=='__main__':enrich()
