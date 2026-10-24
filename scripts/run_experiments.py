"""Execute the frozen controlled protocol and retain per-episode predictions."""
from pathlib import Path
import sys,json,gzip,time,platform,hashlib
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pufusion.synthetic import make_episode,serialized
from pufusion.baselines import all_scores
from pufusion.calibration import utility_threshold,certify_threshold,operating_metrics


def run():
    config=json.loads((ROOT/'configs/experiment.json').read_text())
    rows,traces=[],[]
    start=time.time()
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    with gzip.open(out/'synthetic_predictions.jsonl.gz','wt') as raw:
        for scenario_name,scenario in config['scenarios'].items():
            for seed in range(config['seeds']):
                parts={}
                for split,n,offset in [('calibration',config['calibration_episodes'],0),('test',config['test_episodes'],100000)]:
                    active_scenario = {**scenario, **(scenario.get('calibration_override', {}) if split=='calibration' else {})}
                    rng=np.random.default_rng(seed+offset+20261022)
                    labels=np.arange(n)%2
                    rng.shuffle(labels)
                    records=[]
                    widths=[]
                    for i,label in enumerate(labels):
                        items,links,truth=make_episode(rng,int(label),active_scenario,f'{split}-{seed}-{i}',config['roots'])
                        scores,bounds=all_scores(items,links)
                        records.append(scores); widths.append(bounds.upper-bounds.lower)
                        raw.write(json.dumps({'scenario':scenario_name,'seed':seed,'split':split,'episode':i,'label':int(label),'scores':scores,'interval':bounds.to_dict()},separators=(',',':'))+'\n')
                        if seed==0 and i<2 and split=='test':
                            traces.append({'scenario':scenario_name,**serialized(items,links,truth),'fusion':bounds.to_dict(),'scores':scores})
                    parts[split]=(labels,{k:np.array([r[k] for r in records]) for k in records[0]},widths)
                cy,cal,_=parts['calibration'];ty,test,widths=parts['test']
                for method,values in test.items():
                    threshold=utility_threshold(cal[method],cy,config['benign_utility_target'])
                    cert=certify_threshold(cal[method],cy,config['risk_target'],config['risk_delta'])
                    base={'scenario':scenario_name,'seed':seed,'method':method,'auroc':float(roc_auc_score(ty,values)),'brier_score_diagnostic':float(np.mean((values-ty)**2)),'mean_interval_width':float(np.mean(widths)) if method.startswith('envelope') else None}
                    rows.append({**base,'operating_point':'utility80','threshold':threshold,**operating_metrics(values,ty,threshold)})
                    rows.append({**base,'operating_point':'binomial10','threshold':cert['threshold'],'calibration_certificate':cert,**operating_metrics(values,ty,cert['threshold'])})
            print(scenario_name,'complete',round(time.time()-start,1),'seconds',flush=True)
    (out/'synthetic_metrics.json').write_text(json.dumps(rows,indent=2))
    (ROOT/'evidence'/'representative_traces.json').write_text(json.dumps(traces,indent=2))
    meta={'protocol':config,'runtime_seconds':time.time()-start,'python':platform.python_version(),'platform':platform.platform(),'episodes':len(config['scenarios'])*config['seeds']*(config['calibration_episodes']+config['test_episodes']),'no_llm_calls':True,'config_sha256':hashlib.sha256((ROOT/'configs/experiment.json').read_bytes()).hexdigest()}
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':run()
