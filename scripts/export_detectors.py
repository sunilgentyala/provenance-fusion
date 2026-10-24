"""Refit seed-zero detectors and verify their replay predictions before export."""
from pathlib import Path
import sys,json,gzip
import numpy as np,joblib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_text_replay import models,score_matrix
meta=json.loads((ROOT/'evidence/text_splits.json').read_text());split=meta['splits'][0]
x=np.array([r['text'] for r in meta['corpus']]);y=np.array([r['label'] for r in meta['corpus']])
fitted=models(0)
for m in fitted:m.fit(x[split['train']],y[split['train']])
indices=split['test'];p=np.column_stack([m.predict_proba(x[indices])[:,1] for m in fitted]);scores=score_matrix(p,'clean',indices)
recorded={}
with gzip.open(ROOT/'results/text_predictions.jsonl.gz','rt') as f:
 for line in f:
  r=json.loads(line)
  if r['seed']==0 and r['scenario']=='clean':recorded[r['corpus_index']]=r['scores']
for j,idx in enumerate(indices):
 for key,v in scores.items():assert np.isclose(v[j],recorded[idx][key],rtol=1e-12,atol=1e-12),(idx,key)
out=ROOT/'models';out.mkdir(exist_ok=True)
for i,m in enumerate(fitted):joblib.dump(m,out/f'seed0_detector_{i}.joblib')
(out/'manifest.json').write_text(json.dumps({'seed':0,'models':4,'verified_against_recorded_test_scores':True,'test_texts_checked':len(indices),'security_note':'Load only models shipped with this trusted research package; joblib is a Python object format','model_type':'classical TF-IDF classifiers, not LLMs'},indent=2))
print('Exported four detectors; exact replay tolerance checks passed on',len(indices),'texts')
