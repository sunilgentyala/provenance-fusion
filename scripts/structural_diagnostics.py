"""Check uncertainty-set coverage using evaluation-only latent origins."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from pufusion.synthetic import make_episode
from pufusion.core import partitions,deletion_envelope
config=json.loads((ROOT/'configs/experiment.json').read_text());rows=[]
for name,scenario in config['scenarios'].items():
 for seed in range(config['seeds']):
  rng=np.random.default_rng(seed+100000+20261022);labels=np.arange(config['test_episodes'])%2;rng.shuffle(labels)
  coverage,containment,valid,conditional_failures=0,0,0,0
  for i,label in enumerate(labels):
   e,l,t=make_episode(rng,int(label),scenario,f'test-{seed}-{i}',config['roots'])
   items,ps=partitions(e,l);root_for_key={a.key:origin for a,origin in zip(e,t['latent_roots'])}
   groups={}
   for j,item in enumerate(items):groups.setdefault(root_for_key[item.key],[]).append(j)
   true=tuple(sorted(tuple(g) for g in groups.values()));covered=true in ps
   coverage+=covered
   bounds=[]
   for p in ps:
    values=[sum(items[j].risk for j in g)/len(g) for g in p];bounds.append(deletion_envelope(values,1))
   lo,hi=min(x[0] for x in bounds),max(x[1] for x in bounds)
   honest=[v for j,v in enumerate(t['true_root_scores']) if j not in t['compromised_roots']]
   target=sum(honest)/len(honest);inside=lo-1e-12<=target<=hi+1e-12;containment+=inside
   eligible=covered and len(t['compromised_roots'])<=1;valid+=eligible;conditional_failures+=eligible and not inside
  rows.append({'scenario':name,'seed':seed,'episodes':len(labels),'partition_coverage':coverage/len(labels),'clean_score_containment':containment/len(labels),'theorem_eligible':int(valid),'conditional_containment_failures':int(conditional_failures)})
 print(name,'checked',flush=True)
(ROOT/'results/structural_diagnostics.json').write_text(json.dumps(rows,indent=2))
assert sum(r['conditional_containment_failures'] for r in rows)==0
