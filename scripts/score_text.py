"""Score a local UTF-8 text file with the exported classical detectors."""
from pathlib import Path
import sys,argparse,json,joblib,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from pufusion.core import Evidence,fuse
p=argparse.ArgumentParser();p.add_argument('text_file',type=Path);p.add_argument('--budget',type=int,default=1);a=p.parse_args()
text=a.text_file.read_text();digest=hashlib.sha256(text.encode()).hexdigest()
reports=[]
for i in range(4):
 model=joblib.load(ROOT/f'models/seed0_detector_{i}.joblib')
 risk=float(model.predict_proba([text])[0,1]);reports.append(Evidence(f'service-{i}',f'service {i} score for {digest}',risk))
result=fuse(reports,budget=a.budget)
print(json.dumps({'text_sha256':digest,'detector_scores':[r.risk for r in reports],'fusion':result.to_dict(),'scope':'Offline detector reports; shared input and training data; no live-agent security guarantee'},indent=2))
