"""Fuse a normalized JSON trace without executing its payloads."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from pufusion.core import Evidence,Link,fuse,decision
p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('--budget',type=int,default=1);p.add_argument('--output',type=Path);a=p.parse_args()
data=json.loads(a.trace.read_text());result=fuse([Evidence(**r) for r in data['evidence']],[Link(**r) for r in data.get('links',[])],a.budget)
report={**result.to_dict(),'decision':decision(result),'interpretation':'Score sensitivity interval, not a probability confidence interval'}
text=json.dumps(report,indent=2)
if a.output:a.output.write_text(text+'\n')
else:print(text)
