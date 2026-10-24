"""Fetch the public text corpus as JSON without a Parquet engine.

The dataset revision is checked before and after retrieval. The content hashes
are recorded in data/deepset/source.json; the corpus is a small, limited proxy.
"""
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
import json,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
TARGET_REV='4f61ecb038e9c3fb77e21034b22511b523772cdd'
def get(url):
 for attempt in range(3):
  try:
   with urlopen(url,timeout=30) as f:return json.load(f)
  except Exception:
   if attempt==2:raise
   time.sleep(2)

def main():
 target=ROOT/'data/deepset';target.mkdir(parents=True,exist_ok=True)
 meta=get('https://huggingface.co/api/datasets/deepset/prompt-injections')
 if meta['sha']!=TARGET_REV:raise RuntimeError('Upstream revision changed; do not silently replace evidence')
 rows=[]
 for split in ['train','test']:
  offset=0
  while True:
   u='https://datasets-server.huggingface.co/rows?'+urlencode({'dataset':'deepset/prompt-injections','config':'default','split':split,'offset':offset,'length':100})
   a=get(u)
   rows.extend({**r['row'],'official_split':split,'row_idx':r['row_idx']} for r in a['rows'])
   offset+=len(a['rows'])
   if offset>=a['num_rows_total']:break
 if get('https://huggingface.co/api/datasets/deepset/prompt-injections')['sha']!=TARGET_REV:raise RuntimeError('Revision changed while downloading')
 data=json.dumps(rows,ensure_ascii=False,indent=2).encode();(target/'corpus.json').write_bytes(data)
 info={'dataset':'deepset/prompt-injections','revision':TARGET_REV,'source_url':'https://huggingface.co/datasets/deepset/prompt-injections','license_declared':meta.get('cardData',{}).get('license'),'row_count':len(rows),'sha256':hashlib.sha256(data).hexdigest(),'retrieval':'Dataset viewer rows API; repository revision checked before and after retrieval'}
 (target/'source.json').write_text(json.dumps(info,indent=2))
 print(info,flush=True)
if __name__=='__main__':main()
