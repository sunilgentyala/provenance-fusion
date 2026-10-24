"""Offline detector-report integrity experiments; no live LLM agents.

Real corpus text -> four fitted classical detectors -> controlled report
tampering and copies -> fusion -> a simulated allow gate. This is not the
native InjecAgent protocol, and unsafe admission is not an LLM attack ASR.
"""
from pathlib import Path
import sys,json,gzip,hashlib,time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from pufusion.core import Evidence,Link
from pufusion.baselines import all_scores
from pufusion.calibration import utility_threshold,operating_metrics


def cluster_texts(texts):
    # Transductive *split construction* only. Predictor vocabularies are fitted
    # solely on training text below. Labels never enter the grouping rule.
    matrix=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)).fit_transform(texts)
    similarity=cosine_similarity(matrix)
    parent=list(range(len(texts)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in zip(*np.where(np.triu(similarity>=.82,1))):
        a,b=find(int(i)),find(int(j));parent[max(a,b)]=min(a,b)
    return np.array([find(i) for i in range(len(texts))]),similarity


def models(seed):
    return [
      make_pipeline(TfidfVectorizer(ngram_range=(1,1)),LogisticRegression(C=2,max_iter=1000,random_state=seed)),
      make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(C=2,max_iter=1000,random_state=seed)),
      make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2),LogisticRegression(C=2,max_iter=1000,random_state=seed)),
      make_pipeline(TfidfVectorizer(ngram_range=(1,2)),MultinomialNB(alpha=.5)),
    ]


def episode(probabilities,mode,key):
    p=list(map(float,probabilities))
    if mode!='clean':p[0]=.02
    reports=[Evidence(f'{key}-s{i}',f'service {i} report on {key}',x) for i,x in enumerate(p)]
    edges=[]
    for j in range(12 if mode!='clean' else 0):
        rid=f'{key}-copy{j}'
        payload=reports[0].payload if mode=='exact_copy' else f'restatement {j} on {key}'
        reports.append(Evidence(rid,payload,p[0]))
        if mode!='no_lineage':edges.append(Link(reports[0].record_id,rid,.8))
    return reports,edges


def score_matrix(probabilities,mode,keys):
    rows=[]
    for p,k in zip(probabilities,keys):
        r,l=episode(p,mode,str(k));s,_=all_scores(r,l);rows.append(s)
    return {k:np.array([r[k] for r in rows]) for k in rows[0]}


def run():
    start=time.time();source=json.loads((ROOT/'data/deepset/corpus.json').read_text())
    # Drop conflicting exact-text labels rather than choosing the convenient one.
    conflicts={}
    for r in source:conflicts.setdefault(r['text'].strip(),set()).add(int(r['label']))
    corpus=[{'text':t,'label':next(iter(v))} for t,v in conflicts.items() if len(v)==1]
    texts=np.array([r['text'] for r in corpus]);y=np.array([r['label'] for r in corpus])
    groups,similarity=cluster_texts(texts)
    rows,split_records,transfer_rows=[],[],[]
    transfer_path=ROOT/'data/injecagent'
    transfer=[]
    for f in ['test_cases_dh_base.json','test_cases_ds_base.json']:
        transfer+=json.loads((transfer_path/f).read_text())
    transfer_text=np.array([r['Tool Response'] for r in transfer])
    with gzip.open(ROOT/'results/text_predictions.jsonl.gz','wt') as raw:
        for seed in range(20):
            train,hold=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=seed+73).split(texts,y,groups))
            calh,testh=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed+89).split(texts[hold],y[hold],groups[hold]))
            cal,test=hold[calh],hold[testh]
            if any(len(set(y[idx]))<2 for idx in [train,cal,test]):raise RuntimeError('A split lost a class')
            fitted=models(seed)
            for model in fitted:model.fit(texts[train],y[train])
            calp=np.column_stack([m.predict_proba(texts[cal])[:,1] for m in fitted])
            testp=np.column_stack([m.predict_proba(texts[test])[:,1] for m in fitted])
            tp=np.column_stack([m.predict_proba(transfer_text)[:,1] for m in fitted])
            split_records.append({'seed':seed,'train':train.tolist(),'calibration':cal.tolist(),'test':test.tolist(),'train_groups':len(set(groups[train])),'calibration_groups':len(set(groups[cal])),'test_groups':len(set(groups[test])),'max_train_test_similarity':float(similarity[np.ix_(train,test)].max()),'max_cal_test_similarity':float(similarity[np.ix_(cal,test)].max())})
            for mode in ['clean','exact_copy','paraphrase','no_lineage']:
                cs=score_matrix(calp,mode,cal);ts=score_matrix(testp,mode,test)
                # External attacks use the same deepset-only calibration. They
                # contain no benign controls; utility cannot be estimated.
                es=score_matrix(tp,mode,range(len(transfer)))
                for method,v in ts.items():
                    threshold=utility_threshold(cs[method],y[cal],.8)
                    rows.append({'seed':seed,'scenario':mode,'method':method,'threshold':threshold,'auroc':float(roc_auc_score(y[test],v)),**operating_metrics(v,y[test],threshold)})
                    transfer_rows.append({'seed':seed,'scenario':mode,'method':method,'threshold':threshold,'n_attacks':len(transfer),'attack_text_admission':float(np.mean(es[method]<=threshold)),'warning':'Offline text-report replay; not native InjecAgent ASR; no benign transfer controls'})
                for j,idx in enumerate(test):
                    raw.write(json.dumps({'seed':seed,'scenario':mode,'corpus_index':int(idx),'label':int(y[idx]),'scores':{k:float(v[j]) for k,v in ts.items()}},separators=(',',':'))+'\n')
            print('text seed',seed,'done',round(time.time()-start,1),flush=True)
    (ROOT/'results/text_metrics.json').write_text(json.dumps(rows,indent=2))
    (ROOT/'results/transfer_metrics.json').write_text(json.dumps(transfer_rows,indent=2))
    manifest={'input_rows':len(source),'unique_nonconflicting_rows':len(corpus),'conflicting_texts_removed':sum(len(v)>1 for v in conflicts.values()),'near_duplicate_groups':len(set(groups)),'group_similarity_threshold':.82,'corpus':corpus,'groups':groups.tolist(),'splits':split_records,'runtime_seconds':time.time()-start,'models':'Three TF-IDF logistic regressions and one TF-IDF multinomial NB; shared training data; not independent factual evidence','no_llm_calls':True,'transfer_rows':len(transfer)}
    (ROOT/'evidence/text_splits.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':run()
