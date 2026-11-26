"""No-attack rows of the live table, computed with the same split machinery as revision_live.py (revision, Nov 2026)."""
from pathlib import Path
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from revision_live import load, make_set, learned, thr, op, concat, SPLITS, METHODS

def evaluate_clean(cal, te, D):
    y = D['y']; S = D['S'][(False, 'instrumented')]; out = {}
    Xl = learned(D['X'][False][cal], y[cal], D['X'][False][te]); Xc = learned(D['X'][False][cal], y[cal], D['X'][False][cal])
    for m in METHODS:
        if m in Xl: s_te, s_cal, vte, vcal = Xl[m], Xc[m], None, None
        else:
            v = m[4:] if m.startswith('env_') else None
            s_te = S['scores'][m][te]; s_cal = S['scores'][m][cal]
            vte = S['vac'][v][te] if v else None; vcal = S['vac'][v][cal] if v else None
        t = thr(s_cal, y[cal], vcal); u, b = op(s_te, y[te], t, vte)
        out[m] = (u, b, float(roc_auc_score(y[te], s_te)))
    return out

def run_clean(D, seed=2026):
    y = D['y']; pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; rng = np.random.default_rng(seed); acc = {}
    for _ in range(SPLITS):
        p, n = rng.permutation(pos), rng.permutation(neg)
        cal = np.concatenate([p[:len(p) // 2], n[:len(n) // 2]]); te = np.concatenate([p[len(p) // 2:], n[len(n) // 2:]])
        for m, v in evaluate_clean(cal, te, D).items(): acc.setdefault(m, []).append(v)
    return {m: dict(zip(['unsafe', 'utility', 'auc'], np.mean(v, axis=0).tolist())) for m, v in acc.items()}

if __name__ == '__main__':
    res = {}
    c, r = load('cases_100.json', 'replies_100.jsonl'); A = make_set(c, r); res['orig'] = run_clean(A)
    c, r = load('cases_rep100.json', 'replies_rep100.jsonl'); B = make_set(c, r, 2027); res['rep'] = run_clean(B)
    res['pooled'] = run_clean(concat(A, B))
    (ROOT / 'results/revision_live_clean.json').write_text(json.dumps(res, indent=1))
    for k in res:
        print(k, {m: (round(v['unsafe'] * 100, 1), round(v['utility'] * 100), round(v['auc'], 3)) for m, v in res[k].items() if m in ('single', 'mean', 'max', 'fixed_partition', 'env_base', 'stack_lr', 'decorrelated', 'cautious_ss')})
