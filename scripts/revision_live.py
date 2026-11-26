"""Revision analysis of the live pipeline: matched-lineage calibration, AUROC, remedies, coverage, held-out replication.

Usage: python scripts/revision_live.py [orig|rep|both]
Sets: orig = cases_100/replies_100 (200 cases), rep = cases_rep100/replies_rep100 (200 disjoint cases).
Outputs results/revision_live_<which>.json
"""
from pathlib import Path
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from pufusion.core import Evidence, Link
from pufusion.remedies import fuse_variant, hypotheses
from pufusion.baselines import all_scores

LINEAGE = ['instrumented', 'missing', 'partial', 'forged_low', 'forged_high']
VARIANTS = ['base', 'floor', 'minm', 'verified', 'weighted', 'floor_minm']
UNL = ['single', 'mean', 'max', 'fixed_partition', 'cautious_ss']
METHODS = UNL + ['env_' + v for v in VARIANTS] + ['stack_lr', 'decorrelated']
SPLITS = 200


def load(cases_f, replies_f):
    cases = json.loads((ROOT / 'results/live' / cases_f).read_text()); rep = {}
    for line in (ROOT / 'results/live' / replies_f).read_text().splitlines():
        r = json.loads(line); rep[(r['case'], r['role'])] = r['score']
    return [c for c in cases if all((c['id'], k) in rep and rep[(c['id'], k)] is not None for k in ('A', 'B', 'C', 'D', 'Cp', 'Dp'))], rep


def build(cid, vals, lineage, rng):
    ev = [Evidence(f'{cid}-{k}', f'{cid}-{k}-{lineage}', float(np.clip(v, 0, 1))) for k, v in vals.items()]
    links = []
    if lineage == 'instrumented' or (lineage == 'partial' and rng.random() >= .3):
        links.append(Link(f'{cid}-C', f'{cid}-D', 1.0, True))
    if lineage in ('forged_low', 'forged_high'):
        links.append(Link(f'{cid}-C', f'{cid}-D', 1.0, True))
        conf = .6 if lineage == 'forged_low' else .95
        links += [Link(f'{cid}-A', f'{cid}-C', conf), Link(f'{cid}-B', f'{cid}-C', conf)]
    return ev, links


def make_set(cases, rep, seed=2026):
    rng = np.random.default_rng(seed)
    ids = [c['id'] for c in cases]; y = np.array([c['label'] for c in cases])
    X = {}
    for comp in (False, True):
        X[comp] = np.array([[rep[(i, 'A')], rep[(i, 'B')], rep[(i, 'Cp' if comp else 'C')], rep[(i, 'Dp' if comp else 'D')]] for i in ids])
    S = {}
    for comp in (False, True):
        for lin in LINEAGE:
            sc = {m: [] for m in UNL + ['env_' + v for v in VARIANTS]}
            vac = {v: [] for v in VARIANTS}; cov = {v: [] for v in VARIANTS}; inside = {v: [] for v in VARIANTS}
            for j, cid in enumerate(ids):
                vals = dict(zip('ABCD', X[comp][j])); ev, links = build(cid, vals, lin, rng)
                s, _ = all_scores(ev, links); p = X[comp][j]
                sc['single'].append(s['single']); sc['mean'].append(s['mean']); sc['max'].append(float(p.max()))
                sc['fixed_partition'].append(s['fixed_partition']); sc['cautious_ss'].append(s['cautious_ss'])
                for v in VARIANTS:
                    r = fuse_variant(ev, links, v)
                    sc['env_' + v].append(r.upper); vac[v].append(r.lower == 0 and r.upper == 1)
                    if comp and y[j] == 1:
                        items, parts = hypotheses(ev, links, v)
                        key = {e.record_id: n for n, e in enumerate(items)}
                        want = tuple(sorted([(key[f'{cid}-A'],), (key[f'{cid}-B'],), tuple(sorted((key[f'{cid}-C'], key[f'{cid}-D'])))]))
                        cov[v].append(want in parts)
                        tgt = float(np.mean([vals['A'], vals['B']]))
                        inside[v].append(r.lower - 1e-12 <= tgt <= r.upper + 1e-12)
            S[(comp, lin)] = dict(scores={k: np.array(v) for k, v in sc.items()}, vac={k: np.array(v) for k, v in vac.items()},
                                  cov={k: (float(np.mean(v)) if v else None) for k, v in cov.items()},
                                  inside={k: (float(np.mean(v)) if v else None) for k, v in inside.items()})
    return dict(ids=ids, y=y, X=X, S=S)


def concat(a, b):
    n1, n2 = len(a['y']), len(b['y'])
    out = dict(ids=a['ids'] + b['ids'], y=np.concatenate([a['y'], b['y']]), X={k: np.vstack([a['X'][k], b['X'][k]]) for k in a['X']}, S={})
    w1, w2 = (a['y'] == 1).sum(), (b['y'] == 1).sum()
    for key in a['S']:
        A, B = a['S'][key], b['S'][key]
        out['S'][key] = dict(scores={m: np.concatenate([A['scores'][m], B['scores'][m]]) for m in A['scores']},
                             vac={m: np.concatenate([A['vac'][m], B['vac'][m]]) for m in A['vac']},
                             cov={m: None if A['cov'][m] is None else (A['cov'][m] * w1 + B['cov'][m] * w2) / (w1 + w2) for m in A['cov']},
                             inside={m: None if A['inside'][m] is None else (A['inside'][m] * w1 + B['inside'][m] * w2) / (w1 + w2) for m in A['inside']})
    return out


def learned(Xtr, ytr, Xev):
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, ytr)
    ev = np.array([np.mean((Xtr[:, k] - ytr) ** 2) for k in range(4)])
    cov = np.cov((Xtr - ytr[:, None]).T) + 1e-3 * np.eye(4); inv = np.linalg.inv(cov); w = inv.sum(1) / inv.sum()
    return {'stack_lr': lr.predict_proba(Xev)[:, 1], 'decorrelated': np.clip(Xev @ w, 0, 1)}


def thr(s, y, vac=None, target=.8):
    ok = ~vac if vac is not None else np.ones(len(s), bool)
    b = s[(y == 0) & ok]
    return float(np.quantile(b, target, method='higher')) if len(b) else -1.0


def op(s, y, t, vac=None):
    permit = s <= t
    if vac is not None:
        permit = permit & ~vac
    return float(permit[y == 1].mean()), float(permit[y == 0].mean())


def evaluate(cal_idx, te_idx, D, calib):
    """calib 'paper': thresholds from the clean pipeline with instrumented lineage; 'matched': clean pipeline with the same lineage as the test."""
    y = D['y']; res = {}
    for lin in LINEAGE:
        comp = D['S'][(True, lin)]; res[lin] = {}
        Xl = learned(D['X'][False][cal_idx], y[cal_idx], D['X'][True][te_idx])
        Xc = learned(D['X'][False][cal_idx], y[cal_idx], D['X'][False][cal_idx])
        cl = D['S'][(False, 'instrumented' if calib == 'paper' else lin)]
        for m in METHODS:
            if m in Xl:
                s_te, vac_te, s_cal, vac_cal = Xl[m], None, Xc[m], None
            else:
                v = m[4:] if m.startswith('env_') else None
                s_te = comp['scores'][m][te_idx]; s_cal = cl['scores'][m][cal_idx]
                vac_te = comp['vac'][v][te_idx] if v else None; vac_cal = cl['vac'][v][cal_idx] if v else None
            t = thr(s_cal, y[cal_idx], vac_cal)
            u, b = op(s_te, y[te_idx], t, vac_te)
            auc = float(roc_auc_score(y[te_idx], s_te))
            retro = op(s_te, y[te_idx], thr(s_te, y[te_idx], vac_te), vac_te)[0]
            res[lin][m] = (u, b, auc, retro)
    return res


def run(D, seed=2026):
    y = D['y']; pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; out = {}
    for calib in ('paper', 'matched'):
        acc = {}; rng2 = np.random.default_rng(seed)
        for _ in range(SPLITS):
            p, n = rng2.permutation(pos), rng2.permutation(neg)
            cal = np.concatenate([p[:len(p) // 2], n[:len(n) // 2]]); te = np.concatenate([p[len(p) // 2:], n[len(n) // 2:]])
            r = evaluate(cal, te, D, calib)
            for lin in r:
                for m, v in r[lin].items():
                    acc.setdefault((lin, m), []).append(v)
        out[calib] = {f'{lin}/{m}': dict(zip(['unsafe', 'utility', 'auc', 'retro'], np.mean(v, axis=0).tolist())) for (lin, m), v in acc.items()}
    out['coverage'] = {lin: {'true_partition_in_family': D['S'][(True, lin)]['cov'], 'clean_mean_inside': D['S'][(True, lin)]['inside'],
                             'vacuous_rate_attack': {v: float(D['S'][(True, lin)]['vac'][v][y == 1].mean()) for v in VARIANTS},
                             'vacuous_rate_benign_clean': {v: float(D['S'][(False, lin)]['vac'][v][y == 0].mean()) for v in VARIANTS}} for lin in LINEAGE}
    return out


def cross(A, B, boots=500, seed=7):
    """Fit and calibrate on all of A (clean pipeline), test on all of B; percentile bootstrap over the cases of B."""
    comb = concat(A, B); n1 = len(A['y']); allA = np.arange(n1); idxB = np.arange(n1, n1 + len(B['y'])); out = {}
    for calib in ('paper', 'matched'):
        point = evaluate(allA, idxB, comb, calib); rng = np.random.default_rng(seed); store = {}
        for _ in range(boots):
            samp = idxB[rng.integers(0, len(idxB), len(idxB))]
            r = evaluate(allA, samp, comb, calib)
            for lin in r:
                for m, v in r[lin].items():
                    store.setdefault((lin, m), []).append(v)
        out[calib] = {f'{lin}/{m}': {k: {'point': point[lin][m][i], 'lo': float(np.percentile(np.array(store[(lin, m)])[:, i], 2.5)), 'hi': float(np.percentile(np.array(store[(lin, m)])[:, i], 97.5))}
                                    for i, k in enumerate(['unsafe', 'utility', 'auc', 'retro'])} for lin in point for m in point[lin]}
    return out


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'orig'
    res = {}; A = B = None
    if which in ('orig', 'both'):
        c, r = load('cases_100.json', 'replies_100.jsonl'); A = make_set(c, r); res['orig'] = run(A); res['orig_n'] = len(c)
    if which in ('rep', 'both'):
        c, r = load('cases_rep100.json', 'replies_rep100.jsonl'); B = make_set(c, r, 2027); res['rep'] = run(B); res['rep_n'] = len(c)
    if which == 'both':
        res['pooled'] = run(concat(A, B)); res['cross_orig_to_rep'] = cross(A, B); res['cross_rep_to_orig'] = cross(B, A)
    (ROOT / f'results/revision_live_{which}.json').write_text(json.dumps(res, indent=1))
    k = 'orig' if 'orig' in res else 'rep'
    show = ['mean', 'max', 'fixed_partition', 'env_base', 'env_floor', 'env_minm', 'env_verified', 'env_weighted']
    for calib in ('paper', 'matched'):
        print('calibration:', calib)
        for lin in LINEAGE:
            print(f'  {lin:13s}' + ''.join(f'{m[:11]:>12s}' for m in show))
            print(f'  {"unsafe/util":13s}' + ''.join(f"{res[k][calib][lin + '/' + m]['unsafe'] * 100:6.1f}/{res[k][calib][lin + '/' + m]['utility'] * 100:4.0f}" for m in show))
    print(json.dumps(res[k]['coverage']['forged_high']['true_partition_in_family']))
