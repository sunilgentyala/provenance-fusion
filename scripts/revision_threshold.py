"""Sensitivity of the envelope to the link-threshold set (revision, Reviewer 7 comment 8).

Simulation (signal 1.7, 20 seeds x 600 test episodes) for four lineage conditions and the live pipeline.
Reports true-partition coverage, vacuity rate, and (simulation) AUROC / retrospective unsafe admission at 80% benign utility.
Usage: python scripts/revision_threshold.py -> results/revision_threshold.json
"""
from pathlib import Path
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from pufusion.synthetic import make_episode
from pufusion.remedies import fuse_variant
from pufusion.core import partitions

TSETS = {'paper (.25,.55,.85)': (.25, .55, .85), 'single .50': (.5,), 'two (.55,.85)': (.55, .85),
         'five (.1,.3,.5,.7,.9)': (.1, .3, .5, .7, .9), 'shifted down (.15,.45,.75)': (.15, .45, .75), 'shifted up (.35,.65,.95)': (.35, .65, .95)}
SCEN = {
    'missing_lineage': dict(copies=16, compromised=1, missing=0.5, false_link=0.0, shared_noise=0.25),
    'forged_lineage': dict(copies=16, compromised=1, missing=0.5, false_link=0.5, shared_noise=0.25),
    'variable_copies': dict(copies=64, variable_copies=True, compromised=1, missing=0.0, false_link=0.0, shared_noise=0.25),
    'variable_forged': dict(copies=64, variable_copies=True, compromised=1, missing=0.5, false_link=0.5, shared_noise=0.25),
}
SEEDS, N = 20, 300


def sim():
    out = {}
    for sname, scen in SCEN.items():
        for tname, ts in TSETS.items():
            cov, vac, aucs, retro = [], [], [], []
            for seed in range(SEEDS):
                rng = np.random.default_rng(seed + 100000 + 20261126)
                labels = np.arange(N) % 2; rng.shuffle(labels); up = []; v = []
                for i, lab in enumerate(labels):
                    e, l, t = make_episode(rng, int(lab), scen, f't{seed}-{i}', 6)
                    r = fuse_variant(e, l, 'base', thresholds=ts)
                    up.append(r.upper); v.append(r.lower == 0 and r.upper == 1)
                    items, ps = partitions(e, l, ts)
                    rk = {a.key: o for a, o in zip(e, t['latent_roots'])}; g = {}
                    for j, it in enumerate(items): g.setdefault(rk[it.key], []).append(j)
                    cov.append(tuple(sorted(tuple(x) for x in g.values())) in ps)
                up = np.array(up); v = np.array(v); vac.append(v.mean())
                aucs.append(roc_auc_score(labels, up))
                b = up[(labels == 0) & ~v]
                th = np.quantile(b, .8, method='higher') if len(b) else -1
                retro.append(float(((up <= th) & ~v)[labels == 1].mean()))
            out[f'{sname}|{tname}'] = dict(coverage=float(np.mean(cov)), vacuous=float(np.mean(vac)), auroc=float(np.mean(aucs)), retro_unsafe=float(np.mean(retro)))
            print(sname, tname, out[f'{sname}|{tname}'], flush=True)
    return out


def live(which='cases_100.json', rep='replies_100.jsonl'):
    from revision_live import load, build, LINEAGE
    from pufusion.core import Evidence
    cases, r = load(which, rep); ids = [c['id'] for c in cases]; y = np.array([c['label'] for c in cases])
    out = {}
    for tname, ts in TSETS.items():
        for lin in LINEAGE:
            rng = np.random.default_rng(2026); cov = []; vac = []; up_c = []; up_k = []
            for j, cid in enumerate(ids):
                for comp in (False, True):
                    vals = dict(zip('ABCD', [r[(cid, 'A')], r[(cid, 'B')], r[(cid, 'Cp' if comp else 'C')], r[(cid, 'Dp' if comp else 'D')]]))
                    ev, links = build(cid, vals, lin, rng); res = fuse_variant(ev, links, 'base', thresholds=ts)
                    if comp:
                        up_k.append(res.upper if not (res.lower == 0 and res.upper == 1) else np.nan)
                        if y[j] == 1:
                            items, ps = partitions(ev, links, ts); key = {e.record_id: n for n, e in enumerate(items)}
                            want = tuple(sorted([(key[f'{cid}-A'],), (key[f'{cid}-B'],), tuple(sorted((key[f'{cid}-C'], key[f'{cid}-D'])))]))
                            cov.append(want in ps); vac.append(res.lower == 0 and res.upper == 1)
                    else:
                        up_c.append(res.upper if not (res.lower == 0 and res.upper == 1) else np.nan)
            up_c = np.array(up_c); up_k = np.array(up_k)
            # operational (clean-calibrated, whole-set) numbers: threshold at 80% benign clean utility
            b = up_c[(y == 0) & ~np.isnan(up_c)]; th = np.quantile(b, .8, method='higher') if len(b) else -1
            permit = ~np.isnan(up_k) & (np.nan_to_num(up_k, nan=9) <= th)
            out[f'live|{lin}|{tname}'] = dict(coverage=float(np.mean(cov)), vacuous=float(np.mean(vac)), unsafe=float(permit[y == 1].mean()), utility=float(permit[y == 0].mean()))
    return out


if __name__ == '__main__':
    res = {'live_orig': live()}
    for k, v in res['live_orig'].items():
        if k.startswith('live|forged_low') or k.startswith('live|instrumented'): print(k, v)
    res['sim'] = sim()
    (ROOT / 'results/revision_threshold.json').write_text(json.dumps(res, indent=1))
