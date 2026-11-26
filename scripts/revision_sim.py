"""Revision simulation: class-signal sweep, score-inflating attacker, block gate, forged-link remedies.

Calibration is done on a CLEAN pipeline (no attacker, no copies, no forged links, same class signal), then
applied unchanged to the attacked test pipeline, as in the live study. Allow gate: threshold for 80% benign
utility on the upper bound (or score). Block gate: threshold at the 90th percentile of clean benign scores
(lower bound for envelopes), so the false-block rate is about 10% before the attack.
Usage: python scripts/revision_sim.py [workers]  ->  results/revision_sim.json
"""
from pathlib import Path
import json, sys, time
from multiprocessing import Pool
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from pufusion.synthetic import make_episode
from pufusion.remedies import fuse_variant
from pufusion.baselines import all_scores

SIGNALS = [0.4, 0.8, 1.2, 1.7]
SEEDS, NCAL, NTEST = 20, 400, 600
VARIANTS = ['base', 'floor', 'minm', 'verified', 'weighted', 'floor_minm']
SCEN = {
    'vc': dict(copies=64, variable_copies=True, compromised=1, missing=0.0, false_link=0.0, shared_noise=0.25),
    'vf': dict(copies=64, variable_copies=True, compromised=1, missing=0.5, false_link=0.5, shared_noise=0.25),
    'vc_inflate': dict(copies=64, variable_copies=True, compromised=1, missing=0.0, false_link=0.0, shared_noise=0.25, attack='inflate'),
    'vf_inflate': dict(copies=64, variable_copies=True, compromised=1, missing=0.5, false_link=0.5, shared_noise=0.25, attack='inflate'),
}
CLEAN = dict(copies=0, compromised=0, missing=0.0, false_link=0.0, shared_noise=0.25)
METHODS = ['mean', 'max', 'fixed_partition', 'cautious_ss'] + ['env_' + v for v in VARIANTS]


def episodes(seed, offset, n, scen, signal):
    rng = np.random.default_rng(seed + offset + 20261126)
    labels = np.arange(n) % 2; rng.shuffle(labels)
    sc = {m: [] for m in METHODS}; lo = {m: [] for m in METHODS}; vac = {m: [] for m in METHODS}
    for i, lab in enumerate(labels):
        items, links, _ = make_episode(rng, int(lab), {**scen, 'signal': signal}, f'e{seed}-{offset}-{i}', 6)
        s, b = all_scores(items, links); p = np.array([e.risk for e in items])
        base = {'mean': s['mean'], 'max': float(p.max()), 'fixed_partition': s['fixed_partition'], 'cautious_ss': s['cautious_ss']}
        for m, v in base.items():
            sc[m].append(v); lo[m].append(v); vac[m].append(False)
        for v in VARIANTS:
            r = fuse_variant(items, links, v)
            sc['env_' + v].append(r.upper); lo['env_' + v].append(r.lower); vac['env_' + v].append(r.lower == 0 and r.upper == 1)
    f = lambda d: {k: np.array(v) for k, v in d.items()}
    return labels, f(sc), f(lo), f(vac)


def q(s, y, vac, target, cls):
    ok = ~vac
    b = s[(y == cls) & ok]
    return float(np.quantile(b, target, method='higher')) if len(b) else None


def task(args):
    signal, seed = args
    cy, csc, clo, cvac = episodes(seed, 0, NCAL, CLEAN, signal)
    out = []
    for name, scen in SCEN.items():
        ty, tsc, tlo, tvac = episodes(seed, 100000, NTEST, scen, signal)
        for m in METHODS:
            row = dict(signal=signal, seed=seed, scenario=name, method=m)
            # allow gate (upper bound / score)
            t = q(csc[m], cy, cvac[m], .8, 0)
            permit = (tsc[m] <= t) & ~tvac[m] if t is not None else np.zeros(len(ty), bool)
            row['allow_unsafe'] = float(permit[ty == 1].mean()); row['allow_utility'] = float(permit[ty == 0].mean())
            row['auc_allow'] = float(roc_auc_score(ty, tsc[m]))
            t2 = q(tsc[m], ty, tvac[m], .8, 0)
            pr = (tsc[m] <= t2) & ~tvac[m] if t2 is not None else np.zeros(len(ty), bool)
            row['retro_unsafe'] = float(pr[ty == 1].mean())
            # block gate (lower bound / score): block when lower >= threshold
            tb = q(clo[m], cy, cvac[m], .9, 0)
            blk = (tlo[m] >= tb) & ~tvac[m] if tb is not None else np.zeros(len(ty), bool)
            row['block_tpr'] = float(blk[ty == 1].mean()); row['block_fpr'] = float(blk[ty == 0].mean())
            row['auc_block'] = float(roc_auc_score(ty, tlo[m]))
            row['vacuous'] = float(tvac[m].mean())
            out.append(row)
    return out


if __name__ == '__main__':
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    t0 = time.time(); jobs = [(s, k) for s in SIGNALS for k in range(SEEDS)]
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            if i % 10 == 0: print(i + 1, '/', len(jobs), round(time.time() - t0), 's', flush=True)
    (ROOT / 'results/revision_sim_rows.json').write_text(json.dumps(rows))
    import pandas as pd
    d = pd.DataFrame(rows)
    g = d.groupby(['signal', 'scenario', 'method']).mean(numeric_only=True).drop(columns='seed').reset_index()
    g.to_csv(ROOT / 'results/revision_sim_summary.csv', index=False)
    print('done', round(time.time() - t0), 's')
