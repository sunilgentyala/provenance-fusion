"""Transparent baselines; no method receives latent origin or target labels."""
import numpy as np
from .core import canonicalize, partitions, fuse


def evidence_theory(values, cautious=False):
    """Binary simple-support Dempster/cautious combination and pignistic map.

    Each p maps to mass |2p-1| on its favored singleton and remaining mass
    on the frame. Cautious combination uses max support on each singleton
    (min canonical weight), then conjunctive combination. Pignistic scores
    normalize nonempty mass. This is NOT arbitrary-BBA cautious combination.
    """
    values = np.asarray(values)
    support = np.abs(2 * values - 1)
    positive = support[values > .5]
    negative = support[values < .5]
    if cautious:
        pos = float(positive.max()) if len(positive) else 0.
        neg = float(negative.max()) if len(negative) else 0.
        # Survival form avoids cancellation under nearly total conflict.
        up, un = 1-pos, 1-neg
    else:
        up = float(np.prod(1-positive))
        un = float(np.prod(1-negative))
    m1, m0, ignorance = (1-up)*un, (1-un)*up, up*un
    denominator = m1 + m0 + ignorance
    return float((m1 + ignorance / 2) / denominator) if denominator > 1e-280 else .5


def all_scores(evidence, links):
    p = np.array([e.risk for e in evidence])
    canonical, _ = canonicalize(evidence, links)
    cp = np.array([e.risk for e in canonical])
    items, fixed = partitions(evidence, links, (.55,))
    means = [np.mean([items[i].risk for i in group]) for group in fixed[0]]
    robust = fuse(evidence, links, 1)
    no_budget = fuse(evidence, links, 0)
    q = np.clip(p, 1e-12, 1-1e-12)
    logodds = np.log(q / (1-q)).mean()
    return {
        "single": float(p[0]),
        "mean": float(p.mean()),
        "median": float(np.median(p)),
        "log_pool": float(1 / (1 + np.exp(-logodds))),
        "exact_dedup": float(cp.mean()),
        "fixed_partition": float(np.mean(means)),
        "dempster_ss": evidence_theory(p),
        "cautious_ss": evidence_theory(p, True),
        "envelope_b0": no_budget.upper,
        "envelope_b1": robust.upper,
        "envelope_center": robust.center,
    }, robust
