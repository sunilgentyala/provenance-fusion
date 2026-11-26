"""Forged-link remedies for the deletion envelope (revision, Nov 2026).

Each variant changes only WHICH hypotheses enter the family; the group means and the exact
deletion extrema are those of core.deletion_envelope. Containment (Proposition 1) holds for a
variant whenever the true partition is retained by its rule.

variants
  base          paper's family (thresholds 0.25, 0.55, 0.85)
  floor         unverified links below FLOOR confidence are ignored in every hypothesis
  minm          hypotheses with at most b groups are discarded (all discarded -> vacuous)
  verified      unverified links never merge groups (only verified links merge)
  weighted      keep hypotheses whose independent-link likelihood is >= EPS times the best one
  floor_minm    floor then minm
"""
from math import log
from .core import canonicalize, deletion_envelope, FusionResult

FLOOR = 0.70
EPS = 0.05
THRESHOLDS = (0.25, 0.55, 0.85)


def _components(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return tuple(sorted(tuple(g) for g in groups.values()))


def hypotheses(evidence, links, variant='base', thresholds=THRESHOLDS, floor=FLOOR, eps=EPS, budget=1):
    items, edges = canonicalize(evidence, links)
    if variant in ('floor', 'floor_minm'):
        edges = [e for e in edges if e[3] or e[2] >= floor]
    if variant == 'verified':
        edges = [e for e in edges if e[3]]
    fam = {}
    for t in thresholds:
        sel = [(a, b) for a, b, c, v in edges if v or c >= t]
        part = _components(len(items), sel)
        if variant == 'weighted':
            lw = 0.0
            inside = lambda a, b: any(a in g and b in g for g in part)
            for a, b, c, v in edges:
                c = min(max(c, 1e-3), 1 - 1e-3) if not v else 1.0
                if inside(a, b): lw += log(c)
                elif v: lw += -50.0
                else: lw += log(1 - c)
            fam[part] = lw
        else:
            fam[part] = 0.0
    parts = list(fam)
    if variant == 'weighted':
        best = max(fam.values()); parts = [p for p in parts if fam[p] >= best + log(eps)]
    if variant in ('minm', 'floor_minm'):
        parts = [p for p in parts if len(p) > budget]
    return items, parts


def fuse_variant(evidence, links, variant='base', budget=1, **kw):
    items, parts = hypotheses(evidence, links, variant, budget=budget, **kw)
    if not items or not parts:
        return FusionResult(0., 1., .5, len(items), 0, 0, 0, budget)
    bounds, sizes = [], []
    for g in parts:
        vals = [sum(items[i].risk for i in grp) / len(grp) for grp in g]
        bounds.append(deletion_envelope(vals, budget)); sizes.append(len(g))
    lo, hi = min(b[0] for b in bounds), max(b[1] for b in bounds)
    return FusionResult(lo, hi, (lo + hi) / 2, len(items), len(parts), min(sizes), max(sizes), budget)
