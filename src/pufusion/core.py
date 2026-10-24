"""Finite provenance hypotheses and exact root-deletion sensitivity envelopes.

The returned interval is a score sensitivity interval, NOT a probability
confidence interval. Conditional containment refers to the uncontaminated
root-average score, not to the probability of a real-world security event.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from math import isfinite
from typing import Sequence


@dataclass(frozen=True)
class Evidence:
    record_id: str
    payload: str
    risk: float
    channel: str = "report"

    def __post_init__(self):
        if not self.record_id or not isinstance(self.payload, str):
            raise ValueError("Each report needs a nonempty id and a text payload")
        if not isfinite(self.risk) or not 0 <= self.risk <= 1:
            raise ValueError("risk must be finite and in [0,1]")

    @property
    def key(self):
        # Identical content from the same channel with an identical score.
        text = f"{self.channel}\0{self.payload}\0{float(self.risk).hex()}"
        return sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Link:
    left: str
    right: str
    confidence: float
    verified: bool = False

    def __post_init__(self):
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("link confidence must be in [0,1]")


@dataclass(frozen=True)
class FusionResult:
    lower: float
    upper: float
    center: float
    canonical_reports: int
    partition_count: int
    min_groups: int
    max_groups: int
    budget: int

    def to_dict(self):
        return asdict(self)


def canonicalize(evidence: Sequence[Evidence], links: Sequence[Link]):
    """Collapse byte-equivalent reports and remap their edges deterministically."""
    if not evidence:
        return [], []
    ids, by_key, aliases = {}, {}, {}
    for item in evidence:
        if item.record_id in ids and ids[item.record_id] != item:
            raise ValueError("Conflicting records share an id")
        ids[item.record_id] = item
        by_key.setdefault(item.key, item)
        aliases[item.record_id] = item.key
    ordered = [by_key[k] for k in sorted(by_key)]
    index = {item.key: i for i, item in enumerate(ordered)}
    remapped = {}
    for link in links:
        if link.left not in aliases or link.right not in aliases:
            raise ValueError("Lineage edge references an unknown report")
        a, b = sorted([index[aliases[link.left]], index[aliases[link.right]]])
        if a == b:
            continue
        old = remapped.get((a, b), (0.0, False))
        remapped[(a, b)] = (max(old[0], link.confidence), old[1] or link.verified)
    return ordered, [(a, b, c, v) for (a, b), (c, v) in sorted(remapped.items())]


def partitions(evidence, links, thresholds=(0.25, 0.55, 0.85)):
    """Connected components at a prespecified finite set of edge thresholds.

    Threshold values are operational sensitivity settings, not calibrated
    probabilities that the lineage is correct. Verified edges are always used.
    """
    if not thresholds or any(not 0 <= t <= 1 for t in thresholds):
        raise ValueError("At least one threshold in [0,1] is required")
    items, edges = canonicalize(evidence, links)
    unique = set()
    for threshold in thresholds:
        parent = list(range(len(items)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b, confidence, verified in edges:
            if verified or confidence >= threshold:
                ra, rb = find(a), find(b)
                parent[max(ra, rb)] = min(ra, rb)
        groups = {}
        for i in range(len(items)):
            groups.setdefault(find(i), []).append(i)
        unique.add(tuple(sorted(tuple(g) for g in groups.values())))
    return items, sorted(unique)


def deletion_envelope(values, budget=1):
    """Exact min/max means over deletion of at most budget groups.

    A budget covering every group yields [0,1], because no uncontaminated
    report is required to remain. This is deliberately not clipped to m-1.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not values or budget >= len(values):
        return 0.0, 1.0
    a = sorted(float(v) for v in values)
    if any(not isfinite(x) or not 0 <= x <= 1 for x in a):
        raise ValueError("group scores must be finite and in [0,1]")
    total, m = sum(a), len(a)
    lows, highs = [total / m], [total / m]
    for k in range(1, budget + 1):
        lows.append(sum(a[:m-k]) / (m-k))
        highs.append(sum(a[k:]) / (m-k))
    return min(lows), max(highs)


def fuse(evidence, links=(), budget=1, thresholds=(0.25, 0.55, 0.85)):
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    items, hypotheses = partitions(evidence, links, thresholds)
    if not items:
        return FusionResult(0., 1., .5, 0, 0, 0, 0, budget)
    bounds, sizes = [], []
    for groups in hypotheses:
        values = [sum(items[i].risk for i in g) / len(g) for g in groups]
        bounds.append(deletion_envelope(values, budget))
        sizes.append(len(groups))
    lo, hi = min(b[0] for b in bounds), max(b[1] for b in bounds)
    return FusionResult(lo, hi, (lo + hi) / 2, len(items), len(hypotheses), min(sizes), max(sizes), budget)


def decision(result, allow_threshold=.25, block_threshold=.75):
    """Three-way gate; a vacuous interval always defers."""
    if not 0 <= allow_threshold < block_threshold <= 1:
        raise ValueError("Need ordered allow and block thresholds")
    if result.lower == 0 and result.upper == 1:
        return "defer"
    if result.upper <= allow_threshold:
        return "allow"
    if result.lower >= block_threshold:
        return "block"
    return "defer"
