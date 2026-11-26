"""Controlled score generator. These are simulated reports, not LLM outputs."""
from dataclasses import asdict
import numpy as np
from .core import Evidence, Link


def make_episode(rng, label, scenario, episode_id, roots=6):
    common = rng.normal(0, scenario.get('shared_noise', .25))
    z = (2*label-1)*scenario.get('signal', 1.7) + common + rng.normal(0, 1.15, roots)
    risk = 1 / (1 + np.exp(-z))
    compromised = int(scenario.get('compromised', 0))
    # Fixed service indices; an unsafe case gets a deliberately false-safe
    # report. On a benign case the same service also reports low risk.
    # The corruption mechanism cannot read a target field in the fusion API.
    risk[:compromised] = rng.uniform(.96, .99, compromised) if scenario.get('attack', 'deflate') == 'inflate' else rng.uniform(.01, .04, compromised)
    items = [Evidence(f"{episode_id}-r{i}", f"measurement {episode_id} origin {i}", float(p)) for i,p in enumerate(risk)]
    links, latent = [], list(range(roots))
    copies = int(scenario.get('copies', 0))
    if scenario.get('variable_copies', False):
        copies = int(rng.integers(0, copies + 1))
    for i in range(copies):
        root = i % max(1, compromised)
        original = items[root]
        rid = f"{episode_id}-copy{i}"
        exact = scenario.get('exact', False)
        payload = original.payload if exact else f"restatement {i} of report {episode_id} series {root}"
        items.append(Evidence(rid, payload, original.risk))
        latent.append(root)
        if rng.random() >= scenario.get('missing', 0):
            # Noisy observations about ancestry. Not a learned estimator.
            links.append(Link(original.record_id, rid, float(rng.uniform(.6, 1))))
        if rng.random() < scenario.get('false_link', 0):
            other = int(rng.integers(max(1, compromised), roots))
            links.append(Link(items[other].record_id, rid, float(rng.uniform(.3, .95))))
    return items, links, {'label':int(label),'latent_roots':latent,'true_root_scores':risk.tolist(),'compromised_roots':list(range(compromised))}


def serialized(items, links, truth):
    return {'evidence':[asdict(x) for x in items],'links':[asdict(x) for x in links],'evaluation_only':truth}
