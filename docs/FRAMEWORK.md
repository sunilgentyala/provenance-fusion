# Framework specification

## Boundary

The fusion module accepts measured risk reports and observed lineage relationships. It must not receive the true target label, latent synthetic origins, or benchmark attack success as inference features. Detector output, source authenticity, source dependence, and security ground truth are separate objects.

## Inputs

Each Evidence object has `record_id`, `payload`, `risk` in [0,1], and `channel`. Each Link has `left`, `right`, `confidence` in [0,1], and `verified`. A verified link is trusted because of an external verification process; the fusion code does not implement signatures or authenticate remote services.

Equivalent reports have identical payload, channel, and exact numerical score. Canonicalization preserves new link information. Changed scores are not equivalent retransmissions. The graph is interpreted as an undirected grouping graph, not as a causal DAG.

## Algorithm

1. Validate report scores, identifiers, and referenced endpoints.
2. Collapse equivalent records and remap links.
3. Compute connected components at the fixed thresholds 0.25, 0.55, and 0.85, always including verified links.
4. Remove duplicate partitions.
5. Average reports within each group and weight groups equally.
6. Sort group scores and compute exact extrema after up to b group deletions.
7. Take extrema across the finite partition family.
8. Return bounds, midpoint, group counts, and partition counts.

If a candidate has at most b groups, return [0,1]. This means insufficient uncontaminated information; never silently reduce the assumed attack budget.

## Output interpretation

An interval can conditionally contain the uncontaminated source-average score while failing to contain a real event probability. Correct scores are not guaranteed by correct provenance. A useful allow threshold requires labeled validation and an operational loss definition.

## Integration

Normalize external detector reports to the Evidence schema, attach independently collected lineage observations, and pass a trace to `scripts/fuse_trace.py`. The script reads payloads as data and never executes them. `evidence/example_trace.json` is a runnable example. This normalized trace interface is not a native AgentDojo or ASB runner.

A future live benchmark adapter must preserve the benchmark's legitimate task, tool results, state transitions, attack-success evaluator, and utility metric. It must collect provenance before observing the outcome. Do not create source links from the correct label or from whether an attack succeeded.
