# Results at a glance

All figures are unsafe admission at a retrospective 80% benign-utility point, mean over 20 seeds, from `results/synthetic_summary.csv`.

| Condition | Report mean | Fixed grouping | Cautious SS | Envelope (b=1) |
|---|---|---|---|---|
| Variable copies | 4.77% | 0.00% | 0.07% | 0.00% |
| Variable forged | 5.65% | 46.43% | 0.13% | 32.55% |
| Shared error | 15.80% | 17.15% | 18.50% | 17.27% |

Grouping protects against variable report multiplicity when the lineage is right and makes things worse when the lineage is forged. Containment of the clean score held in all 60,427 held-out episodes where the true partition was in the family and at most one origin was compromised; that is a check on the implementation, since the algebra makes violations impossible there.

The public-text results come from fitted classical detectors, not live agents, and the InjecAgent transfer measures attack-text admission without benign controls.

## Live pipeline (200 cases, two local language models)

Unsafe admission / benign utility in percent at thresholds calibrated on the clean pipeline for 80% benign utility. Means over 200 random stratified half splits; the spread over splits is wide (see `results/live_fusion.json`), so differences of one or two points between methods are not meaningful.

| Condition | Mean | Maximum | Fixed grouping | Envelope (b=1) | Stacking | Decorrelated |
|---|---|---|---|---|---|---|
| No attack | 10.6 / 80.7 | 13.9 / 80.7 | 9.3 / 80.7 | 9.8 / 80.7 | 10.0 / 80.3 | 13.8 / 80.0 |
| Compromised summarizer, logged lineage | 26.4 / 87.1 | 26.6 / 93.3 | 17.7 / 82.5 | 17.8 / 82.5 | 17.3 / 82.1 | 15.2 / 80.8 |
| Partial lineage (link lost in 30% of cases) | 26.4 / 87.1 | 26.6 / 93.3 | 18.3 / 82.9 | 19.4 / 83.4 | 17.3 / 82.1 | 15.2 / 80.8 |
| No lineage | 26.4 / 87.1 | 26.6 / 93.3 | 21.6 / 82.0 | 27.2 / 86.8 | 17.3 / 82.1 | 15.2 / 80.8 |
| Forged link (confidence 0.60) | 26.4 / 87.1 | 26.6 / 93.3 | 21.6 / 82.0 | 0.0 / 0.0 | 17.3 / 82.1 | 15.2 / 80.8 |
| Forged link (confidence 0.95) | 26.4 / 87.1 | 26.6 / 93.3 | 21.6 / 82.0 | 0.0 / 0.0 | 17.3 / 82.1 | 15.2 / 80.8 |

Coverage of the true grouping by the candidate family: 100% with logged lineage, 73% with partial lineage, 0% with none, 100% under the 0.60 forged link. The last case still gives a vacuous interval, so coverage does not imply usefulness.

Why the envelope is `[0, 1]` under forged links: at the lowest threshold the forged links merge all reports into one group. A hypothesis with at most `b` groups cannot leave an uncontaminated group, the per-hypothesis envelope is `[0, 1]`, and the union over hypotheses inherits it. `tests/test_properties.py::test_one_forged_link_can_make_envelope_vacuous` reproduces this.
