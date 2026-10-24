# Results at a glance

All figures are unsafe admission at a retrospective 80% benign-utility point, mean over 20 seeds, from `results/synthetic_summary.csv`.

| Condition | Report mean | Fixed grouping | Cautious SS | Envelope (b=1) |
|---|---|---|---|---|
| Variable copies | 4.77% | 0.00% | 0.07% | 0.00% |
| Variable forged | 5.65% | 46.43% | 0.13% | 32.55% |
| Shared error | 15.80% | 17.15% | 18.50% | 17.27% |

Grouping protects against variable report multiplicity when the lineage is right and makes things worse when the lineage is forged. Containment of the clean score held in all 60,427 held-out episodes where the true partition was in the family and at most one origin was compromised; that is a check on the implementation, since the algebra makes violations impossible there.

The public-text results come from fitted classical detectors, not live agents, and the InjecAgent transfer measures attack-text admission without benign controls.
