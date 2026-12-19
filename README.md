# provenance-fusion

[![CI](https://github.com/sunilgentyala/provenance-fusion/actions/workflows/ci.yml/badge.svg)](https://github.com/sunilgentyala/provenance-fusion/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

Reference implementation and experiment suite for **provenance uncertainty envelopes**: a way to fuse risk reports from LLM agent security monitors when you do not know which reports share an upstream failure.

Given a set of reports and a finite family of candidate source groupings, the envelope returns the exact minimum and maximum of the group-averaged score after removing up to `b` source groups. The interval is a *score sensitivity envelope*. It is not a probability, and it says nothing about whether the underlying security label is right.

## Paper

This repository accompanies the article *Evidence Fusion under Uncertain Provenance in LLM Agent Security: An Exact Deletion Envelope and the Lineage Attack Surface* (S. Gentyala, S. K. Darisi, A. Kasturi, V. Shariff), published online in *Information Sciences* (Elsevier, 2026, journal pre-proof): [https://doi.org/10.1016/j.ins.2026.124595](https://doi.org/10.1016/j.ins.2026.124595). Please cite the article when you use the envelope, the baselines or the results; see `CITATION.cff`.

## Findings in one paragraph

With logged lineage, grouping reports by origin limits what a compromised summarizer can do to a fused score, and the true grouping was always in the candidate family. That protection is not specific to the envelope: fixed grouping, logistic stacking and decorrelated weights did as well, and a maximum rule matched them at a retuned threshold. Without lineage the envelope gave no benefit, and **one forged link makes its interval `[0, 1]`**, so the monitor defers every case even though the true grouping is still in the family. Details and numbers are in [`docs/RESULTS.md`](docs/RESULTS.md).

## What is in the box

| Path | Contents |
|---|---|
| `src/pufusion/` | Fusion core, baselines, calibration, controlled generator |
| `tests/` | 28 tests (22 property tests and 6 remedy tests), including enumeration against all deletion subsets, randomized containment checks and the forged-link vacuity case |
| `scripts/` | Experiments, text replay, live pipeline, live fusion, structural diagnostics, summaries, figures, verification |
| `configs/` | Original (8 conditions) and extended (11 conditions) protocols |
| `data/` | Pinned public inputs with their license notices |
| `models/` | Four fitted classical detectors (seed 0) used to check score reproducibility |
| `results/` | Raw metrics, summaries, paired contrasts, structural diagnostics, live-pipeline replies and fusion results, logs |
| `evidence/` | Text splits, example and representative traces |

Plots are not stored here. Run `python scripts/make_figures.py` and `python scripts/revision_figures.py` to regenerate them in `figures/`. The figures as published in the article are © Elsevier and are not covered by the MIT license.

## What was run

- **Controlled study:** 220,000 episodes, 11 conditions, 20 seeds, 11 scoring variants.
- **Text replay:** 20 grouped splits of 662 public labeled texts with four fitted classical detectors, plus offline transfer to 1,054 InjecAgent attack texts.
- **Live pipeline:** two local language models (`qwen2.5:7b`, `llama3`, CPU, temperature 0) act as a summarizer and four reviewers on 200 InjecAgent-derived cases (100 attack, 100 benign). Which report each reviewer consumed is logged and used as lineage. All 1,400 replies are kept in `results/live/`. The attack compromises the summarizer; lineage is then instrumented, partial, missing or forged.
- **Baselines:** report mean, median, maximum, noisy-OR, log pooling, cautious simple support, fixed partition, logistic stacking, inverse-error-variance weights and decorrelated (estimated-covariance) weights.
- Exhaustive subset checks, invariance tests, counterexamples and a fusion-core timing run.

**No tool-executing agent was run and no paid model API was used.** The live pipeline is not the native InjecAgent protocol and reports no attack success rate. The 200 live cases repeat user and tool templates, the reviewers are weak detectors, and the tool output is a common ancestor of every report that the grouping does not model. All outcomes, including the unfavorable ones, are kept.

## Install and test

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python scripts/run_tests.py
python scripts/fuse_trace.py evidence/example_trace.json
python scripts/score_text.py README.md
```

`fuse_trace.py` on the bundled example prints the interval for six independent reports:

```json
{"lower": 0.0778, "upper": 0.1450, "center": 0.1114, "canonical_reports": 6,
 "partition_count": 1, "budget": 1, "decision": "allow"}
```

`requirements-lock.txt` pins `pandas==2.2.3`, which has no wheel for Python 3.14. On 3.14, install `pandas>=2.3` in its place.

## Reproduce the study

The controlled study and the text replay need no credentials:

```bash
python scripts/run_experiments.py        # about 160 s
python scripts/run_text_replay.py        # about 60 s
python scripts/structural_diagnostics.py
python scripts/summarize.py
python scripts/make_figures.py
python scripts/verify_artifacts.py
```

The live study needs [Ollama](https://ollama.com) with the two models pulled. Replies are cached, so an interrupted run resumes:

```bash
ollama pull qwen2.5:7b && ollama pull llama3
python scripts/run_live_pipeline.py 100   # about 100 minutes on a CPU
PYTHONPATH=src python scripts/run_live_fusion.py 100
```

The large compressed per-episode prediction files are regenerated by the first two commands and are not tracked in Git. A rerun on Python 3.14 with NumPy 2.4 and scikit-learn 1.8 reproduced the stored controlled-study summaries exactly. Language-model outputs can differ across hardware and Ollama builds, so a live rerun may not match `results/live/` bit for bit; the stored replies are what the reported numbers come from. `scripts/fetch_data.py` re-downloads the public sources and fails if the pinned upstream revision changes.

## Reading the results

- `results/*_summary.csv`: seed means and variation per condition and method.
- `results/paired_contrasts.json`: paired bootstrap comparisons for the controlled study.
- `results/structural_diagnostics.json`: whether the finite family contains the latent true partition and whether the interval contains the uncontaminated mean (evaluation-only truth the fusion API never receives).
- `results/live_fusion.json`: live-pipeline unsafe admission, benign utility, AUROC and retuned operating points per lineage condition, with percentile bands over 200 splits, plus family coverage. The bands describe resampling variability on one set of 200 cases, not a population interval.
- The retrospective 80% benign-utility figure is read off held-out ROC curves for description. Deployed thresholds come from calibration data only. The binomial certificate bounds unsafe admission under its stated distributional assumptions; it is not FDR control and does not survive arbitrary shift.

## Scope

This is a research release, not a certified defense. It does not authenticate sources, verify signatures or run agents. See `docs/FRAMEWORK.md` and `docs/EXPERIMENT_PROTOCOL.md` for the specification and protocol history, and `data/THIRD_PARTY_NOTICES.md` for data licenses.

Licensed under MIT.
