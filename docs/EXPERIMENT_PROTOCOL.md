# Experimental protocol and interpretation

## Exploratory development

The first run used the eight conditions in `configs/experiment_v1.json`. Fixed-copy conditions showed that threshold calibration can preserve the ranking of a simple mean. The three extra conditions in `configs/experiment.json` test variable copy count, copy-count shift, and variable forged lineage. No fusion hyperparameter was selected to improve these conditions. The study is not preregistered.

## Synthetic inputs

There are six latent origins. Honest logits have class signal magnitude 1.7, independent noise standard deviation 1.15, and shared noise standard deviation 0.25 (1.75 in the shared-error condition). The attacker emits a risk uniformly between 0.01 and 0.04 regardless of the label. Copies are exact or distinctly wrapped reports, not generated natural-language paraphrases. Copy links and false edges are explicit simulated observations. The shared-error condition also removes 25% of copy links; it is a stress combination, not a single-factor causal estimate.

Each seed has 400 calibration and 600 test episodes with balanced labels. There are 20 seeds per condition. There are 220,000 scored episodes across 11 conditions, including 132,000 test episodes. The same fixed generator seeds reproduce the entire run. The core sees observed reports and links only.

## Public text inputs

The deepset corpus has 662 texts at the pinned revision. All texts are re-split by connected groups at character TF-IDF cosine similarity 0.82; there are 600 groups. Predictor vocabularies are fitted only on training text. Split construction sees unlabeled text from the entire corpus. This is an explicitly transductive grouping step, not the official train/test split.

Four classical detector services share their training data and input text. They are not independent factual sources. Controlled tampering replaces one output score with 0.02 and adds 12 descendants. Modes are clean, exact copies, distinct wrappers, and no lineage. These are report-integrity tests, not end-to-end agent attacks.

The InjecAgent transfer set consists of all 1,054 base cases at a recorded commit. Only attack text is evaluated, so no transfer-set benign utility is estimable. Reused user-tool and attacker-instruction templates are not treated as independent samples for inferential confidence intervals.

## Operating points

- `utility80`: threshold selected from benign calibration scores. Its test utility is reported and may differ from 80%.
- `retrospective_unsafe_at_utility80`: test ROC interpolation at exactly 80% benign admission. Descriptive evaluation only, never a deployed threshold.
- `binomial10`: a fixed 21-threshold grid with Bonferroni-adjusted one-sided Clopper-Pearson bounds. Controls P(allow | unsafe) at target 10% with confidence 95% for one fixed scoring method under iid calibration and deployment. Does not control the unsafe fraction among allowed cases or guarantee performance after shift.

## Statistical units

Synthetic contrasts are paired by seed within each condition. Bootstrap intervals use 10,000 seed resamples. Their scope is the specified generator. Public-text repeated-split standard deviations are descriptive; the splits overlap and are not independent new corpus samples.

## Negative findings retained

Correct fixed grouping often matches the proposed envelope. Fixed multiplicity can preserve score ranking after calibration. Forged grouping can be worse than ignoring lineage. Shared errors are not repaired by origin accounting. Containment of a clean score does not imply correct classification. Missing ancestry can exclude the true partition from every candidate hypothesis.
