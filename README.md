# Mind-Wandering Prediction from SART Behavior

Can patterns in reaction time and response errors help identify mind-wandering in people a model has never seen before? This independent research project explores that question using the Sustained Attention to Response Task (SART) from the [ATTLAPSE dataset](https://doi.org/10.5281/zenodo.23592484), with **840 thought probes from 56 adults** (28 in the ADHD cohort and 28 controls).

The project examines participant-independent prediction, cross-cohort generalization, and the influence of time-on-task. It is an exploratory analysis of attention-related behavior, not a clinical classification system.

## Approach

Each thought probe was associated with a short window of task performance. Five behavioral features were examined: median reaction time, reaction-time coefficient of variation, reaction-time slope, omission rate, and commission rate. The primary outcome combined deliberate and spontaneous mind-wandering into one class, contrasted with on-task attention.

Class-weighted logistic regression was assessed using **leave-one-participant-out (LOSO) validation**. Standardization was fitted only on training data within each fold. Models were evaluated across all participants, separately within each cohort, and by training on one cohort and testing on the other. The analysis also includes participant-level bootstrap intervals, within-participant label permutations, and sensitivity checks.

## Findings

The corrected attention-state labels produced the following ROC AUC estimates.

| Evaluation | ROC AUC | 95% participant-bootstrap CI |
| --- | ---: | --- |
| Pooled LOSO | **0.624** | 0.567–0.677 |
| ADHD-only LOSO | **0.643** | 0.536–0.747 |
| Control-only LOSO | **0.585** | 0.523–0.651 |
| Train on controls, test on ADHD | **0.520** | 0.446–0.602 |
| Train on ADHD, test on controls | **0.562** | 0.486–0.630 |

Behavioral features provided **modest discrimination** for unseen participants. Cross-cohort performance was lower descriptively, but paired comparisons did not establish statistically significant differences between within-cohort and transferred models (ADHD target: p = 0.137; control target: p = 0.650). Within-participant label-permutation tests gave empirical p-values of 0.001 for ADHD and 0.016 for controls under the specified null.

![Model performance with participant-bootstrap confidence intervals](figures/v2_primary_auc_ci.svg)

### Time-on-task and model sensitivity

Probe number alone was predictive, particularly among controls. Adding behavior to probe number increased pooled ROC AUC from **0.588 to 0.643**. The paired AUC difference was **0.054** (95% participant-bootstrap CI 0.007–0.099). The analogous confidence intervals for the ADHD and control cohorts separately included zero.

This result does not establish that the behavioral features capture an attention-specific mechanism independent of task progression.

![Sensitivity to task progression and feature selection](figures/v2_time_on_task.svg)

A reduced feature set and a linear SVM yielded similar discrimination. Exploratory prediction of spontaneous versus deliberate mind-wandering was near chance (ROC AUC approximately 0.52).

Additional figures show [attention-state counts](figures/v2_state_distribution.svg) and [exploratory subtype results](figures/v2_subtype_exploratory.svg).

## Methods and reproducibility

| Directory | Contents |
| --- | --- |
| [scripts](scripts/) | Corrected-label modeling, statistical tests, sensitivity analyses, and figure generation |
| [results](results/) | Aggregate performance and uncertainty estimates |
| [figures](figures/) | Summary visualizations |
| [docs](docs/) | Methods, data provenance, and reproduction instructions |
| [tests](tests/) | Synthetic-data integration tests |

With Python 3.14 and the pinned dependencies:

```bash
python3 -m pip install -r requirements.txt
python3 tests/smoke_v2_pipeline.py
```

The modeling scripts have passed synthetic-data integration tests in a clean Python environment. The original participant-level observations and derived feature table are **not included**. Reproducing the published numbers requires the original derived feature specification, and full raw-trial-to-feature reconstruction has not been independently completed. Some secondary sensitivity checks also remain unfinished.

The full evaluation design and limitations are explained in [Methods](docs/methods.md); the input requirements and commands are in [Reproducibility](docs/reproducibility.md).

## Dataset attribution

This study is an independent secondary analysis of:

Horáková, G., Weibel, S., Tissot, U., Pham, B.-T., Costache, M. E., & Bonnefond, A. (2026). *ATTLAPSE: Behavioral and EEG data of ADHD patients and neurotypical controls during a Go/No-Go task with embedded thought-probes* (Version 2.0.1) [Dataset]. Zenodo. [doi:10.5281/zenodo.23592484](https://doi.org/10.5281/zenodo.23592484).

ATTLAPSE is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original participant data are not redistributed. The [MIT license](LICENSE) applies to the original analysis code in this repository, not to the underlying dataset.
