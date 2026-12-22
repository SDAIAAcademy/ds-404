<!-- academy:title -->
# Advanced Modelling for Structured Data

النمذجة المتقدمة للبيانات المهيكلة

Data Science Track · SDAIA Academy · DS-404 · Level 400

Decide when pretrained models, stronger table models, stacked ensembles and decision-aware pipelines earn their place, measured against tuned baselines and under shift

Participants decide when pretrained models, stronger table models, ensembles and decision-aware pipelines earn their place in structured-data work. On a fictional food wholesaler's synthetic orders and demand, they test pretrained tabular models against tuned baselines, encode many categories without leakage, constrain models with domain knowledge, choose the loss for the decision, stack models out of fold, turn supplied forecasts into orders by optimisation, score forecasters by decision cost and validate under the shift of a new depot region. They end with an adoption decision weighing accuracy, licence, cost and data residency.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with guided pre-work and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/ds-404/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Evaluate a pretrained tabular model against a tuned, ensembled boosted-tree baseline across training-set sizes, given late-delivery records from 500 to 50,000 orders and a fixed compute budget | Performance | learning curves with intervals showing where each approach wins |
| LO2 | Evaluate out-of-fold target statistics, monotone constraints and the choice of loss for a boosted-tree model, measured in grouped folds, on new customers and on a new region, given 80,000 late-delivery orders from 1,750 customers | Performance | each change scored in-fold, on new customers and on the new region, with the rule it leads to |
| LO3 | Implement a stacked ensemble of table models from out-of-fold predictions and judge its gain over the best single model against its interval and its run time, given four candidate models including a pretrained model's supplied predictions | Applied | a stacking run with its weights, the gain with a customer-bootstrap interval and the run time |
| LO4 | Build a predict-then-optimise pipeline and judge forecasters by the decision cost they cause, given capacity limits, holding costs and shortage costs | Performance | regret per forecaster compared with the error ranking |
| LO5 | Diagnose distribution shift between training and deployment data and validate a model under it, given a new depot region and a holiday season that moves between years | Performance | a shift report with adversarial, grouped and temporal validation and a corrected error estimate |
| LO6 | Decide whether to adopt a pretrained model for one task, weighing accuracy, cost, licence and data residency, given two candidate models, their licences and the wholesaler's data classification | Performance | a defended adoption memo with a reusable evaluation protocol |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | Pretrained models for tables | A fair baseline under a stated budget; In-context learning on tables; Learning curves decide; Reading a leaderboard claim | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Stronger tabular models, built honestly | Many categories: target statistics without leakage; Constraints that encode what you know; The loss decides what is estimated; Stacking worth its cost | [`slides/day2.html`](slides/day2.html) |
| Day 3 | From forecast to order | Asymmetric costs; Optimising under capacity; Scoring by regret; Uncertainty in the plan | [`slides/day3.html`](slides/day3.html) |
| Day 4 | Shift and adoption | Detecting shift; Validating under shift; Correcting for shift; Adoption conditions | [`slides/day4.html`](slides/day4.html) |
| Capstone | Capstone project presentations |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**A fictional food wholesaler** (شركة خيالية لتجارة المواد الغذائية بالجملة) is the case organisation. It has four depots in three established regions (D1 and D5 central, D2 eastern, D4 western) and a northern region with depots D3 and D6, opened in August 2025. Depot D1 is in City C1, D2 in City C2 and so on: the codes stand in for places. Every lab works on the wholesaler's synthetic data, generated with a fixed seed by `labs/prepare_data.py`: 80,000 orders with delivery hours, 400 daily demand series over three Hijri years with Ramadan and both Eids, a cost and truck table, a vendor benchmark claim and the adoption files (candidate licences, classification register, cost sheet).

Roles in the case: the head of supply planning (the decision owner), the northern region's operations manager, the capacity planner (fleet and depot capacity), the data protection officer, the planning analyst who forwarded the vendor claim, and the senior data scientist (the participant's role).

**Pretrained models in the labs.** The real models (TabICL, Chronos-2) run only in a Google Colab runtime, where their weights download; nothing is downloaded to a laptop and no API key is needed. Everywhere else a labelled stand-in answers, and every result says which one did. The course's own reference results were written by the stand-ins, including the supplied forecasts of Day 3 and the pretrained slot's predictions in Lab 2.4.

## How the course is organised

- **Pre-work, before Day 1.** Revise quantile (pinball) loss, newsvendor logic and simple linear programmes, then try the entry quiz as a self-check, not supervised and with no marks: the four practice questions that start with "Pre-work." on the course's practice page. Run `00_setup_check.ipynb`, which also solves a small integer programme with HiGHS. Day 2 uses the pinball loss as a model objective, and Day 3 checks the newsvendor result and the programme instead of teaching them again.
- **Every lab starts from a supplied reference state**: the data files and, in `labs/data/reference/`, the results earlier labs would have produced. No lab depends on a participant's earlier run, and every exercise has a safety net.
- **AI policy.** AI off for the Day 1 baseline (Lab 1.1). In the other labs an assistant may give hints, not finished pipelines. In the capstone any use of AI is allowed, with a verification note on assisted steps and a live defence.
- **Responsible use.** Comparisons report error by depot region and customer segment (by depot for the demand series), and Day 4 compares them before and after the shift to the northern region, so that a model that serves new or remote depots worse is caught before adoption. The Day 4 adoption lab applies the wholesaler's classification levels and the personal data transfer rules before a hosted model may receive its records.
- **Assessment.** The capstone rubric 75%; the defence before two assessors 25%. Passing: 70% overall, with at least 60% on the capstone rubric.
- **Follow-up, within three weeks of the course.** Apply the evaluation protocol to one workplace or public dataset and report the measured results to the trainer.

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | A tuned baseline under a budget | [`D1_1_tune_boosted_tree.ipynb`](labs/D1_1_tune_boosted_tree.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D1_1_tune_boosted_tree.ipynb) |
| 1.2 | Day 1 · Session 2 | A pretrained model on the same folds | [`D1_2_run_pretrained_tabular.ipynb`](labs/D1_2_run_pretrained_tabular.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D1_2_run_pretrained_tabular.ipynb) |
| 1.3 | Day 1 · Session 3 | Learning curves with intervals | [`D1_3_plot_both_across.ipynb`](labs/D1_3_plot_both_across.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D1_3_plot_both_across.ipynb) |
| 1.4 | Day 1 · Session 4 | Check a leaderboard claim | [`D1_4_check_claim_unequal.ipynb`](labs/D1_4_check_claim_unequal.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D1_4_check_claim_unequal.ipynb) |
| 2.1 | Day 2 · Session 1 | Customer late rates, out of fold | [`D2_1_encode_customer_out_of_fold.ipynb`](labs/D2_1_encode_customer_out_of_fold.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_1_encode_customer_out_of_fold.ipynb) |
| 2.2 | Day 2 · Session 2 | A model that respects distance | [`D2_2_constrain_monotone_distance.ipynb`](labs/D2_2_constrain_monotone_distance.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_2_constrain_monotone_distance.ipynb) |
| 2.3 | Day 2 · Session 3 | Four objectives, one target | [`D2_3_fit_four_objectives.ipynb`](labs/D2_3_fit_four_objectives.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_3_fit_four_objectives.ipynb) |
| 2.4 | Day 2 · Session 4 | A stack of four table models | [`D2_4_stack_four_table_models.ipynb`](labs/D2_4_stack_four_table_models.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_4_stack_four_table_models.ipynb) |
| 3.1 | Day 3 · Session 1 | Newsvendor quantities | [`D3_1_compute_newsvendor_quantities.ipynb`](labs/D3_1_compute_newsvendor_quantities.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D3_1_compute_newsvendor_quantities.ipynb) |
| 3.2 | Day 3 · Session 2 | Orders and trucks for one depot week | [`D3_2_solve_order_truck.ipynb`](labs/D3_2_solve_order_truck.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D3_2_solve_order_truck.ipynb) |
| 3.3 | Day 3 · Session 3 | Regret against error | [`D3_3_rank_three_forecasters.ipynb`](labs/D3_3_rank_three_forecasters.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D3_3_rank_three_forecasters.ipynb) |
| 3.4 | Day 3 · Session 4 | Stress-test the plan | [`D3_4_stress_test_plan.ipynb`](labs/D3_4_stress_test_plan.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D3_4_stress_test_plan.ipynb) |
| 4.1 | Day 4 · Session 1 | Adversarial validation | [`D4_1_run_adversarial_validation.ipynb`](labs/D4_1_run_adversarial_validation.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D4_1_run_adversarial_validation.ipynb) |
| 4.2 | Day 4 · Session 2 | Four schemes against deployed error | [`D4_2_compare_random_grouped.ipynb`](labs/D4_2_compare_random_grouped.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D4_2_compare_random_grouped.ipynb) |
| 4.3 | Day 4 · Session 3 | Weighted conformal intervals | [`D4_3_apply_weighted_conformal.ipynb`](labs/D4_3_apply_weighted_conformal.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D4_3_apply_weighted_conformal.ipynb) |
| 4.4 | Day 4 · Session 4 | Licence, cost and residency | [`D4_4_complete_licence_cost.ipynb`](labs/D4_4_complete_licence_cost.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D4_4_complete_licence_cost.ipynb) |
<!-- /academy:labs -->

## Capstone

An evaluation protocol and adoption decision for one structured-data task (two pretrained candidates, a tuned baseline, an ensemble, validation under a stated shift, regret where relevant) in a public repository whose README reports measured results; defence before two assessors

**Submission:** a public GitHub repository link: the evaluation protocol run end to end, a README that reports the measured results with intervals and the adoption decision with its conditions, the run logs and a verification note on AI-assisted steps. Start from `labs/capstone/`. The defence is 10 minutes, then 10 minutes of questions from two assessors, one of whom names a new shift scenario.

## Prerequisites

- DS-304 Forecasting and Time Series
- DS-305 Uncertainty, Interpretability and Model Validation
- Tunes boosted-tree models with cross-validation
- Backtests forecasters with rolling-origin cross-validation
- Formulates a simple linear programme, or completes the pre-work

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Pretrained tabular models:** TabICL, TabPFN family (non-commercial weights)
- **Pretrained forecasters:** Chronos family, TimesFM
- **Baselines, encoders and ensembling:** LightGBM, scikit-learn, StatsForecast, AutoGluon
- **Optimisation modelling and solvers:** Pyomo or PuLP with HiGHS, OR-Tools
- **Conformal prediction:** MAPIE, course-provided implementations
<!-- /academy:tools -->

<!-- academy:sources -->
## Sources

### Pretrained tabular models and their licences

- [Qu and others: TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://arxiv.org/abs/2502.05564)
- [Qu and others: TabICLv2: A better, faster, scalable, and open tabular foundation model](https://arxiv.org/abs/2602.11139)
- [TabICL repository and README (BSD-3-Clause)](https://github.com/soda-inria/tabicl)
- [TabPFN-2.6: model card](https://huggingface.co/Prior-Labs/tabpfn_2_6)
- [TabPFN-2.6: licence file (non-commercial)](https://huggingface.co/Prior-Labs/tabpfn_2_6/raw/main/LICENSE)
- [TabPFN-2.5: licence file (non-commercial)](https://huggingface.co/Prior-Labs/tabpfn_2_5/raw/main/LICENSE)

### Pretrained forecasters and their licences

- [Ansari and others: Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821)
- [Chronos-2: model card (Apache-2.0)](https://huggingface.co/amazon/chronos-2)
- [chronos-forecasting repository and README](https://github.com/amazon-science/chronos-forecasting)
- [Das and others: A decoder-only foundation model for time-series forecasting (TimesFM)](https://arxiv.org/abs/2310.10688)
- [TimesFM 2.5: model card (Apache-2.0)](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
- [TimesFM repository](https://github.com/google-research/timesfm)

### Baselines, evaluation and ensembles

- [Bergstra and Bengio (2012): Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html)
- [LightGBM documentation](https://lightgbm.readthedocs.io/en/stable/)
- [Hyndman and Athanasopoulos: FPP3, evaluating point forecast accuracy (scaled errors)](https://otexts.com/fpp3/accuracy.html)
- [Hyndman and Athanasopoulos: FPP3, forecast combinations](https://otexts.com/fpp3/combinations.html)

### Stronger table models

- [Micci-Barreca (2001): A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems](https://doi.org/10.1145/507533.507538)
- [Prokhorenkova and others: CatBoost: unbiased boosting with categorical features (target leakage in target statistics)](https://arxiv.org/abs/1706.09516)
- [scikit-learn user guide: target encoder and its cross fitting](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder)
- [LightGBM parameters: objectives, monotone and interaction constraints](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- [Gneiting (2011): Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902)
- [Wolpert (1992): Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1)
- [Breiman (1996): Stacked regressions](https://doi.org/10.1007/BF00117832)

### Decisions and optimisation

- [Elmachtoub and Grigas: Smart "Predict, then Optimize"](https://arxiv.org/abs/1710.08005)
- [PuLP on PyPI](https://pypi.org/project/PuLP/)
- [HiGHS: high performance software for linear optimisation](https://highs.dev/)

### Shift and conformal prediction

- [Tibshirani, Barber, Candès and Ramdas (2019): Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019)
- [MAPIE documentation](https://mapie.readthedocs.io/en/stable/)

### National references

- [National Data Governance Policies, including the Data Classification Policy (NDMO)](https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf)
- [Personal Data Protection Law](https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf)
- [Implementing Regulation of the Personal Data Protection Law](https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf)
- [Regulation on Personal Data Transfer outside the Kingdom](https://sdaia.gov.sa/Documents/RegulationonPersonalDataEN.pdf)
- [AI Ethics Principles](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf)
<!-- /academy:sources -->

### National references

- NDMO National Data Governance Policies, including the Data Classification Policy: https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf
- Personal Data Protection Law: https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf, and its Implementing Regulation: https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf
- Regulation on Personal Data Transfer outside the Kingdom: https://sdaia.gov.sa/Documents/RegulationonPersonalDataEN.pdf
- SDAIA AI Ethics Principles: https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf

**The transfer rules in brief (Day 4, Session 4).** Article 29 of the Personal Data Protection Law allows personal data to be transferred outside the Kingdom only for the purposes it lists, with a level of protection at least equivalent to the Law's and limited to the minimum data needed, and never where it harms national security or the Kingdom's vital interests. Such a transfer needs no safeguards and usually no transfer risk assessment. Without an adequate level of protection, the Regulation on Personal Data Transfer outside the Kingdom allows a transfer only in the exempted cases of its Article 4, with appropriate safeguards: standard contractual clauses, binding common rules or a certificate of accreditation. Its Article 7 requires a risk assessment before those transfers, and before sensitive data is sent continuously or on a large scale (purpose and legal basis, nature and scope, safeguards, data minimisation, possible effects, mitigations). The National Data Governance Policies set four classification levels (Top Secret, Secret, Restricted, Public) for data held by public entities; the wholesaler, a private company, applies the same levels in its own register. This summary is a teaching aid, not legal advice: read the official texts.
