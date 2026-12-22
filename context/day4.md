---
course: "Advanced Modelling for Structured Data"
code: "DS-404"
version: "2027.5.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-404/slides/day4.html"
---

# Advanced Modelling for Structured Data

## Day 4: Shift and adoption

Shift found, validated and corrected, then the adoption decision

#### [day4#title] Shift and adoption

*SDAIA Academy · Advanced Modelling for Structured Data*

Day 4: Shift found, validated and corrected, then the adoption decision

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-404

#### [day4#agenda] Shift and adoption

*Today*

- **Session 1 · Detecting shift**: Train a classifier to tell old depots from the new region: if it can, the data has shifted
- **Session 2 · Validating under shift**: Compare four ways to validate with what happened in the new region
- **Session 3 · Correcting for shift**: Repair the intervals for a new region, and check how far the repair goes
- **Session 4 · Adoption conditions**: A model is adopted when accuracy, cost, licence and the data's classification and residency all allow it

#### [day4#review-day3] What do you put in front of the head of supply planning?

*Review of Day 3*

**Question:** Over twelve weeks, LightGBM's orders cost 2,972 Saudi riyals (SAR) a week less than the zero-shot forecaster's. The 95% interval runs from -7,820 to +506. Its scaled quantile loss is clearly lower. What do you report?

- A. LightGBM is better: its error is lower
- B. LightGBM probably costs less, but twelve weeks cannot separate the two; keep both on test
- C. The two forecasters cost the same
- D. Smoothing, because it won at one origin

### Session 1: Detecting shift

#### [day4#s1] Detecting shift

*Session 1*

- Name covariate, label and concept shift and a test for each
- Run adversarial validation between training and deployment data
- Read which features carry the shift

Course map: Day 4 of 4, session 1 of 4

#### [day4#three-shifts] Inputs, outcomes or the link between them can move, and each needs its own test

*What can change between training and deployment*

| What changes | In the wholesaler's north | Test | Its name |
| --- | --- | --- | --- |
| the inputs, p(x) | longer distances | can a classifier tell old orders from new ones? | Covariate shift |
| the outcome rate, p(y) | more late deliveries | compare the rates | Label shift |
| the link, p(y \| x) | a kilometre costs more on new routes | score the old model on new outcomes | Concept shift |

#### [day4#adversarial-validation] Train a classifier to tell the old depots from the north: if it can, the inputs have shifted

*A test that needs no outcomes*

1. **Combine** old orders and northern orders
2. **Label** north = 1, old = 0
3. **Classify** grouped by customer, out of fold
4. **Read** AUC (area under the curve) and the features it used

This is adversarial validation.

> **Same period on both sides.** Old orders from before the north opened would let the classifier separate by date.

#### [day4#what-moved] What gives a northern order away?

*Orders since 24 August 2025 (course run)*

| Feature | Share of the classifier's gain | Old depots, median | North, median |
| --- | --- | --- | --- |
| Driver tenure | 57% | 28 months | 8 months |
| Distance | 32% | 17.2 km | 44.1 km |
| Truck utilisation | 5% | 0.68 | 0.56 |

Gain: how much the splits on a feature improve the classifier.

Adversarial AUC 0.954, folds grouped by customer. Grocery is 66% of northern orders, 47% of old.

#### [day4#reading-adversarial-auc] Is an adversarial AUC of 0.954 good news?

*How to read the adversarial score*

| Adversarial AUC | What it means | What to do |
| --- | --- | --- |
| About 0.5 | the classifier cannot tell old from new | old validation is a fair guide |
| 0.6 to 0.8 | some features moved | check those features and the subgroups they define |
| Above 0.9 | most new rows have no look-alikes | expect untested predictions; plan for new labels |

No. Here a high AUC is bad news: the two sets are easy to tell apart.

#### [day4#label-concept] How much of the extra lateness do the new inputs explain?

*Separating the shifts (course run)*

| Item | Value |
| --- | --- |
| Old depots, observed | 18.6% |
| North, predicted by the old model | 29.2% |
| North, observed | 43.6% |

Less than half. The change in the inputs accounts for +10.6 points. The other +14.4 points are a changed link between the features and lateness: similar orders are now late more often.

#### [day4#checkpoint-1] What does an adversarial AUC of 0.95 tell the northern region's operations manager?

*Checkpoint*

**Question:** The adversarial classifier separates northern orders from old ones with AUC 0.95, mostly on driver tenure and distance. What can you conclude before any northern outcome is known?

- A. The late model will fail in the north
- B. Drop tenure and distance from the late model
- C. Many northern orders have few look-alikes in the training data, so its predictions there are untested
- D. The north has a higher late rate

#### [day4#lab-4-1] Adversarial validation

Lab 4.1 · 25 min

Run adversarial validation between old depots and the new region: a classifier that separates them, its grouped AUC, the features that carry the shift, and the late rate and its link to distance on each side.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D4_1_run_adversarial_validation.ipynb)

- [ ] Two samples: old depots and the north (3 min)
- [ ] The adversarial classifier (8 min)
- [ ] Which features carry the shift (6 min)
- [ ] Label and concept shift, checked apart (8 min)
- [ ] ✱ Stretch: Drop the top shifted feature and run again

### Session 2: Validating under shift

#### [day4#s2] Validating under shift

*Session 2*

- Run random, grouped, temporal and region-held-out validation on one model
- Compare each estimate with the error in the new region
- Report error by region and customer segment before and after shift

Course map: Day 4 of 4, session 2 of 4

#### [day4#four-schemes] Each validation scheme answers a different question about the future

*Validating on the old depots, before the north has outcomes*

| Scheme | Test rows | Answers |
| --- | --- | --- |
| Random | shuffled orders | new orders from the same customers |
| Grouped | unseen customers | new customers in the same regions |
| Temporal | the last 20% of days | the next months, same customers |
| Region-held-out | one unseen old region | a region the model has not seen |

#### [day4#region-held-out-folds] Region-held-out: train on two old regions, test on the third, three times

*Folds made of regions*

1. **Fold 1** train western + eastern, test central
2. **Fold 2** train central + eastern, test western
3. **Fold 3** train central + western, test eastern

> **Why it fits.** Every test row comes from a region the model never saw, as the northern orders will.

#### [day4#honest-scheme] Four promises, then the north

*One LightGBM, 72,000 old orders (course run)*

| Scheme | AUC | Log loss | Predicted late rate | Observed |
| --- | --- | --- | --- | --- |
| Random | 0.871 | 0.316 | 18.0% | 18.1% |
| Temporal | 0.881 | 0.316 | 19.5% | 19.2% |
| Grouped | 0.773 | 0.384 | 18.1% | 18.0% |
| Region-held-out | 0.770 | 0.389 | 17.9% | 18.3% |
| **Deployed in the north** | **0.763** | **0.618** | **31.0%** | **43.6%** |

Region-held-out came within 0.01 AUC of the north. No scheme warned that the predicted late rate would be about 13 points too low.

#### [day4#ranking-vs-calibration] The operations manager wants to pick orders to check, and to set a budget

*One score, two uses*

- **Ranking: AUC.** Are late orders scored above on-time ones? Region-held-out 0.770; the north 0.763. It held.
- **Calibration.** Does "30%" mean 30 in 100? Predicted 31.0%, observed 43.6% in the north. It did not hold.

> Use the scores to choose which orders to check. Do not set budgets from them until northern outcomes arrive.

#### [day4#subgroup-error] Northern AUC 0.763: which customers does it serve worst?

*The north, by customer segment (course run)*

| Segment | Orders | AUC | Predicted | Observed |
| --- | --- | --- | --- | --- |
| Grocery | 5,242 | 0.764 | 29.7% | 42.0% |
| HoReCa: hotels, restaurants and cafés | 1,194 | 0.817 | 39.2% | 56.5% |
| Hypermarket | 608 | 0.837 | 34.3% | 29.3% |
| Institutional, such as hospitals and schools | 956 | 0.651 | 25.3% | 45.6% |

The average hid them: an AUC of 0.651 is weak, where 0.5 is a coin toss.

#### [day4#checkpoint-2] Which promise can you make the northern region's operations manager?

*Checkpoint*

**Question:** Before the north opened, the analyst reported "AUC 0.87, well calibrated" from random 5-fold validation on the old depots. What should the report have said?

- A. A region-held-out AUC near 0.77, and no promise on calibrated probabilities until northern outcomes arrive
- B. AUC 0.87, since random folds use the most data
- C. A temporal AUC of 0.88, since the north is later in time
- D. No estimate at all: nothing measured on old data applies to the north

#### [day4#lab-4-2] Four schemes against deployed error

Lab 4.2 · 25 min

Compare random, grouped and temporal validation with deployed error: the same model under four schemes, the error later measured in the north, and error by region and segment.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D4_2_compare_random_grouped.ipynb)

- [ ] One model, four schemes (8 min)
- [ ] Deployed error in the north (5 min)
- [ ] Which scheme was honest (5 min)
- [ ] Error by region and segment (7 min)
- [ ] ✱ Stretch: Validate on depot D3 only and predict depot D6

### Session 3: Correcting for shift

#### [day4#s3] Correcting for shift

*Session 3*

- Recall split conformal intervals and the exchangeability they assume
- Estimate density-ratio weights from an adversarial classifier
- Apply weighted conformal intervals and check coverage in the new region

Course map: Day 4 of 4, session 3 of 4

#### [day4#recap-conformal] How can an interval promise to hold 90% of the time?

*Intervals for one order*

> **Recap.** Split conformal intervals: predict held-out old orders (the calibration orders), sort the errors, and add and subtract the 90% point.

```python
# file: Lab 4.3, simplified
scores = np.abs(y_cal - model.predict(X_cal))   # log hours
k = int(np.ceil((n + 1) * 0.9))
q = np.sort(scores)[k - 1]                      # interval: prediction ± q
```

The promise holds if new orders are exchangeable with the calibration orders: drawn the same way, so that shuffling old and new together would change nothing.

> An adversarial AUC of 0.95 says the northern orders are not.

#### [day4#density-ratio-weights] Weight each calibration order by how northern it looks

*Correcting for changed inputs*

1. **Classifier** p(north | x), out of fold
2. **Density ratio** w(x) = p / (1 - p): how much more common such an order is in the north
3. **Weighted quantile** of calibration scores, plus the new order's own weight at infinity

> If too few calibration orders look like a new one, its interval is infinite: an honest "we do not know".

#### [day4#weights-worked-example] How much does one old order count?

*The weights in numbers*

| p(north \| order) | Weight p / (1 - p) | Counts like |
| --- | --- | --- |
| 0.8 | 4.0 | four ordinary calibration orders |
| 0.5 | 1.0 | one |
| 0.2 | 0.25 | a quarter of one |

Effective sample size: how many equally weighted orders would tell us as much. (Sum of weights)² / sum of squared weights: 1,082 of 22,325 calibration orders.

#### [day4#coverage-result] Do the weights bring the intervals back to 90%?

*90% intervals for delivery hours in the north (course run)*

| Northern orders | Split conformal | Weighted |
| --- | --- | --- |
| All | 87.7% | 90.1% |
| Grocery | 89.0% | 91.4% |
| HoReCa | 85.5% | 88.2% |
| Hypermarket | 95.2% | 96.5% |
| Institutional | 78.7% | 81.0% |

Overall yes, but HoReCa reaches only 88% and institutional customers 81%. The price is width: a median of 67 hours weighted, 61 before.

#### [day4#marginal-coverage] Conformal coverage is a promise over all new orders, not over each segment

*What "90%" promises*

- **Marginal coverage:** of all northern orders, about 90 in 100 fall inside their interval.
- **Not conditional:** one segment can sit at 81% while others sit above 90%.
- **Per segment:** calibrate each segment on its own outcomes (group-conditional, or Mondrian, conformal).

#### [day4#checkpoint-3] What did the weights correct?

*Checkpoint*

**Question:** After weighting, coverage in the north is 90.1% overall but 81.0% for institutional customers. Which statement is right?

- A. The weights are wrong: weighted conformal guarantees 90% in every segment
- B. Institutional customers are too few to measure coverage
- C. Raising the institutional weights would fix it
- D. Weights correct a change in the inputs; the institutional gap is a change in the link, which needs northern outcomes

#### [day4#lab-4-3] Weighted conformal intervals

Lab 4.3 · 25 min

Apply weighted conformal intervals and check coverage in the new region: delivery-hours intervals calibrated on old depots, weights from the adversarial classifier, coverage by region and segment.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D4_3_apply_weighted_conformal.ipynb)

- [ ] Split conformal on old depots (6 min)
- [ ] Coverage in the north (4 min)
- [ ] Weights from the classifier (7 min)
- [ ] Weighted intervals and their coverage (8 min)
- [ ] ✱ Stretch: Clip the weights and watch width and coverage

### Session 4: Adoption conditions

#### [day4#s4] Adoption conditions

*Session 4*

- Check the licence of a model's weights and outputs against the intended use
- Apply the classification level and the transfer rules to a deployment option
- Write an adoption decision with its conditions and choose the capstone task

Course map: Day 4 of 4, session 4 of 4

#### [day4#four-checks] A model is adopted when accuracy, licence, data and cost all allow it

*What adoption requires*

- **Accuracy.** Against a tuned baseline, with intervals, under the deployment's shift, by subgroup.
- **Licence.** Weights and outputs allowed for commercial production use.
- **Data.** Classification, personal data, where it may be processed.
- **Cost.** Running and monitoring every cycle, against the gain in riyals.

#### [day4#licences] Which of the four candidates may the wholesaler run in production?

*Checked on the official model pages, November 2026*

| Model | Task | Weights licence | Production at the wholesaler |
| --- | --- | --- | --- |
| TabICLv2 | tables | BSD-3-Clause | allowed |
| TabPFN-2.6 | tables | TabPFN-2.6 Non-Commercial License | blocked: even its outputs are for non-commercial use only |
| Chronos-2 | series | Apache-2.0 | allowed |
| TimesFM 2.5 | series | Apache-2.0 | allowed |

#### [day4#residency] May the wholesaler's data leave the Kingdom?

*The data decides where the model may run*

| Dataset (the wholesaler's register) | Level | Personal data | Outside the Kingdom |
| --- | --- | --- | --- |
| Orders with customer ids | Restricted | yes: sole traders | only with a listed purpose, the minimum data and an adequate level of protection; without adequacy, only in an exempted case, with safeguards and a risk assessment: Personal Data Protection Law (PDPL), Article 29, and its transfer regulation |
| Daily demand by product and depot | Restricted | no | the wholesaler's policy: an approved exception |

Where data is stored and processed is its residency. Self-hosting in the Kingdom is allowed for every candidate. Google Colab counts as outside the Kingdom: fine for synthetic course data only.

#### [day4#adoption-table] Go, go with conditions, not now, or no-go?

*The course's adoption table*

| Model | Decision | Reason and condition |
| --- | --- | --- |
| TabICLv2 | not now | the course run cannot tell it from tuned LightGBM; retest with the real model |
| TabPFN-2.6 | no-go | non-commercial licence |
| Chronos-2 | go with conditions | self-hosted in the Kingdom, as a trial beside LightGBM scored on regret: twelve weeks could not separate them |
| TimesFM 2.5 | not now | not evaluated in this course |

Running costs from the synthetic sheet: SAR 2 to 84 a month per option, small next to SAR 3,000 a week of regret between two forecasters.

#### [day4#memo-line] Decision, reason, condition, and the date the evidence was checked

*How to write one line of the memo*

| Part | Example |
| --- | --- |
| Decision | No-go for TabPFN-2.6 on late-delivery risk. |
| Reason | Its licence restricts outputs to non-commercial use. |
| Condition | Revisit only with a commercial agreement from its maker. |
| Checked | Licence page read in November 2026. |

#### [day4#checkpoint-4] Which option can the wholesaler use for late-delivery risk?

*Checkpoint*

**Question:** A cloud reseller hosts the open TabPFN-2.6 weights outside the Kingdom, for SAR 6 per 1,000 predictions, and shows a strong benchmark score. The task reads orders with customer ids. What would still block it if it ran inside the Kingdom?

- A. The price per prediction
- B. The licence: its outputs are for non-commercial use only
- C. The benchmark score is not high enough
- D. The transfer of personal data outside the Kingdom

#### [day4#lab-4-4] Licence, cost and residency

Lab 4.4 · 25 min

Complete a licence, cost and residency table and choose the capstone task: two candidates per task, the wholesaler's classification register, deployment options and a go or no-go with reasons.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D4_4_complete_licence_cost.ipynb)

- [ ] The candidates and their licences (6 min)
- [ ] Classification and residency (7 min)
- [ ] Cost per run (5 min)
- [ ] Adoption table and memo lines (4 min)
- [ ] Choose the capstone task (3 min)
- [ ] ✱ Stretch: Write the evaluation protocol as a checklist another analyst could rerun

#### [day4#wrap-up] Validate as you will deploy, and adopt only under conditions you can name

*Day 4 · Three things to keep*

- **Detect.** Adversarial validation on the inputs; rates and an old model on the outcomes.
- **Validate and correct.** Hold out what deployment holds out; weight for covariate shift, recalibrate for the rest.
- **Adopt with conditions.** Licence, data, cost and subgroup error, in one table.

#### [day4#next] Capstone

*Tomorrow · Day 5*

An evaluation protocol and an adoption decision for one structured-data task, defended in 10 minutes with 10 minutes of questions.

- Start from labs/capstone/: the starter and the template.
- Bring the numbers with their intervals, and the run that produced each.
