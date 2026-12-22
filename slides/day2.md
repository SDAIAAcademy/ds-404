---
course: "Advanced Modelling for Structured Data"
code: "DS-404"
version: "2027.5.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-404/slides/day2.html"
---

# Advanced Modelling for Structured Data

## Day 2: Stronger tabular models, built honestly

Customer statistics, constraints, the loss and a stack, each tested on new customers

#### [day2#title] Stronger tabular models, built honestly

*SDAIA Academy · Advanced Modelling for Structured Data*

Day 2: Customer statistics, constraints, the loss and a stack, each tested on new customers

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-404

#### [day2#agenda] Stronger tabular models, built honestly

*Today*

- **Session 1 · Many categories: target statistics without leakage**: Turn 1,500 customers into one useful column, and check what it promises
- **Session 2 · Constraints that encode what you know**: Tell a boosted model which way each risk must move, and measure what that costs
- **Session 3 · The loss decides what is estimated**: Three teams need three numbers about the same delay; choose the training goal for each
- **Session 4 · Stacking worth its cost**: Let a second model weigh four others, then decide whether it earns its cost

#### [day2#review-day1] What would change the data scientist's verdict?

*Review of Day 1*

**Question:** Yesterday the two learning curves overlapped at every size, with paired intervals around zero. Which new evidence would justify writing "the pretrained model wins below 1,000 orders"?

- A. A vendor table with 35 wins out of 36
- B. A higher mean area under the curve (AUC) at 500 orders in one more run
- C. More repeats at 500 and 1,000 orders whose paired interval stays above zero
- D. Rerunning the curves with random K-fold instead of held-out customers

#### [day2#four-ways-to-fool] Can the fair baseline get stronger without fooling us?

*Today's question*

- **The customer.** Can we use how often each customer's orders arrive late?
- **The planners.** Can we tell the model what they already know?
- **The training goal.** Which kind of error should the model reduce?
- **Several models.** Do four together beat the best one?

> **One rule all day.** Score every change three ways: cross-validation, customers the model never saw, and the new northern region.

### Session 1: Many categories: target statistics without leakage

#### [day2#s1] Many categories: target statistics without leakage

*Session 1*

- Show how a target statistic computed on all rows leaks each row's label into cross-validation
- Encode a column with many categories out of fold, shrunk toward the overall rate
- Route customers the model never saw to a model without the encoded column

Course map: Day 2 of 4, session 1 of 4

#### [day2#many-customers] How can a model use the name of the customer?

*A column with 1,500 levels*

- Customers have habits no column records: receiving hours, a narrow street, a slow gate.
- **Recap.** One-hot encoding gives each level its own column: 1,500 columns here.
- One column can do it: each customer's **late rate**. Such a summary of the label is a target statistic, or target encoding.

| Lab 2.1 set | Orders | Late |
| --- | --- | --- |
| Training, before 1 Sep 2025, 1,200 customers | 16,000 | 17.3% |
| Later orders, same customers | 15,576 | 18.5% |
| New customers (299) | 3,873 | 19.2% |
| New northern region (250) | 8,000 | 43.6% |

#### [day2#own-label-inside] Three customers, and a late rate computed on all training rows

*The simple version*

| Customer | Orders | Late | Naive rate |
| --- | --- | --- | --- |
| C-0412 | 1 | 1 | 1.000 |
| C-0977 | 4 | 2 | 0.500 |
| C-1203 | 40 | 6 | 0.150 |

- C-0412's one row carries its answer in a column. An answer inside an input is a leak.
- The fewer the orders, the more the rate is the label itself.
- The folds are cut after the rates, so cross-validation cannot see the leak.

> **Same leak, other names.** Supplier, product, postcode, store, doctor: any category with many levels.

#### [day2#naive-promise] Cross-validation promised an AUC of 0.968. What did the next quarter deliver?

*A promise, then the next quarter*

| Item | Value |
| --- | --- |
| Naive rate, cross-validated | 0.968 |
| Naive rate, later orders | 0.894 |
| No customer column, later orders | 0.853 |

Five random folds of the training orders. Later orders: the same customers, after 1 September 2025.

#### [day2#shrink-and-fold] How do we repair each customer's late rate?

*The same column, repaired*

Shrinkage pulls each customer's rate toward the overall rate.

```python
# file: Lab 2.1
# prior: overall late rate, 0.173
# m = 20: a weight in orders
rate = (late + m * prior) / (orders + m)
```

- **One order, late.** (1 + 20 × 0.173) / 21 = 0.212, not 1.000.
- **Forty orders, six late.** (6 + 3.46) / 60 = 0.158, near its own 0.150. Customers with few orders move most.

Out of fold: a row's rate comes from the other folds only, so without its own label.

```python
# file: Lab 2.1
for fit_rows, own_rows in folds:
    r = rates(train[fit_rows])
    col[own_rows] = r[customer[own_rows]]
# new rows: all training rows; unseen customer: the prior
```

#### [day2#encoding-three-sets] Did the repaired column keep its promise?

*AUC on each set (course run)*

| Version | Cross-validated | Later orders, known customers | New customers | Northern region |
| --- | --- | --- | --- | --- |
| No customer column | 0.839 | 0.853 | **0.780** | **0.712** |
| Naive rate | 0.968 | 0.894 | 0.746 | 0.627 |
| Out of fold, shrunk | 0.940 | **0.940** | 0.767 | 0.612 |

Yes, for known customers. On customers it never saw, no version of the column helped.

#### [day2#route-new-customers] A new customer gets the overall rate, so send new customers to the model without it

*What to do with new customers*

- For a new customer the column says only "average customer".
- The encoded model still splits on it first, and knows less about the other columns.
- **Route:** customers with training orders go to the encoded model; everyone else to the plain one.

| Routed | AUC |
| --- | --- |
| Later orders, known customers | 0.940 |
| New customers | 0.780 |
| Northern region | 0.712 |

#### [day2#encoders-in-libraries] Three libraries offer the repair, and each has a trap

*The same repair in common libraries*

| Tool | What it does | The trap |
| --- | --- | --- |
| scikit-learn `TargetEncoder` | `fit_transform` computes rates out of fold and shrinks toward the mean | `fit` then `transform` on the same rows leaks again |
| LightGBM categorical columns | orders categories by gradient statistics at each split | can memorise 1,500 levels; raise `cat_smooth` |
| CatBoost ordered statistics | each row uses only rows before it in a random order | slower, and still the overall rate for new customers |

#### [day2#checkpoint-1] Where did the extra AUC come from?

*Checkpoint*

**Question:** An analyst encodes 900 suppliers by each supplier's mean target on all training rows, then cross-validates with five folds: AUC 0.95. Next month, on the same suppliers, the model scores 0.86. What went wrong first?

- A. Each row's own label was inside its supplier's mean before the folds were cut
- B. Five folds were too few; ten folds would have given an honest estimate
- C. The supplier column should have been one-hot encoded instead
- D. The suppliers' behaviour shifted between the two months

#### [day2#lab-2-1] Customer late rates, out of fold

Lab 2.1 · 25 min

Encode 1,500 customers by their late rate without leakage: the naive rate against an out-of-fold rate shrunk toward the overall rate, scored in cross-validation, on later orders, on new customers and on the new region.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_1_encode_customer_out_of_fold.ipynb)

- [ ] Three test sets and the high-cardinality column (4 min)
- [ ] The naive encoding and its cross-validation (5 min)
- [ ] Out-of-fold encoding with shrinkage (7 min)
- [ ] Known customers, new customers, the new region (5 min)
- [ ] A routing rule for new customers (4 min)
- [ ] ✱ Stretch: Vary the shrinkage weight m from 1 to 200 and plot the score on new customers

### Session 2: Constraints that encode what you know

#### [day2#s2] Constraints that encode what you know

*Session 2*

- Count the orders whose predicted risk falls as the distance grows
- Fit monotone and interaction constraints in a boosted-tree model
- Measure what a constraint costs on grouped folds and on a new region

Course map: Day 2 of 4, session 2 of 4

#### [day2#directions-planners-know] Planners know some directions for certain; a boosted model has to guess them

*What the business already knows*

| Column | Late risk as it grows | The planner's reason |
| --- | --- | --- |
| Distance, km | rises | a longer trip has more to go wrong |
| Truck utilisation | rises | a fuller truck makes more stops first |
| Chilled share | rises | cold-truck slots and temperature checks |
| Driver tenure, months | falls | experience with routes and receivers |
| Promised hours | unknown | more time, but given to harder orders |

#### [day2#safer-when-farther] Move the same orders farther away: what happens to the predicted risk?

*1,000 orders, seven distances (course run)*

Average predicted late risk when all the orders are moved to each distance.

| Distance, km | 5 | 10 | 20 | 40 | 60 | 80 | 120 | Orders whose risk falls at +10 km |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unconstrained | 0.188 | 0.137 | 0.156 | 0.340 | 0.436 | 0.367 | 0.402 | 30% |
| Monotone | 0.119 | 0.143 | 0.206 | 0.304 | 0.374 | 0.402 | 0.447 | 0% |

A monotone constraint lets the prediction move one way only as a column grows.

#### [day2#bumps-are-customers] Where do the dips come from?

*Behind the curve*

- From customers, not roads. A customer's distance never changes, so a bump at 60 km may be one customer's habits.
- Grouped folds hold that customer out, so the bump cannot help there.
- 99% of training orders lie within 66 km. Beyond it, data is thin.

**30%** of northern orders are farther than 66 km

#### [day2#monotone-in-lightgbm] One number per column: +1 may only rise, -1 may only fall, 0 is free

*The constraint in code*

```python
# file: Lab 2.2
DIRECTIONS = {"distance_km": 1, "truck_util": 1,
              "lines": 1, "chilled_share": 1,
              "driver_tenure_m": -1}
mono = [DIRECTIONS.get(c, 0) for c in X.columns]
model = U.fast_lgbm(
    monotone_constraints=mono,
    monotone_constraints_method="advanced")
```

- **The guarantee.** For every order, raising distance with all else fixed never lowers the prediction.
- **The method.** "advanced" constrains the trees least, at some fitting time.

#### [day2#constraint-cost] What did the constraint cost?

*Five folds grouped by customer, then the north (course run)*

> **Recap.** Log loss scores probabilities: being confident and wrong costs most. Lower is better.

| Model | Grouped AUC | Grouped log loss | North AUC | North log loss |
| --- | --- | --- | --- | --- |
| Unconstrained | 0.769 | 0.389 | 0.745 | 0.613 |
| Monotone | **0.781** | 0.379 | 0.747 | **0.605** |
| Monotone, columns in groups | 0.779 | **0.376** | **0.751** | 0.609 |

Nothing here. A constraint can win because it forbids shapes that fit only the training customers.

#### [day2#direction-not-slope] Past the training distances, how close does the prediction come?

*Northern orders beyond 66 km*

| Item | Value |
| --- | --- |
| Observed, far northern orders | 64.7% |
| Monotone model | 54.5% |
| Unconstrained model | 51.8% |

A constraint fixes the direction, not the slope: past the last training distance every tree is flat.

#### [day2#interaction-groups] Which columns may meet on one branch?

*The second kind of constraint*

```python
# file: Lab 2.2
GROUPS = [
  ["distance_km", "chilled_share",       # route
   "driver_tenure_m", "truck_util"],
  ["segment", "ramadan", "pre_eid",      # customer,
   "dow", "lines", "promised_hours"],    # calendar
  ["cases", "weight_kg", "lines",        # load
   "truck_util", "chilled_share"]]
```

- An interaction constraint lists groups of columns; only columns of one group share a branch.
- Here: best grouped log loss, but weaker on the far north. Keep them only if they win on both.

#### [day2#checkpoint-2] Keep the constraint?

*Checkpoint*

**Question:** A credit team forces risk to fall as "months since the last missed payment" grows. Grouped AUC moves from 0.812 to 0.809; the fold-to-fold spread is 0.010. What should they do?

- A. Drop the constraint, because any loss of AUC shows the direction is wrong
- B. Keep it: the direction is defensible and the cost is inside the noise
- C. Remove the column, so that no constraint is needed
- D. Constrain every column, so that the whole model is monotone

#### [day2#lab-2-2] A model that respects distance

Lab 2.2 · 25 min

Find the orders an unconstrained model treats as safer when farther away, forbid it with monotone constraints, and score both on grouped folds and on the new northern region, where three orders in ten lie beyond the old distances.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_2_constrain_monotone_distance.ipynb)

- [ ] Sweep distance and count the reversals (6 min)
- [ ] Fit the monotone constraints (5 min)
- [ ] Grouped folds: what the constraint cost (5 min)
- [ ] The new region and the far orders (5 min)
- [ ] Interaction constraints, and the rule to keep (4 min)
- [ ] ✱ Stretch: Constrain the promised hours too and explain why the sign is not obvious

### Session 3: The loss decides what is estimated

#### [day2#s3] The loss decides what is estimated

*Session 3*

- Name the statistic each loss estimates: the mean, the median or a quantile
- Fit one boosted model with squared, absolute, Poisson and quantile objectives
- Match each model to the decision it serves and score it with a consistent rule

Course map: Day 2 of 4, session 3 of 4

#### [day2#one-target-three-decisions] One target, three decisions, three different numbers

*A new target: hours late*

- **Finance.** Next quarter's penalty budget. A total, so the **mean**.
- **Sales.** A delay quote that most orders beat. Nine in ten: the 0.9 quantile, the value 90% of orders stay within: 7.6 h.
- **Dashboard.** The delay of a typical order. The **median**, the middle order: 0 h, because 82% are on time.

The contract caps hours late at 48 h. The penalty is SAR 25 (Saudi riyals) per late hour.

#### [day2#loss-to-statistic] Each loss is minimised by a different summary of the outcome

*What each loss aims at*

> **Recap.** Poisson deviance is the error measure of a regression for counts, fitted on a log scale.

| Loss used in training | Estimates | On hours late |
| --- | --- | --- |
| Squared error | the mean | can predict below zero |
| Absolute error | the median | predicts about 0 for most orders |
| Poisson deviance, log link | the mean | never below zero; effects multiply |
| Pinball loss at 0.9: a miss below the outcome costs nine times a miss above | the 0.9 quantile | a quote beaten nine times in ten |
| Tweedie, power 1 to 2 | the mean | a mass at zero plus a positive amount |

#### [day2#each-score-its-own] Four models, four scores: is there one winner?

*14,289 orders of 300 new customers (course run)*

| Trained on | Root mean squared error | Mean absolute error | Poisson deviance | Pinball loss, 0.9 |
| --- | --- | --- | --- | --- |
| Squared error | 7.64 | 3.48 | 8.94 | 1.80 |
| Absolute error | 8.14 | **2.63** | 42.28 | 2.13 |
| Poisson deviance | **7.61** | 3.48 | **8.30** | 1.83 |
| Pinball loss, 0.9 | 10.90 | 5.86 | 12.33 | **1.45** |

No: each score is won by a model of its own statistic. A score is consistent for a statistic when predicting that statistic gives the best expected score.

#### [day2#totals-and-balance] For the budget, add up the forecasts and check the total

*The finance team's question*

| Trained on | Penalty forecast, SAR | Share of actual | Training total, share |
| --- | --- | --- | --- |
| Squared error | 992,536 | 0.946 | 1.000 |
| Absolute error | 323,389 | 0.308 | 0.325 |
| Poisson deviance | 974,222 | 0.928 | 1.001 |
| Pinball loss, 0.9 | 2,370,544 | 2.258 | 2.343 |

Actual penalty on the test orders: SAR 1,049,715.

#### [day2#quote-coverage] For the quote, count how often it is kept

*The sales team's question*

| Item | Value |
| --- | --- |
| Pinball loss, 0.9 | 90.0% |
| Poisson deviance | 85.9% |
| Squared error | 82.1% |
| Absolute error | 81.5% |

Share of new customers' orders delivered within the predicted delay. This share is the coverage. A mean is not a promise.

#### [day2#model-for-decision] Ask "accurate for which decision?" before "which model is best?"

*From decision to model*

| Decision | Model | Evidence on new customers |
| --- | --- | --- |
| Quarterly penalty budget | Poisson deviance | best deviance, never negative, 93% of the total |
| Delay quoted to a customer | Pinball loss, 0.9 | beaten on 90.0% of orders |
| Typical delay on a dashboard | Absolute error | best mean absolute error, 2.63 h |

> **Three models, one target.** Each has its own score and its own monitoring.

#### [day2#checkpoint-3] Which change fixes the buffer?

*Checkpoint*

**Question:** A team predicts daily returns with a squared-error model and promises stores a buffer "that covers returns on most days". Over 30 days, returns exceeded the buffer on 13 days. What is the first fix?

- A. Refit with absolute error so that outliers matter less
- B. Add more trees so that the model fits the returns better
- C. Refit with a pinball loss at the share of days to cover, then check coverage
- D. Refit with Poisson deviance because returns are counts

#### [day2#lab-2-3] Four objectives, one target

Lab 2.3 · 25 min

Fit one boosted model of hours late with four objectives, score each with four consistent rules, and check the totals for a penalty budget and the coverage for a promised delay.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_3_fit_four_objectives.ipynb)

- [ ] Hours late: zeros and a long tail (4 min)
- [ ] Four objectives on the same rows (6 min)
- [ ] Each score rewards its own objective (6 min)
- [ ] Totals for the budget, coverage for the promise (5 min)
- [ ] Write which model serves which decision (4 min)
- [ ] ✱ Stretch: Fit a Tweedie objective with power 1.5 and compare its total with the Poisson model's

### Session 4: Stacking worth its cost

#### [day2#s4] Stacking worth its cost

*Session 4*

- Build out-of-fold predictions from four table models on the same grouped folds
- Fit non-negative stacking weights on the judged loss
- Compare the stack, the simple average and the best single model with a customer bootstrap and run time

Course map: Day 2 of 4, session 4 of 4

#### [day2#four-table-candidates] Each candidate predicts every order. How should we combine them?

*Four models for the same orders*

| Candidate | Out-of-fold log loss | Out-of-fold AUC | Seconds |
| --- | --- | --- | --- |
| Boosted trees, Day 1's configuration | 0.358 | 0.782 | 20 |
| Logistic regression | 0.403 | 0.734 | 2 |
| Nearest neighbours, 75 | 0.402 | 0.737 | 34 |
| Pretrained slot, supplied | 0.377 | 0.767 | 96 |

A simple average suits models of similar quality. These are not equal, so a second model learns their weights: stacking.

#### [day2#oof-rule] The weights are learned only from predictions on rows the models did not see

*The rule that keeps a stack honest*

1. **Folds** five, grouped by customer
2. **Out of fold** each model predicts its unseen fold
3. **Stacker** the second model, fitted on those four columns
4. **Refit** members on all rows for new orders

> **The leak.** A stacker fitted on predictions for rows the members trained on (in-sample) rewards the model that memorises most.

#### [day2#stacker-on-logits] A small logistic regression, fitted on the loss we are judged by

*Inside the stacker*

The logit of a probability p is log(p / (1 - p)): a score with no lower or upper limit.

```python
# file: Lab 2.4
z = logit(OOF)     # out-of-fold (OOF), 8,000 x 4
p = sigmoid(b + z @ w)          # b free, w >= 0
minimize(log_loss(y, p),        # the judged loss
         method="L-BFGS-B",
         bounds=[(None, None)] + [(0, None)] * 4)
```

- **Why logits.** The stacker can sharpen or soften the members' probabilities.
- **Why weights of zero or more.** A negative weight bets against a model; such bets rarely survive new data.

#### [day2#stack-weights] How much weight did each member earn?

*What the stacker learned (course run)*

| Item | Value |
| --- | --- |
| Boosted trees | 0.949 |
| Pretrained slot | 0.072 |
| Logistic regression | 0.051 |
| Nearest neighbours | 0.018 |

The weaker models add little that the boosted model does not already know.

#### [day2#stack-on-new-customers] Which of the three would you run?

*14,289 orders of 300 new customers*

| Method | Log loss | AUC | Minus best single, 95% interval | Seconds |
| --- | --- | --- | --- | --- |
| Best single: boosted trees | 0.3828 | 0.7830 |  | 20 |
| Simple average of four | 0.3946 | 0.7769 | +0.0117 (+0.0051 to +0.0188) | 152 |
| Stack of four | 0.3818 | 0.7845 | -0.0010 (-0.0021 to +0.0002) | 152 |

The single model: the average is clearly worse, and the stack's gain sits inside its interval.

#### [day2#when-stacking-pays] A stack earns its place only when three things hold

*The decision*

- **Different errors.** Candidates close in quality whose mistakes fall on different orders.
- **A real gain.** Beyond its interval, on the set where the model will be used.
- **Worth its cost.** Every member fitted, run, monitored and licensed every cycle.

> **Here.** Keep the boosted model alone. Rerun the stack when the real pretrained model fills its slot.

#### [day2#checkpoint-4] Was the stack fitted honestly?

*Checkpoint*

**Question:** A team fits stacking weights for five churn models on the refitted models' predictions for the training rows. On those rows the stack beats the best single model by 0.012 log loss. What should they do first?

- A. Adopt the stack, because a 0.012 gain is large for log loss
- B. Add a sixth model to see whether the gain grows
- C. Replace the stack with a simple average of the five models
- D. Refit the weights on out-of-fold predictions, then test on held-out customers

#### [day2#lab-2-4] A stack of four table models

Lab 2.4 · 25 min

Stack a boosted model, a logistic regression, a nearest-neighbour vote and a pretrained model's supplied predictions out of fold, then test the gain over the best single model on new customers against its interval and its run time.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_4_stack_four_table_models.ipynb)

- [ ] Four candidates, one set of folds (6 min)
- [ ] Out-of-fold predictions (5 min)
- [ ] Weights on the judged loss (5 min)
- [ ] Best single, average and stack on new customers (4 min)
- [ ] The gain, its interval and its run time (5 min)
- [ ] ✱ Stretch: Drop the weakest candidate and refit the weights; in Colab, recompute the pretrained column

#### [day2#wrap-up] A stronger model counts only where it will be used

*Day 2 · Three things to keep*

- **No label inside a feature.** Target statistics out of fold; new customers routed.
- **Directions and statistics.** Constraints a planner signs; the loss the decision names.
- **Gains pay or go.** A stack beats its interval and its run time, or it stays off.

#### [day2#next] From forecast to order

*Tomorrow · Day 3*

Supplied quantile forecasts become orders and a truck plan, and each forecaster is judged by what its orders cost.

- Revisit the pre-work on order quantities and on planning under limits.
