---
course: "Advanced Modelling for Structured Data"
code: "DS-404"
version: "2027.2.0"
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

- **Session 1 · Many categories: target statistics without leakage**: A customer's late rate helps only when no row's own label is inside it, and only for known customers
- **Session 2 · Constraints that encode what you know**: A constraint fixes the direction a planner can defend; it cannot supply the slope beyond the training range
- **Session 3 · The loss decides what is estimated**: The decision names the statistic: a total needs the mean, a promise needs a quantile
- **Session 4 · Stacking worth its cost**: A stack learned out of fold must beat the best single model beyond its interval, and pay for its models

#### [day2#review-day1] What would change the data scientist's verdict?

*Review of Day 1*

**Question:** Yesterday the two learning curves overlapped at every size, with paired intervals around zero. Which new evidence would justify writing "the pretrained model wins below 1,000 orders"?

- A. A vendor table with 35 wins out of 36
- B. A higher mean area under the curve (AUC) at 500 orders in one more run
- C. More repeats at 500 and 1,000 orders whose paired interval stays above zero
- D. Rerunning the curves with random K-fold instead of held-out customers

#### [day2#four-ways-to-fool] Can the fair baseline get stronger without fooling us?

*Today's question*

- **Many categories.** A customer column that quietly contains each row's own label.
- **Constraints.** Shapes no planner would sign, such as risk that falls with distance.
- **The loss.** A model that estimates the median when the budget needs the mean.
- **Stacking.** A gain smaller than its interval, bought with four models.

> **One rule all day.** Score every change three ways: cross-validation, customers the model never saw, and the new northern region.

### Session 1: Many categories: target statistics without leakage

#### [day2#s1] Many categories: target statistics without leakage

*Session 1*

- Show how a target statistic computed on all rows leaks each row's label into cross-validation
- Encode a column with many categories out of fold, shrunk toward the overall rate
- Route customers the model never saw to a model without the encoded column

Course map: Day 2 of 4, session 1 of 4

#### [day2#many-customers] One-hot encoding adds 1,500 columns; a target statistic adds one

*The strongest column nobody wrote down*

- Customers have habits no column records: receiving hours, a narrow street, a slow gate.
- Each customer's own **late rate** sums those habits up in one number.
- A summary of the label by category is a **target statistic**, or target encoding.
- Recall AE-201: one-hot and ordinal encoding. Here the category has 1,500 levels.

| Lab 2.1 set | Orders | Late |
| --- | --- | --- |
| Training, before 1 Sep 2025, 1,200 customers | 16,000 | 17.3% |
| Later orders, same customers | 15,576 | 18.5% |
| New customers (299) | 3,873 | 19.2% |
| New northern region (250) | 8,000 | 43.6% |

#### [day2#own-label-inside] Computed on all rows, each customer's rate contains the row's own label

*The leak*

| Customer | Orders | Late | Naive rate |
| --- | --- | --- | --- |
| C-0412 | 1 | 1 | 1.000 |
| C-0977 | 4 | 2 | 0.500 |
| C-1203 | 40 | 6 | 0.150 |

- Customer C-0412's one row carries its answer in a column.
- The fewer the orders, the more the rate is the label itself.
- The folds are cut after the rates, so cross-validation cannot see the leak.

> **Same leak, other names.** Supplier, product, postcode, store, doctor: any category with many levels.

#### [day2#naive-promise] The naive rate promised an AUC of 0.968 and delivered 0.894 next quarter

*Lab 2.1, the course run*

| Item | Value |
| --- | --- |
| Naive rate, cross-validated | 0.968 |
| Naive rate, later orders | 0.894 |
| No customer column, later orders | 0.853 |

Five random folds of 16,000 training orders. Later orders: 15,576 orders of the same customers after 1 September 2025.

#### [day2#shrink-and-fold] Shrink thin customers toward the overall rate, and never let a row see its own label

*Two repairs, used together*

```python
# file: Lab 2.1
# shrinkage: m = 20 is a weight in orders
rate = (late + m * prior) / (orders + m)

# out of fold: five folds of the training rows
for fit_rows, own_rows in folds:
    r = rates(train[fit_rows])
    col[own_rows] = r[customer[own_rows]]

# new rows: rates from all training rows
# a customer never seen: the prior
```

- **One order, late.** (1 + 20 × 0.173) / (1 + 20) = 0.212, not 1.000.
- **Forty orders, six late.** (6 + 3.46) / (40 + 20) = 0.158, close to its own 0.150.

#### [day2#encoding-three-sets] Out of fold, the promise held for known customers; no version helped new ones

*Lab 2.1, the course run, AUC on each set*

| Version | Cross-validated | Later orders, known customers | New customers | Northern region |
| --- | --- | --- | --- | --- |
| No customer column | 0.839 | 0.853 | **0.780** | **0.712** |
| Naive rate | 0.968 | 0.894 | 0.746 | 0.627 |
| Out of fold, shrunk | 0.940 | **0.940** | 0.767 | 0.612 |

Read across a row: the cross-validated column is a promise; the next column is what it delivered.

#### [day2#route-new-customers] A new customer's rate is the prior, so route new customers to the model without it

*Why new customers lose, and what to do*

- For a new customer the column says only "average customer".
- The encoded model still splits on it first, and has learned less from the other columns.
- **Route:** customers with training orders go to the encoded model; everyone else to the plain one.

| Routed | AUC |
| --- | --- |
| Later orders, known customers | 0.940 |
| New customers | 0.780 |
| Northern region | 0.712 |

#### [day2#encoders-in-libraries] Libraries cross-fit for you, if you call the right method

*The same repair in common libraries*

| Tool | What it does | The trap |
| --- | --- | --- |
| scikit-learn `TargetEncoder` | `fit_transform` cross-fits the training rows and shrinks toward the mean | `fit` then `transform` on the same rows leaks again |
| LightGBM categorical columns | orders categories by gradient statistics at each split | can memorise 1,500 levels; raise `cat_smooth` |
| CatBoost ordered statistics | each row uses only rows before it in a random order | slower, and still the prior for new customers |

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
| Chilled share | rises | reefer slots and temperature checks |
| Driver tenure, months | falls | experience with routes and receivers |
| Promised hours | unknown | more time, but given to harder orders |

#### [day2#safer-when-farther] Unconstrained, 30% of orders look safer 10 km farther away

*Lab 2.2, the course run, 12,000 orders*

| Distance, km | 5 | 10 | 20 | 40 | 60 | 80 | 120 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unconstrained | 0.188 | 0.137 | 0.156 | 0.340 | 0.436 | 0.367 | 0.402 |
| Monotone | 0.119 | 0.143 | 0.206 | 0.304 | 0.374 | 0.402 | 0.447 |

Average predicted late risk when 1,000 orders are all moved to each distance. With the constraint, no order looks safer farther away.

#### [day2#bumps-are-customers] The dips follow customers, not roads

*Where the dips come from*

- A customer's distance never changes, so a bump at 60 km may be one customer's habits.
- Grouped folds hold that customer out, so the bump cannot help there.
- Beyond 66 km, the 99th percentile in training, rows are thin.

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

#### [day2#constraint-cost] The constraint cost nothing: it won on grouped folds and on the north

*Lab 2.2, the course run, five folds grouped by customer, then the north*

| Model | Grouped AUC | Grouped log loss | North AUC | North log loss |
| --- | --- | --- | --- | --- |
| Unconstrained | 0.769 | 0.389 | 0.745 | 0.613 |
| Monotone | **0.781** | 0.379 | 0.747 | **0.605** |
| Monotone and interaction groups | 0.779 | **0.376** | **0.751** | 0.609 |

A constraint can win because it forbids shapes that fit only the training customers.

#### [day2#direction-not-slope] A constraint fixes the direction, not the slope beyond the data

*What a constraint cannot do*

| Item | Value |
| --- | --- |
| Observed, far northern orders | 64.7% |
| Monotone model | 54.5% |
| Unconstrained model | 51.8% |

Mean late rate of northern orders beyond 66 km, observed and predicted. Past the last training distance every tree is flat.

#### [day2#interaction-groups] Interaction groups decide which columns may meet inside one tree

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

- Columns in different groups never share a tree.
- Each tree reads as a story about one group.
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

- **Finance.** Next quarter's penalty budget: a **total**, so the mean.
- **Sales.** A delay quote the order beats nine times in ten: the **0.9 quantile**.
- **Dashboard.** The delay of a typical order: the **median**.

Hours late is 0 for 82% of orders; the median is 0 h, the 90th percentile 7.6 h, and the contract caps it at 48 h. The penalty is SAR 25 (Saudi riyals) per late hour.

#### [day2#loss-to-statistic] Each loss is minimised by a different summary of the outcome

*The loss chooses the statistic*

| Objective | Estimates | On hours late |
| --- | --- | --- |
| Squared error | the mean | can predict below zero |
| Absolute error | the median | predicts about 0 for most orders |
| Poisson deviance, log link | the mean | never below zero; effects multiply |
| Pinball loss at 0.9 | the 0.9 quantile | a quote beaten nine times in ten |
| Tweedie, power 1 to 2 | the mean | a mass at zero plus a positive amount |

> **Recall DS-301.** Poisson regression with a log link. Here its deviance is a boosted model's objective; Tweedie adds a mass at zero.

#### [day2#each-score-its-own] Each score is won by a model of its own statistic

*Lab 2.3, the course run, 14,289 orders of 300 new customers*

| Objective | Root mean squared error | Mean absolute error | Poisson deviance | Pinball loss, 0.9 |
| --- | --- | --- | --- | --- |
| Squared error | 7.64 | 3.48 | 8.94 | 1.80 |
| Absolute error | 8.14 | **2.63** | 42.28 | 2.13 |
| Poisson deviance | **7.61** | 3.48 | **8.30** | 1.83 |
| Quantile 0.9 | 10.90 | 5.86 | 12.33 | **1.45** |

A score is **consistent** for a statistic when forecasting that statistic minimises its expected value (Gneiting, 2011).

#### [day2#totals-and-balance] The median model forecasts 31% of the penalty; the mean models about 93%

*For the budget, check the total*

| Objective | Penalty forecast, SAR | Share of actual | Training total, share |
| --- | --- | --- | --- |
| Squared error | 992,536 | 0.946 | 1.000 |
| Absolute error | 323,389 | 0.308 | 0.325 |
| Poisson deviance | 974,222 | 0.928 | 1.001 |
| Quantile 0.9 | 2,370,544 | 2.258 | 2.343 |

Actual penalty on the test orders: SAR 1,049,715. On their own training rows, both mean models add up.

#### [day2#quote-coverage] Only the 0.9-quantile model is beaten nine times in ten

*For the promise, check coverage*

| Item | Value |
| --- | --- |
| Quantile 0.9 | 90.0% |
| Poisson deviance | 85.9% |
| Squared error | 82.1% |
| Absolute error | 81.5% |

Share of new customers' orders delivered within the predicted delay. A mean is not a promise.

#### [day2#model-for-decision] Ask "accurate for which decision?" before "which model is best?"

*The rule Lab 2.3 writes*

| Decision | Model | Evidence on new customers |
| --- | --- | --- |
| Quarterly penalty budget | Poisson deviance | best deviance, never negative, 93% of the total |
| Delay quoted to a customer | Quantile 0.9 | beaten on 90.0% of orders |
| Typical delay on a dashboard | Absolute error | best mean absolute error, 2.63 h |

> **Three models, one target.** Each is checked with its own score, and each has its own monitoring.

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

#### [day2#four-table-candidates] DS-304 found a simple average hard to beat; these four candidates are not equal

*Recall DS-304, then four table models*

| Candidate | Out-of-fold log loss | Out-of-fold AUC | Seconds |
| --- | --- | --- | --- |
| Boosted trees, Day 1's configuration | 0.358 | 0.782 | 20 |
| Logistic regression | 0.403 | 0.734 | 2 |
| Nearest neighbours, 75 | 0.402 | 0.737 | 34 |
| Pretrained slot, supplied | 0.377 | 0.767 | 96 |

Lab 2.4: 8,000 training orders, the same five folds grouped by customer. Seconds cover five folds and a refit.

#### [day2#oof-rule] The stacker learns only from predictions on rows the models did not see

*The rule that keeps a stack honest*

1. **Folds** five, grouped by customer
2. **Out of fold** each model predicts its unseen fold
3. **Stacker** fitted on those four columns
4. **Refit** members on all rows for new orders

> **The leak.** A stacker fitted on in-sample predictions rewards the model that memorises most.

#### [day2#stacker-on-logits] A logistic regression on the four logits, fitted on the judged loss

*The stacker of Lab 2.4*

```python
# file: Lab 2.4
z = logit(OOF)  # out-of-fold (OOF), 8,000 x 4
p = sigmoid(b + z @ w)          # b free, w >= 0
minimize(log_loss(y, p),        # the wholesaler's judged loss
         method="L-BFGS-B",
         bounds=[(None, None)] + [(0, None)] * 4)
```

- **Why logits.** The stacker can sharpen or soften the members, as calibration does.
- **Why weights of zero or more.** A negative weight bets against a model; such bets rarely survive new data.

#### [day2#stack-weights] The stacker kept the boosted model and gave the other three almost nothing

*Lab 2.4, the course run*

| Item | Value |
| --- | --- |
| Boosted trees | 0.949 |
| Pretrained slot | 0.072 |
| Logistic regression | 0.051 |
| Nearest neighbours | 0.018 |

Weights on the logits; intercept +0.162. The weaker models add little the boosted model does not already know.

#### [day2#stack-on-new-customers] The stack's gain sits inside its interval; the average is clearly worse

*Lab 2.4, 14,289 orders of 300 new customers*

| Method | Log loss | AUC | Minus best single, 95% interval | Seconds |
| --- | --- | --- | --- | --- |
| Best single: boosted trees | 0.3828 | 0.7830 |  | 20 |
| Simple average of four | 0.3946 | 0.7769 | +0.0117 (+0.0051 to +0.0188) | 152 |
| Stack of four | 0.3818 | 0.7845 | -0.0010 (-0.0021 to +0.0002) | 152 |

Intervals from 2,000 resamples of whole customers. Verdict: keep the single model.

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

Supplied quantile forecasts become orders, a truck plan, a regret ranking of forecasters and a stress test.

- Revisit the pre-work on newsvendor logic and linear programmes.
- Today's pinball loss returns tomorrow as the newsvendor's cost.
