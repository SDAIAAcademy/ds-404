---
course: "Advanced Modelling for Structured Data"
code: "DS-404"
version: "2027.3.1"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-404/slides/day3.html"
---

# Advanced Modelling for Structured Data

## Day 3: From forecast to order

Quantiles into orders, trucks and regret

#### [day3#title] From forecast to order

*SDAIA Academy · Advanced Modelling for Structured Data*

Day 3: Quantiles into orders, trucks and regret

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-404

#### [day3#agenda] From forecast to order

*Today*

- **Session 1 · Asymmetric costs**: Turn the cost of a shortage and the cost of a leftover into an order
- **Session 2 · Optimising under capacity**: Twenty orders share the same trucks and depot: plan them together
- **Session 3 · Scoring by regret**: Judge a forecaster by the cost of the decisions it causes, not only by its error
- **Session 4 · Uncertainty in the plan**: A plan that works on the forecast can still run short: simulate demand and report the risk

#### [day3#review-day2] Is a 0.001 gain worth four models?

*Review of Day 2*

**Question:** Yesterday's stack lowered log loss by 0.0010 per order against the boosted model. Its 95% interval ran from -0.0021 to +0.0002. It runs four models instead of one. What do you tell the head of supply planning?

- A. Adopt the stack, because its log loss is lower
- B. Keep the single model: the gain is inside the noise and costs four models
- C. Use the simple average instead, because it needs no weights
- D. Wait for more customers before deciding anything at all

#### [day3#recall-supplied-forecasts] Four sets of demand forecasts are ready; today we order from them

*The inputs of the day*

> **Recap.** A rolling-origin backtest forecasts from several past dates and scores what followed. The scaled quantile loss is the pinball loss divided by each series' own scale; lower is better.

| Forecaster | What it is | Scaled quantile loss | Days inside its 80% band |
| --- | --- | --- | --- |
| Seasonal naive | last week repeated: the floor | 0.811 | 75% |
| Smoothing | exponential smoothing, weekday-adjusted | 0.676 | 71% |
| LightGBM, tuned | one boosted model for all series | 0.491 | 81% |
| Zero-shot + covariates | a pretrained forecaster, not trained on our series, told the dates of Ramadan and Eid | 0.559 | 74% |

400 series, four origins, 28 days, quantiles 0.1, 0.5 and 0.9.

### Session 1: Asymmetric costs

#### [day3#s1] Asymmetric costs

*Session 1*

- Compute underage and overage costs from a cost table
- Turn a critical ratio into an order quantity from quantile forecasts
- Measure the cost of ordering the median instead

Course map: Day 3 of 4, session 1 of 4

#### [day3#two-costs] What does one case too few cost? And one case too many?

*What a wrong order costs*

- **One case short: the underage cost.** The lost margin, price minus cost, plus goodwill worth half the margin: the customer may order elsewhere next week.
- **One case left over: the overage cost.** Holding at 0.4% of the cost per day for a week; for products that keep 30 days or less, 60% of the cost lost to spoilage.

> The wholesaler's cost table is synthetic: the rates are the course's, set to look like a food wholesaler's, not quoted from one.

#### [day3#critical-ratio] When a shortage costs more than a leftover, how much do you order?

*From two costs to one order*

1. **Costs** underage u, overage o, per case
2. **Critical ratio** u / (u + o)
3. **Quantile** of the week's demand at that ratio
4. **Order** rounded up to cases

> This is the newsvendor rule. The median is the right order only when a shortage and a leftover cost the same.

#### [day3#ratios-by-category] For each category, do you order above or below the median?

*20 products at depot D5 (course run)*

| Category | Critical ratio | Order |
| --- | --- | --- |
| Rice, flour, sugar | 0.82 to 0.92 | well above the median |
| Beverages | 0.83 to 0.92 | well above the median |
| Dates | 0.83 to 0.91 | well above the median |
| Chilled dairy (keeps 21 days) | 0.17 to 0.33 | below the median |

Same forecaster, opposite decisions.

#### [day3#weekly-from-daily] How do seven daily forecasts become one weekly forecast?

*The forecaster gives days; the capacity planner orders weeks*

Add the medians. The spreads do not add: add their squares (the variances), then take the square root.

```python
# file: labs/_src/D3_1_compute_newsvendor_quantities.py
mu = q[:, 1].sum(axis=1)                                    # sum of daily medians
sd = np.sqrt((((q[:, 2] - q[:, 0]) / 2.563) ** 2).sum(axis=1))  # 0.1 to 0.9 spans 2.563 sd
order = np.ceil(np.maximum(mu + sd * stats.norm.ppf(cr), 0))
```

> **Two assumptions.** Days are independent and the bands are right. Session 4 tests both on the forecaster's own errors.

#### [day3#worked-order-p001] Rice P001: from two costs to an order

*One product, step by step*

A case short costs 14.10 Saudi riyals (SAR); a case left over costs SAR 1.85.

| Step | Calculation | Result |
| --- | --- | --- |
| 1. Critical ratio | 14.10 / (14.10 + 1.85) | 0.884 |
| 2. The week's median | sum of seven daily medians | 459.75 cases |
| 3. The week's spread | daily variances added, then the square root | 55.97 cases |
| 4. The quantile | 459.75 + 1.195 × 55.97 = 526.6 | order 527 cases |

1.195 is the standard normal value with 88.4% below it. Expected cost: SAR 175 a week, against SAR 360 for ordering the median.

#### [day3#median-costs-more] What does the newsvendor order save, compared with ordering the median?

*Expected cost of one week, 20 products, one depot (course run)*

| Item | Value |
| --- | --- |
| Order the median | SAR 10,592 |
| Newsvendor order | SAR 7,127 |

It saves a third: SAR 3,465 a week. Of the SAR 7,127 that remains, SAR 4,984 is chilled dairy.

#### [day3#checkpoint-1] Which quantile do you order?

*Checkpoint*

**Question:** A chilled yoghurt line: a case short costs SAR 12 in margin and goodwill; a case left over costs SAR 36, mostly spoilage. Which quantile of next week's demand should the capacity planner order?

- A. The 0.75 quantile
- B. The 0.33 quantile
- C. The median
- D. The 0.25 quantile

#### [day3#lab-3-1] Newsvendor quantities

Lab 3.1 · 25 min

Compute newsvendor quantities from quantile forecasts for 20 products: underage and overage from the cost table, the critical ratio, the matching quantile of weekly demand and the cost of ordering the median.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D3_1_compute_newsvendor_quantities.ipynb)

- [ ] Underage and overage from the cost table (5 min)
- [ ] The critical ratio (4 min)
- [ ] Weekly quantiles from daily ones (6 min)
- [ ] Order quantities for 20 products (5 min)
- [ ] What ordering the median costs (5 min)
- [ ] ✱ Stretch: Change the shortage cost of dates and watch the quantity move

### Session 2: Optimising under capacity

#### [day3#s2] Optimising under capacity

*Session 2*

- Write an order and truck plan as variables, constraints and an objective
- Solve it with an open solver and read the solution
- Find which constraint binds and what relaxing it is worth

Course map: Day 3 of 4, session 2 of 4

#### [day3#shared-limits] The 20 orders travel in the same trucks and share one depot

*Why one rule per product is not enough*

- **Trucks.** 60 m3 and 20 tonnes, SAR 2,400 a trip, one supplier per truck.
- **Refrigerated trucks (reefers).** Dairy only: 40 m3 and 14 tonnes, SAR 3,200 a trip, two a week.
- **Depot space.** 200 m3 received a week at depot D5. The newsvendor orders need 218.8.

#### [day3#programme-in-words] What the solver may change, what it pays, and what it must respect

*The plan in plain words*

- **It may change: the variables.** Cases of each of the 20 products, and how many trucks and reefers each supplier sends.
- **It pays: the objective.** Each trip, plus the newsvendor's rate for each case below or above the target.
- **It must respect: the constraints.** 60 m3 and 20 tonnes a truck, two reefers, and 200 m3 of depot space a week.

> When the variables are whole numbers, this is an integer programme.

#### [day3#integer-programme] Variables, an objective and constraints, solved together by HiGHS

*The same three parts in code*

```python
# file: labs/_src/D3_2_solve_order_truck.py
q[i]      = prob.add_variable(f"q_{p}", lowBound=0, cat="Integer")   # cases
trucks[s] = prob.add_variable(f"trucks_{s}", lowBound=0, cat="Integer")
prob += trip_cost * trucks + underage * short + overage * over
prob += q[i] - target[i] == over[i] - short[i]
prob += lpSum(case_m3 * q[i] for i in s) <= 60 * trucks[s], f"m3_{s}"  # and kg_, reefers
prob += lpSum(case_m3 * q[i]) <= 200, "depot_space"
prob.solve(pulp.HiGHS(msg=False))
```

#### [day3#why-integers] The dry goods fill 1.26 trucks. How many do you send?

*From volume to trips*

- **Continuous variable.** 1.26 trucks at SAR 3,014: a price no driver charges. The plan looks cheaper than it is.
- **Integer variable.** One truck or two, and half a truck costs a whole trip. The solver searches the whole numbers (branch and bound) and proves the best.

#### [day3#plan-result] One truck or two for the dry goods: what did the solver choose?

*Depot D5, 11 to 17 May 2026 (course run)*

| Supplier | Trucks | Cut below target |
| --- | --- | --- |
| S1 rice, flour, sugar | 1 | 353 cases: 340 of P003, 12 of P001, 1 of P002 |
| S2 beverages | 2 | none |
| S3 chilled dairy | 2 reefers | none |
| S4 dates | 1 | none |

Objective SAR 21,585. The depot is full: 200.0 of 200 m3.

#### [day3#binding-constraints] Which limit is worth paying to relax?

*Reading the solution*

Slack is the unused part of a limit. A limit with no slack left binds.

| Limit | Slack | If we relax it |
| --- | --- | --- |
| Depot space | 0.02 m3 | 10 m3 more saves SAR 1,703 that week |
| Two reefers | 0 reefers | a third saves nothing: the two have 26.5 m3 free |
| Weight of the dry-goods truck | 1 kg | tight because the cut was sized to fit one truck |

Binding is not enough: a limit matters only when relaxing it lowers the cost.

#### [day3#checkpoint-2] Should the capacity planner pay for a third reefer?

*Checkpoint*

**Question:** The plan uses both reefers, so the reefer constraint has zero slack. The two reefers carry 53.5 of their 80 cubic metres. A haulier offers a third reefer for SAR 900 this week. What do you tell the capacity planner?

- A. Accept: the reefer constraint binds, so more reefers help
- B. Decline: re-solving with three reefers would not change the plan, because dairy already fits
- C. Accept: a third reefer frees depot space for dry goods
- D. Accept: it is cheaper than the SAR 1,703 that capacity is worth

#### [day3#lab-3-2] Orders and trucks for one depot week

Lab 3.2 · 25 min

Solve an order and truck-allocation programme for one depot week: 20 products, four suppliers, integer trucks, reefer and depot-space limits, solved with HiGHS through PuLP.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D3_2_solve_order_truck.ipynb)

- [ ] Variables and objective (6 min)
- [ ] Constraints: trucks, reefers, space (7 min)
- [ ] Solve and read the plan (6 min)
- [ ] Which constraint binds (6 min)
- [ ] ✱ Stretch: Add a minimum order per supplier

### Session 3: Scoring by regret

#### [day3#s3] Scoring by regret

*Session 3*

- Compute the realised cost of a plan made from each forecaster
- Compute regret against the plan made with hindsight
- Compare the ranking by regret with the ranking by error

Course map: Day 3 of 4, session 3 of 4

#### [day3#regret-defined] Regret is what the order cost, minus what the best order in hindsight would have cost

*Scoring a forecaster by its decisions*

1. **Forecast** quantiles for the week
2. **Order** the critical quantile
3. **Demand happens** cost of short and left over
4. **Regret** minus the hindsight cost

> **Without capacity limits** the hindsight order is the demand itself, so regret is the realised cost.

#### [day3#regret-one-week] The same order misses demand by 27 cases twice. Which week costs more?

*One product, two weeks*

| Rice P001, order 527 cases | Demand | Miss | Cost per case | Regret |
| --- | --- | --- | --- | --- |
| A quiet week | 500 | 27 left over | SAR 1.85 | SAR 50 |
| A busy week | 554 | 27 short | SAR 14.10 | SAR 381 |

An error measure that counts cases sees two equal misses; regret sees one week that costs over seven times the other.

#### [day3#error-vs-regret] Error weighs every quantile and product alike; regret weighs them by what they cost

*Two ways to weigh a miss*

- **Scaled quantile loss.** The 0.1, 0.5 and 0.9 quantiles of every product, each scaled to its own series.
- **Regret.** The 0.9 quantile of rice and the 0.25 quantile of dairy, in riyals: a dairy leftover costs SAR 40 to 97 a case.

#### [day3#two-rankings] Do the two rankings agree?

*12 weeks, 20 products, no capacity limit (course run)*

| Forecaster | Loss, 12 weeks | Regret, 12 weeks | Loss, from 2026-05-10 only | Regret, from 2026-05-10 only |
| --- | --- | --- | --- | --- |
| LightGBM, tuned | 0.421 | SAR 100,672 | 0.384 | SAR 30,761 |
| Zero-shot + covariates (stand-in) | 0.506 | SAR 136,339 | 0.530 | SAR 56,845 |
| Smoothing | 0.598 | SAR 148,737 | 0.565 | SAR 51,832 |

Over twelve weeks, yes; from one start date, no. The week's best forecaster differs between the two in 5 of 12 weeks.

#### [day3#regret-interval] LightGBM had the lower regret. Skill, or twelve lucky weeks?

*Weekly regret, paired by week*

| Item | Value |
| --- | --- |
| LightGBM minus zero-shot | SAR -2,972 a week (-7,820 to +506) |

Twelve weeks cannot tell: the 95% bootstrap interval of the mean weekly difference crosses zero.

#### [day3#checkpoint-3] Why did the rankings flip?

*Checkpoint*

**Question:** At the origin 2026-05-10, the zero-shot forecaster has the lower scaled quantile loss of the two. Yet its orders cost SAR 5,000 more than smoothing's over the four weeks. Which explanation fits?

- A. The scaled quantile loss was computed wrongly
- B. Regret depends on demand, not on the forecaster
- C. Its errors fell where they cost most: dairy overage and the Eid al-Adha week
- D. Smoothing is the better forecaster for the wholesaler

#### [day3#lab-3-3] Regret against error

Lab 3.3 · 25 min

Rank three forecasters by regret and by error: plans from each forecaster's quantiles over twelve weeks, realised cost, regret against hindsight and the two rankings side by side.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D3_3_rank_three_forecasters.ipynb)

- [ ] Plans from three forecasters (6 min)
- [ ] Realised cost (5 min)
- [ ] Regret against hindsight (6 min)
- [ ] Two rankings, side by side (8 min)
- [ ] ✱ Stretch: Repeat with a lower shortage cost: does the ranking change?

### Session 4: Uncertainty in the plan

#### [day3#s4] Uncertainty in the plan

*Session 4*

- Simulate weekly demand scenarios with correlated days and products
- Report shortage probability and fill rate of a fixed plan
- Show how independence assumptions understate shortage risk

Course map: Day 3 of 4, session 4 of 4

#### [day3#plan-risk] A plan that is right on average can still fail in the weeks that matter

*What the expected cost hides*

- **Simulate** 2,000 possible weeks of demand, called scenarios, and run the fixed plan through them.
- **Report** for each product how often it runs short and how much demand it serves.
- **Check the assumptions** on past errors: are the bands the right width, are days and products independent?

#### [day3#shortage-and-fill] Count the bad weeks, or count the cases served

*Two ways to report a shortage*

- **Shortage probability.** The share of weeks with any case short. A week 1 case short counts like a week 300 short.
- **Fill rate.** Cases delivered divided by cases demanded. Order 527, demand 554: 527 / 554 = 95.1%.

> **Report both.** Customers feel the weeks; finance feels the cases.

#### [day3#shared-shocks] One shock shared by all products, one per product-week, one per day

*How demand moves together*

```python
# file: labs/_src/D3_4_stress_test_plan.py
a = np.sqrt(rho_prod)                     # all products, same week
b = np.sqrt(max(rho_day - rho_prod, 0))   # one product, all its days
c = np.sqrt(1 - a**2 - b**2)              # the rest, day by day
z = a * N(n, 1, 1) + b * N(n, 20, 1) + c * N(n, 20, 7)
daily = np.maximum(mu + scale * sd * z, 0)
```

The two `rho` values are correlations: how far errors move together, from 0 (not at all) to 1.

#### [day3#measured-errors] Are the bands right, and are days and products independent?

*The zero-shot forecaster's past errors (course run)*

- **Scale 1.29.** Errors spread 29% wider than the bands say, as the backtest's 74% warned.
- **Across products 0.09.** Same-day errors of two products move together a little.
- **Across days 0.04.** Within a week, one product's days are nearly independent.

#### [day3#stress-result] How bad is a bad week?

*2,000 weeks in each row, the truck plan of Session 2 (course run)*

| Scenarios | Mean shortage probability | 3 or more in-stock products short | Fill rate | Shortage cost, bad week (95th percentile) |
| --- | --- | --- | --- | --- |
| Independent, bands as given | 32% | 27% | 90.8% | SAR 11,544 |
| As measured | 38% | 49% | 88.5% | SAR 23,829 |
| Stress (shared shock 0.3) | 41% | 46% | 86.1% | SAR 39,343 |

Independent days and bands taken at face value are the optimistic corner. P003, cut to fit one truck, runs short in every scenario (fill rate 12%).

#### [day3#sample-average] Optimise on the scenarios themselves: sample average approximation

*When the risk is too high*

- **Today's plan.** One target per product from the forecast, then a programme that charges distance from the target.
- **On scenarios.** Shortfall and leftover variables for each of 200 scenarios; minimise the average cost under the same capacity.

#### [day3#checkpoint-4] How likely are two shortages together?

*Checkpoint*

**Question:** With the orders fixed, rice and sugar each run short in 10% of weeks. A planner reports a 1% chance that both run short in the same week. When is that report most wrong?

- A. When a shared shock, such as a pre-Eid rush, lifts both demands in the same week
- B. When both orders were cut to fit the same truck
- C. When each product's days are independent of each other
- D. When the forecaster's bands are too wide

#### [day3#lab-3-4] Stress-test the plan

Lab 3.4 · 25 min

Stress-test the plan with simulated demand and report shortage risk: 2,000 scenarios, correlated and independent, shortage probability and fill rate per product.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D3_4_stress_test_plan.ipynb)

- [ ] Scenarios from the forecast (6 min)
- [ ] Run the plan through them (6 min)
- [ ] Shortage risk per product (6 min)
- [ ] Correlated against independent (7 min)
- [ ] ✱ Stretch: Re-solve the plan on 200 scenarios and compare the risk

#### [day3#wrap-up] Judge forecasts by the decisions they cause, and report the plan's risk

*Day 3 · Three things to keep*

- **Order the quantile.** The critical ratio, not the mean; dairy below the median.
- **Decide together.** Trucks and space make orders compete; price a constraint by re-solving.
- **Regret and risk.** Rank forecasters in riyals, with an interval; stress the plan before signing.

#### [day3#next] Shift and adoption

*Tomorrow · Day 4*

The new northern region: what has changed, what our models can still promise there, and what must be true before one of them is adopted.

- Unfinished labs from today can be finished at home; every Day 4 lab starts from supplied files.
- Skim the Personal Data Protection Law's transfer regulation summary in the course README.
