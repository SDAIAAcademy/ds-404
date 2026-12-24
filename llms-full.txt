---
course: "Advanced Modelling for Structured Data"
code: "DS-404"
version: "2027.5.1"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-404/"
---

# Advanced Modelling for Structured Data

Decide when pretrained models, stronger table models, stacked ensembles and decision-aware pipelines earn their place, measured against tuned baselines and under shift

Participants decide when pretrained models, stronger table models, ensembles and decision-aware pipelines earn their place in structured-data work. On a fictional food wholesaler's synthetic orders and demand, they test pretrained tabular models against tuned baselines, encode many categories without leakage, constrain models with domain knowledge, choose the loss for the decision, stack models out of fold, turn supplied forecasts into orders by optimisation, score forecasters by decision cost and validate under the shift of a new depot region. They end with an adoption decision weighing accuracy, licence, cost and data residency.

- **Audience:** Practitioners. Data scientists who have completed the level 300 core or can show equivalent work: a defended analysis with a validated model or a causal estimate that they can explain.
- **Prerequisites:** DS-304 Forecasting and Time Series; DS-305 Uncertainty, Interpretability and Model Validation; Tunes boosted-tree models with cross-validation; Backtests forecasters with rolling-origin cross-validation; Formulates a simple linear programme, or completes the pre-work; Setup: a laptop CPU with uv, or Google Colab. No key and no model download is needed on a laptop: the pretrained models run in a Colab runtime, and a labelled stand-in answers elsewhere. Run 00_setup_check before Day 1; see labs/README.md.
- **Case study:** A fictional food wholesaler: The case organisation has four depots in three established regions and a new northern region. Participants test a pretrained tabular model against a tuned boosted-tree baseline on 80,000 orders, strengthen the baseline with out-of-fold customer statistics, monotone constraints, a loss chosen for each decision and a stack of four models, turn supplied quantile forecasts of daily demand over three Hijri years into orders and truck plans by optimisation, rank forecasters by the regret they cause, validate a model under the shift of the new region and end with an adoption decision on licence, cost and data residency. All data is synthetic and generated with a fixed seed.

## Outcomes

- LO1 (Performance): Evaluate a pretrained tabular model against a tuned, ensembled boosted-tree baseline across training-set sizes, given late-delivery records from 500 to 50,000 orders and a fixed compute budget
- LO2 (Performance): Evaluate out-of-fold target statistics, monotone constraints and the choice of loss for a boosted-tree model, measured in grouped folds, on new customers and on a new region, given 80,000 late-delivery orders from 1,750 customers
- LO3 (Applied): Implement a stacked ensemble of table models from out-of-fold predictions and judge its gain over the best single model against its interval and its run time, given four candidate models including a pretrained model's supplied predictions
- LO4 (Performance): Build a predict-then-optimise pipeline and judge forecasters by the decision cost they cause, given capacity limits, holding costs and shortage costs
- LO5 (Performance): Diagnose distribution shift between training and deployment data and validate a model under it, given a new depot region and a holiday season that moves between years
- LO6 (Performance): Decide whether to adopt a pretrained model for one task, weighing accuracy, cost, licence and data residency, given two candidate models, their licences and the wholesaler's data classification

## Day 1: Pretrained models for tables

A tuned baseline, a pretrained model and the curve between them

#### [day1#title] Pretrained models for tables

*SDAIA Academy · Advanced Modelling for Structured Data*

Day 1: A tuned baseline, a pretrained model and the curve between them

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-404

#### [day1#four-days-one-decision] Four days of evidence, then one adoption decision you defend

*The course at a glance*

- **Day 1 · Compare.** Does a ready-made model beat one we tuned ourselves?
- **Day 2 · Improve.** What makes our own model stronger, and what only looks stronger?
- **Day 3 · Decide.** What do forecast errors cost once we order from them?
- **Day 4 · Adopt.** Does it all hold in a new region, and may we use the model?

> **Day 5 · Capstone.** An evaluation plan and an adoption decision for one task, in a public repository, defended before two assessors.

#### [day1#evidence-before-adoption] Every claim this week has to pass three tests

*How this course works*

- **Fair.** Same data, same test customers, same metric, and the tuning effort written down.
- **Sized.** How large is the difference, and how sure are we?
- **Decided.** Accuracy is one column. Cost, licence and the data's classification are the others.

> **AI policy.** Artificial intelligence (AI) off for the Day 1 baseline (Lab 1.1). In the other labs an assistant may give hints, not finished pipelines. In the capstone, anything goes, with a verification note and a live defence.

#### [day1#food-wholesaler] A fictional food wholesaler wants to know which new models earn their place

*One case study all week*

The case organisation has four depots in three established regions, and a new northern region.

- **80,000 orders.** Over three Hijri years, with delivery hours and a late flag. 8,000 of them come from the new region.
- **400 demand series.** 100 products at four depots, daily, with Ramadan and both Eids from the Umm al-Qura calendar.
- **Costs and capacity.** Margins, holding and spoilage, trucks and depot space.

#### [day1#where-models-run] The new models run in Colab; on a laptop a labelled stand-in answers

*Lab environment*

1. Run `00_setup_check.ipynb` before Session 1.
2. In **Colab**, the first cell installs a pretrained model, one its vendor has already trained on other tables or series. Nothing downloads to your laptop.
3. Elsewhere a **stand-in**, a simpler model, answers. Every result prints which one answered.
4. Every lab starts from supplied files. No lab needs another lab's output.

```bash
# file: terminal (local option)
git clone https://github.com/SDAIAAcademy/ds-404
cd ds-404/labs
uv sync
uv run jupyter lab
```

#### [day1#agenda] Pretrained models for tables

*Today*

- **Session 1 · A fair baseline under a stated budget**: A pretrained model is judged against a baseline tuned under a stated budget, on the folds the challenger will use
- **Session 2 · In-context learning on tables**: A tabular foundation model reads the training rows as context and predicts without training on them
- **Session 3 · Learning curves decide**: One score is one point on a curve: compare models across training sizes with intervals
- **Session 4 · Reading a leaderboard claim**: Recount a vendor's benchmark wins before you believe them

#### [day1#course-map] The course at a glance

*Advanced Modelling for Structured Data*

#### [day1#course-assumes] What this course assumes you know

*Refresher*

- Boosted trees add many small decision trees, each correcting the errors left so far. LightGBM is one library for them.
- Random search draws model settings (a configuration) at random, scores each and keeps the best.
- Cross-validation cuts the data into folds and scores each with a model trained on the others. Grouped folds keep each customer in one fold.
- AUC, the area under the receiver operating characteristic curve: the chance that a late order scores above an on-time one.
- A 95% interval is the range of values the data leaves plausible for a result.

More depth: AE-201, DS-305.

### Session 1: A fair baseline under a stated budget

#### [day1#s1] A fair baseline under a stated budget

*Session 1*

- State a tuning budget in fits and seconds before comparing models
- Tune and ensemble a boosted-tree baseline under that budget, on folds grouped by customer
- Record the baseline's protocol so that a challenger is scored on the same folds

Course map: Day 1 of 4, session 1 of 4

#### [day1#new-model-old-baseline] "Is the new model better?"

*What the head of supply planning asks*

**Head of supply planning:** A vendor says its pretrained model predicts late deliveries better than anything we have. Should we switch?

**Data scientist:** Better than our boosted trees after we tune them with the same effort, on our own customers? Give me today.

- **The target.** Late: delivered after the promised hours. 18% of orders in the established regions.
- **The trap.** An untuned baseline makes any new model look good.

#### [day1#budget-before-search] Write the search effort down before you start

*Before any search*

| Item | Lab 1.1 | Why it is fixed first |
| --- | --- | --- |
| Configurations | 20, drawn at random | More draws always find a luckier one |
| Folds | 5, grouped by customer | The estimate the search optimises |
| Fits | 100, plus 3 refits | The unit a pretrained model is compared in |
| Seconds | measured, on a laptop's central processor (CPU) | The cost the adoption memo reports |

> This list is the tuning budget, and it is part of the result: "AUC 0.78 after 103 fits" can be compared; "AUC 0.78" cannot.

#### [day1#search-space] Six parameters, each with a range that a practitioner would defend

*What the search draws from*

```python
# file: wholesale.sample_config
{"learning_rate":     log-uniform 0.02 to 0.2,
 "num_leaves":        7, 15, 31 or 63,
 "min_child_samples": 10, 20, 50 or 100,
 "n_estimators":      100, 200 or 400,
 "colsample_bytree":  0.6, 0.8 or 1.0,
 "reg_lambda":        0, 1 or 5}
```

The best of 20 in the course run: 7 leaves, learning rate 0.021, 400 trees, 60% of features per tree. Small trees and many of them.

#### [day1#recall-validation-tuning] The same customers order again and again

*Two ways to cut the folds*

- A customer's distance and segment never change.
- Random folds put a customer on both sides, so the model recognises them.

| Same model, 5,000 orders | AUC |
| --- | --- |
| Held-out customers: the truth | 0.785 |
| Random 5-fold | 0.799 |
| Grouped 5-fold | 0.779 |

> A gap of 0.02 is larger than most differences between models this week, so we keep each customer on one side.

#### [day1#top-three-ensemble] The single best of 20 draws is partly the best by chance

*The last step of the baseline*

- **Average the top three.** Refit each on all training orders; average the **probabilities**. Several models answering as one are an ensemble.

**0.784** held-out AUC of the three-model average; the single best scored 0.785

> The average did not raise the score. We keep it because it moves less from sample to sample: the challenger must beat a stable baseline, not a lucky one.

#### [day1#checkpoint-1] What must the baseline's record contain?

*Checkpoint*

**Question:** Next week a colleague will score a pretrained model against your baseline. Which record lets that comparison be fair?

- A. The baseline's best AUC and its winning configuration
- B. The customer folds, the metric, the search space, and the fits and seconds spent
- C. The trained model file, so the challenger can be compared on any data
- D. The refitted ensemble and its held-out AUC of 0.784

#### [day1#lab-1-1] A tuned baseline under a budget

Lab 1.1 · 25 min

Tune a boosted-tree baseline under a fixed budget with grouped cross-validation: twenty random configurations on 5,000 orders, grouped by customer, against random K-fold, then a three-model ensemble (AI-off).

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D1_1_tune_boosted_tree.ipynb)

- [ ] Load the orders and fix the budget (3 min)
- [ ] Grouped folds by customer (5 min)
- [ ] Random search under the budget (8 min)
- [ ] Grouped against random K-fold (5 min)
- [ ] Ensemble the top three (4 min)
- [ ] ✱ Stretch: Spend the same budget on a finer grid of two parameters

### Session 2: In-context learning on tables

#### [day1#s2] In-context learning on tables

*Session 2*

- Describe what a tabular foundation model learns in pretraining and what it does at prediction
- Run a pretrained tabular model on the same folds as the baseline
- Compare accuracy and run time with the tuning time included

Course map: Day 1 of 4, session 2 of 4

#### [day1#training-rows-as-context] It reads your labelled rows and predicts, with no training on them

*Inside a pretrained model*

1. **Pretraining** once, by the vendor, mostly on synthetic tables
2. **Context** your labelled training rows
3. **Query** your test rows
4. **Output** probabilities, with no parameter updated

> **Two names.** Predicting from rows read as context is in-context learning. A model pretrained to do it on any table is a tabular foundation model.

#### [day1#cost-moves-to-predict] The two models spend their time in different places

*Where the seconds go*

|  | Boosted trees | In-context model |
| --- | --- | --- |
| Fit | builds trees | stores rows |
| Tuning | many fits | usually none |
| Predict | walks trees: cheap | reads all training rows: grows with both sizes |
| Hardware | CPU | graphics processor (GPU) for large tables |

- **For the wholesaler.** Scoring 2,000 orders every night is cheap either way. Scoring 50,000 with 50,000 rows of context is not.

#### [day1#two-families] Two families of tabular foundation models, with different licences

*The models in the tool slot*

- **TabICL (TabICLv2).** Classification and regression. Code and weights under BSD-3-Clause, a permissive licence.
- **TabPFN family (TabPFN-2.5, 2.6).** Weights under Prior Labs' non-commercial licences: testing and research, not production, without a commercial licence.

> **Names and licences change.** Checked on the official pages in November 2026. Check again before a cohort.

#### [day1#same-folds-same-metric] Score both models on the same folds

*A fair comparison in code*

```python
# file: Lab 1.2
folds = U.grouped_folds(data.customer, 5)
gbm = fold_scores(lambda: U.lgbm(**best_cfg),
                  X, y, folds)
pre = fold_scores(make_pretrained, X, y, folds)
diff = pre.auc - gbm.auc        # fold by fold
U.mean_ci(diff)
```

- **On the same folds.** A hard fold is hard for both models; the paired difference, taken fold by fold, cancels it.
- **On separate splits.** Each model on its own split adds split noise to the comparison.

#### [day1#comparison-with-tuning] At 2,000 orders, can you tell the two models apart?

*Two models, five folds (course run)*

| Answered by | AUC (mean ± standard deviation) | Fit s | Predict s | Tuning s |
| --- | --- | --- | --- | --- |
| Tuned LightGBM | 0.779 ± 0.027 | 0.39 | 0.008 | 40 |
| Stand-in | 0.771 ± 0.035 | 0.23 | 0.073 | 0 |

Paired difference, stand-in minus baseline: -0.008, 95% interval -0.022 to +0.006. No difference we can detect, and one of the two needed 40 seconds of tuning.

#### [day1#preprocessing-moves] A pretrained model brings its own preprocessing: know what it does to your columns

*What changed besides the model*

- **Scaling.** Rescaled inside the model. Trees never needed it.
- **Categories.** The segment is stored as a code 0 to 3. A careless pipeline feeds it as a number.
- **Several passes.** The average over transformed copies of the table (TabICL's `n_estimators`).

> **Fairness cuts both ways.** The pretrained model is an ensemble by default; that is why the baseline is one too.

#### [day1#checkpoint-2] What makes the run-time comparison fair?

*Checkpoint*

**Question:** On the same processor, the pretrained model took 0.3 seconds per fold and the baseline 0.4. The planning analyst concludes the pretrained model is cheaper. What is missing from his comparison?

- A. The type of processor each model ran on
- B. Nothing: fit time is the cost that matters
- C. The 103 fits the baseline's tuning cost before that fit
- D. The AUC of each model on the same folds

#### [day1#lab-1-2] A pretrained model on the same folds

Lab 1.2 · 25 min

Run a pretrained tabular model on the same splits; compare accuracy and run time: the same grouped folds of 2,000 orders, the model's own preprocessing, and a table that counts the baseline's tuning time.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D1_2_run_pretrained_tabular.ipynb)

- [ ] Who answers: the model or the stand-in (3 min)
- [ ] Same folds, same metric (6 min)
- [ ] Fit and predict, timed (7 min)
- [ ] The comparison table with tuning time (6 min)
- [ ] What changed in the preprocessing (3 min)
- [ ] ✱ Stretch: Give the pretrained model the raw categories and compare

### Session 3: Learning curves decide

#### [day1#s3] Learning curves decide

*Session 3*

- Build learning curves from repeated subsamples at six training sizes
- Put an interval on each point and read where the curves cross
- State where each approach wins and where the evidence is too thin to say

Course map: Day 1 of 4, session 3 of 4

#### [day1#one-score-one-point] A score at one training size is one point on a curve

*Why one comparison is not enough*

- The wholesaler has **500 orders** for a new segment and **50,000** for its oldest depots.
- Pretrained models are often strongest on small tables; tuned trees catch up as rows grow.
- The score drawn against the training size is a learning curve. Where two curves cross, if they cross, is the decision.

- **Six sizes.** 500, 1,000, 2,000, 5,000, 10,000 orders in the lab; 50,000 supplied.

#### [day1#repeats-make-intervals] Repeat every point on a fresh subsample to see how far it moves

*How each point is made*

1. **Draw** *n* orders from the pool
2. **Tune** the baseline: 8 configurations, grouped folds
3. **Score** both on the same held-out customers
4. **Repeat** with a new seed

> **The interval is over samples.** It answers "what if the wholesaler had drawn other orders of this size?"

#### [day1#curves-overlap] Where, if anywhere, does one model win?

*The wholesaler's late deliveries (course run)*

| Training orders | Tuned LightGBM, AUC (95% interval) | Stand-in, AUC (95% interval) |
| --- | --- | --- |
| 500 | 0.740 (0.704 to 0.775) | 0.750 (0.725 to 0.775) |
| 2,000 | 0.768 (0.733 to 0.804) | 0.765 (0.754 to 0.775) |
| 10,000 | 0.777 (0.747 to 0.807) | 0.774 (0.770 to 0.778) |
| 50,000 (supplied) | 0.775 (0.764 to 0.786) | 0.777 (0.777 to 0.778) |

Nowhere. At every size the interval of the paired difference contains zero.

#### [day1#reading-a-crossover] When does a gap between two curves count as a win?

*How to read two curves*

- **Pretrained wins.** The whole interval of (pretrained minus baseline) above zero.
- **Baseline wins.** The whole interval below zero.
- **Cannot tell.** The interval contains zero. Say so, and say what more evidence would decide it.

> **Overlapping error bars are not the test.** Two bars can overlap while the paired difference is clear, because the repeats are paired.

#### [day1#beyond-the-last-point] Do not extend a curve past its last measured size

*What the curve does not say*

- The 50,000-order point is supplied because it could not be guessed from 10,000.
- Run time grows differently: at 50,000, 24 seconds for the baseline (tuning included) and 21 for the stand-in.
- A real in-context model at 50,000 rows needs a GPU; that is a cost line, not a footnote.

#### [day1#checkpoint-3] What does this point say?

*Checkpoint*

**Question:** At 500 orders, three repeats give the pretrained model a mean AUC 0.011 above the tuned baseline. The 95% interval of the paired difference runs from -0.031 to +0.052. What goes in the memo?

- A. No difference detectable at 500 orders with three repeats
- B. The pretrained model wins on small data
- C. The two models are equally accurate at 500 orders
- D. The comparison is invalid and should be dropped

#### [day1#lab-1-3] Learning curves with intervals

Lab 1.3 · 25 min

Plot both models across six training sizes, using supplied scores for the largest: repeated subsamples at 500 to 10,000 orders, intervals per point, and the supplied 50,000-order scores.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D1_3_plot_both_across.ipynb)

- [ ] The sizes and the repeats (4 min)
- [ ] Score both models at each size (9 min)
- [ ] Intervals per point (5 min)
- [ ] Add the supplied largest size and plot (4 min)
- [ ] Where each approach wins (3 min)
- [ ] ✱ Stretch: Add the run time per size as a second panel

### Session 4: Reading a leaderboard claim

#### [day1#s4] Reading a leaderboard claim

*Session 4*

- Find unequal tuning budgets in a benchmark table
- Remove datasets the pretrained model may have seen or been selected on
- Recount wins as a paired difference with an interval

Course map: Day 1 of 4, session 4 of 4

#### [day1#vendor-claim] "Beats gradient boosting on 35 of 36 benchmark datasets"

*The planning analyst's email*

**Planning analyst:** Look at this slide from the vendor. 35 out of 36! Should we just switch?

**Data scientist:** Send me the table behind it, not the slide.

- **Three questions for any claim.** Was the baseline tuned as much? Was the model scored on data it was built or selected on? How big is each win, with an interval?

#### [day1#unequal-budgets] The claim's boosted trees got zero tuning trials; the pretrained model averaged eight passes

*The first column to read*

- **35 / 36** wins as claimed: defaults against an ensemble
- **23 / 36** wins against trees tuned with 100 trials
- **11 / 23** wins without the datasets the model was built or chosen on

#### [day1#pretraining-overlap] A model scored on datasets it was selected on is grading its own homework

*The second column to read*

- Pretraining overlap: the dataset, or a copy, was in the training data.
- Selection overlap: the dataset was used to choose the model's settings or version.

- **In the table.** Either kind inflates the score on that dataset. 13 of 36 carry the flag: drop them before counting.

> Pretraining on synthetic tables lowers the risk of the first kind. Choosing models on public benchmarks keeps the second alive.

#### [day1#paired-difference-slices] On the 23 clean datasets, how big is the advantage?

*The third question*

| Clean datasets | Count | Pretrained minus tuned, AUC | 95% interval |
| --- | --- | --- | --- |
| All | 23 | -0.0005 | -0.005 to +0.004 |
| Under 3,000 rows | 10 | +0.009 | +0.005 to +0.013 |
| 3,000 rows or more | 13 | -0.008 | -0.011 to -0.005 |

Zero on average hides two effects, and counting wins hid both. The intervals come from a bootstrap: redraw the datasets many times and recompute the mean.

#### [day1#own-curve-beats-claim] Someone else's benchmark sets a hypothesis; your own curve tests it

*The reply*

Prompt for Reply to the planning analyst:

```text
The claim compared an eight-member pretrained ensemble with untuned trees. At equal tuning and without the 13 overlapping datasets, the advantage is zero on average: positive under 3,000 rows, negative above. On our late-delivery data the two approaches cannot be told apart at any size from 500 to 50,000 orders.
```

#### [day1#checkpoint-4] Which fact voids the claim first?

*Checkpoint*

**Question:** A benchmark table shows a pretrained model winning 30 of 32 datasets. Which single fact, if true, most undermines the claim?

- A. The pretrained model was slower on every dataset
- B. Most of the datasets are publicly available
- C. Half of the datasets have fewer than 3,000 rows
- D. The boosted trees were run at default settings

#### [day1#lab-1-4] Check a leaderboard claim

Lab 1.4 · 25 min

Check a claim for unequal tuning budgets and pretraining overlap: recount a vendor benchmark table at equal budgets, drop overlapping datasets and put an interval on the paired difference.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D1_4_check_claim_unequal.ipynb)

- [ ] Read the claim and its table (4 min)
- [ ] Equal budgets (6 min)
- [ ] Drop overlap (5 min)
- [ ] Paired difference with an interval (6 min)
- [ ] Set it beside your own curve (4 min)
- [ ] ✱ Stretch: Count how many datasets the claim would need to hold at equal budget

#### [day1#wrap-up] A fair comparison is designed before it is run

*Day 1 · Three things to keep*

- **Budget and folds.** Write the tuning budget down; keep each customer on one side.
- **Curves, not points.** Compare across sizes, with intervals of the paired difference.
- **Claims are hypotheses.** Equal budgets, no overlap, an interval; then your own data.

#### [day1#next] Stronger tabular models, built honestly

*Tomorrow · Day 2*

The same orders and four ways to improve our own model, each tested on customers it never saw.

- Keep today's protocol: Day 2 scores every change on the same held-out customers.
- No download tomorrow: every lab runs on a laptop CPU.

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

## Capstone: Capstone project presentations

An evaluation protocol and an adoption decision, defended before two assessors

#### [capstone#title] Capstone project presentations

*SDAIA Academy · Advanced Modelling for Structured Data*

Capstone: An evaluation protocol and an adoption decision, defended before two assessors

Data Science Track · 4 teaching days + capstone day · 10 min talk and demo · 10 min Q&A · DS-404

#### [capstone#agenda] How the presentations run

*Capstone*

- **Expectations and final prep**: the rubric, a last rehearsal, then the first presentations
- **Presentations**: each one timed, with questions after it
- **Review and closing**: peer feedback, the trainer's review, what next

#### [capstone#rubric] The rubric

*How presentations are scored*

| Item | Value |
| --- | --- |
| Fair comparison | 25% |
| Validation under shift | 25% |
| Ensemble or decision analysis | 20% |
| Adoption reasoning | 15% |
| Reproducibility | 15% |

> **Show results from at least two measured runs.** A claim without a number is a plan, not a result.

#### [capstone#format] Ten minutes to defend the decision, ten minutes of questions from two assessors

*Format*

- **1 · The task and the decision.** Which task, who decides, what is decided. One slide.
- **2 · The protocol.** The tuned baseline and its budget, two pretrained candidates, the ensemble, the validation scheme and the shift it matches.
- **3 · Results and conditions.** Every number with its interval and its run; regret where a decision follows; the adoption decision with its conditions.

> **Peer feedback.** After each defence, everyone writes one strength, one question and one suggestion.

#### [capstone#shift-question] An assessor names a new shift; you predict which result changes before you re-run

*Inside the ten minutes of questions*

1. **Scenario** e.g. a third region, a supplier change, Ramadan inside the test window
2. **Prediction** which validation number moves, and which way
3. **Re-run** the protocol on the new split, live or right after

> **What earns the marks.** A prediction with a reason, then an honest comparison with the re-run, whichever way it went.

#### [capstone#running-order] Who presents when

*Running order*

| # | Presenter | Project |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Final prep · 20 minutes

*Before the first presentation*

Rehearse once, record a backup, try the demo on this screen.

#### [capstone#now-presenting] Now presenting

*Now presenting*

#### [capstone#review] What the presentations showed

*Trainer review*

- **Strongest patterns.** What several projects got right.
- **Common gaps.** What most projects would fix next.
- **One surprise.** Something nobody expected.

#### [capstone#what-next] Keep going

*After the course*

- **Your project stays yours:** keep it reproducible, and re-run the protocol when the data or the candidates change
- **The follow-up task, within three weeks:** apply the evaluation protocol to one workplace or public dataset and report the measured results to the trainer
- **Next in the Academy:** DS-401 for decisions from Bayesian models, DS-403 for evaluating AI systems, DS-407 for leading analytical work

#### [capstone#thanks] Thank you

*SDAIA Academy*

Advanced Modelling for Structured Data
