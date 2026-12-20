# Answer key

For trainers. The case is a fictional food wholesaler (the case organisation), called the wholesaler below. The answers to the checkpoint questions at the end of every lab notebook, and the letters of the right options in the decks' checkpoints. The reference numbers each lab produced are in `labs/data/reference/<lab>.json`.

## Deck checkpoints

| Deck | Slide | Right option |
|---|---|---|
| day1 | checkpoint-1 | B: The customer folds, the metric, the search space, and the fits and seconds spent |
| day1 | checkpoint-2 | C: The 103 fits the baseline's tuning cost before that fit |
| day1 | checkpoint-3 | A: No difference detectable at 500 orders with three repeats |
| day1 | checkpoint-4 | D: The boosted trees were run at default settings |
| day2 | review-day1 | C: More repeats at 500 and 1,000 orders whose paired interval stays above zero |
| day2 | checkpoint-1 | A: Each row's own label was inside its supplier's mean before the folds were cut |
| day2 | checkpoint-2 | B: Keep it: the direction is defensible and the cost is inside the noise |
| day2 | checkpoint-3 | C: Refit with a pinball loss at the share of days to cover, then check coverage |
| day2 | checkpoint-4 | D: Refit the weights on out-of-fold predictions, then test on held-out customers |
| day3 | review-day2 | B: Keep the single model: the gain is inside the noise and costs four models |
| day3 | checkpoint-1 | D: The 0.25 quantile |
| day3 | checkpoint-2 | B: Decline: re-solving with three reefers would not change the plan, because dairy already fits |
| day3 | checkpoint-3 | C: Its errors fell where they cost most: dairy overage and the Eid al-Adha week |
| day3 | checkpoint-4 | A: When a shared shock, such as a pre-Eid rush, lifts both demands in the same week |
| day4 | review-day3 | B: LightGBM probably costs less, but twelve weeks cannot separate the two; keep both on test |
| day4 | checkpoint-1 | C: Many northern orders have few look-alikes in the training data, so its predictions there are untested |
| day4 | checkpoint-2 | A: A region-held-out AUC near 0.77, and no promise on calibrated probabilities until northern outcomes arrive |
| day4 | checkpoint-3 | D: Weights correct a change in the inputs; the institutional gap is a change in the link, which needs northern outcomes |
| day4 | checkpoint-4 | B: The licence: its outputs are for non-commercial use only |

## Lab 1.1 · A tuned baseline under a budget

**Questions**

1. A colleague reports 0.84 AUC from random 5-fold CV on the same orders. What do you reply?
2. Your search took 100 fits. A pretrained model will be run once. Which numbers must the comparison table
   carry so that it is fair?
3. Why are the three configurations averaged on probabilities, not on predicted classes?

**Answers**

1. Random folds put a customer's orders on both sides, and the model recognises customers by fixed fields
   (distance, segment). New customers are what the wholesaler predicts for: use grouped folds or held-out customers.
2. The tuning budget in fits and seconds, the fit and predict time of each model, and the same folds and
   metric for both.
3. AUC and the cost decisions of Day 3 use the ranking and the probability; averaging classes throws both away.

## Lab 1.2 · A pretrained model on the same folds

**Questions**

1. The pretrained model's `fit` takes a fraction of a second and its `predict` takes longer. Why?
2. Your table shows the two AUCs within 0.01 and the interval of the difference crosses zero. What may you
   claim?
3. Why must both models use the same folds rather than each its own random split?

**Answers**

1. An in-context learner does its work at prediction time: it attends from each test row to the training rows.
2. Only that this experiment cannot tell them apart at 2,000 orders; Lab 1.3 asks the same question at
   other sizes.
3. Paired folds remove the split-to-split noise from the difference; separate splits add it back.

## Lab 1.3 · Learning curves with intervals

**Questions**

1. At 500 orders the pretrained model's mean is higher but the interval of the difference crosses zero.
   What do you write in the memo?
2. Why are the repeats drawn as new subsamples instead of new folds of one subsample?
3. Why are the 50,000-order scores supplied rather than computed in the lab?

**Answers**

1. That the two cannot be told apart at that size with this evidence, and how many repeats would decide it.
2. The question is how the method does on a sample of that size, so the sample itself must vary.
3. An in-context model at 50,000 rows needs a GPU and more than the lab's minutes; the file says which model
   wrote it.

## Lab 1.4 · Check a leaderboard claim

**Questions**

1. Which single column of the table voids the "35 of 36" most?
2. A dataset is public and the vendor's model card lists it among its validation suites. Keep it?
3. The clean small-data slice favours the pretrained model. What would make you act on it at the wholesaler?

**Answers**

1. `gbm_trials_as_claimed`: zero tuning trials against a model that ensembles eight passes.
2. No: it was used to select the model, so it cannot also judge it.
3. The same sign on the wholesaler's own curve at the wholesaler's sizes, with an interval that excludes zero.

## Lab 2.1 · Customer late rates, out of fold

**Questions**

1. A customer has one order in training, and it was late. What does the naive encoding put in its row?
2. Why did the out-of-fold model score below the model without the column on new customers?
3. Is the out-of-fold cross-validated AUC an estimate for known customers or for new customers?

**Answers**

1. 1.0: the row's own label. The model learns to copy the column, and cross-validation rewards it.
2. Every new customer gets the same prior, so the column carries nothing, and trees that split on it first
   spend their capacity where it no longer helps.
3. For known customers: random folds put each customer on both sides. For new customers, use grouped folds
   or the held-out customers, as on Day 1.

## Lab 2.2 · A model that respects distance

**Questions**

1. The unconstrained model says 30% of orders would be safer 10 km farther away. Is that a finding about
   deliveries?
2. Why can a constraint improve grouped cross-validation?
3. The constrained model still under-predicts the far northern orders. What would fix it?

**Answers**

1. No: it is a finding about the model. The dips follow individual customers whose distance never changes.
2. It forbids shapes that only fit the training customers; grouped folds score customers the model never saw.
3. Northern labels: a model or a correction that learns the north's steeper cost of distance (Day 4).

## Lab 2.3 · Four objectives, one target

**Questions**

1. The median model predicts zero for most orders. Is it a bad model?
2. Why does the squared-error model sometimes predict negative hours, and the Poisson model never?
3. The sales team asks for "the expected delay" on each quote. What do you ask them first?

**Answers**

1. No: most orders are on time, so zero is the best median. It is the wrong model for a total.
2. Squared error fits the hours directly; the Poisson objective fits the logarithm of the mean, so its
   predictions are exponentials and stay above zero.
3. Whether they will promise it to the customer: a promise needs a quantile that the delay beats most of the
   time, not the mean.

## Lab 2.4 · A stack of four table models

**Questions**

1. Why are the weights fitted on out-of-fold predictions and not on predictions of the refitted models?
2. The stack's test log loss is 0.0010 lower, with an interval from -0.0021 to +0.0002. What do you recommend?
3. Why is the simple average worse than the best single model here, when it is hard to beat for models of similar quality?

**Answers**

1. A refitted model has seen every training row, so its predictions there are too good, and the weights would
   favour whichever candidate memorises most.
2. Keep the single model: the gain is inside the noise and the stack runs more models.
3. The average gives the two weak candidates half the weight. An average helps when candidates are about
   equally good and err differently.

## Lab 3.1 · Newsvendor quantities

**Questions**

1. A product's critical ratio is 0.27. Order above or below the median?
2. Why is the weekly spread not seven times the daily spread?
3. In their backtest, the zero-shot forecaster's 80% bands held only 74% of the days. What does that do to these orders?

**Answers**

1. Below: a leftover costs more than a shortage, so the 0.27 quantile.
2. Independent days add variances, not spreads: the weekly sd is the square root of the sum of squares.
3. Bands too narrow make high quantiles too low: dry goods run short more often than planned.

## Lab 3.2 · Orders and trucks for one depot week

**Questions**

1. Why are trucks integer variables, not continuous ones?
2. Depot space binds. The capacity planner offers to rent 10 cubic metres for SAR 500 for the week. Accept?
3. Why does the programme cut dry goods rather than dairy when space is short?

**Answers**

1. Half a truck costs a whole trip; a continuous truck count would underprice small orders.
2. Compare SAR 500 with the saving the re-solve printed.
3. Cutting dry goods does two things at once: it frees depot space and lets supplier S1 fit one truck instead
   of two (SAR 2,400). Dairy already fits its two reefers, so cutting it saves space only.

## Lab 3.3 · Regret against error

**Questions**

1. Why is regret equal to realised cost in this lab, and when would it not be?
2. A forecaster has lower error but higher regret at one origin. Name one reason.
3. The head of supply planning asks which forecaster to adopt. What do you report besides the overall ranking?

**Answers**

1. With no capacity limit, the hindsight order equals the demand and costs nothing. Under the depot limit,
   the best plan in hindsight still leaves some demand unmet, so regret is smaller than cost.
2. Its errors fall where they cost most: too high on chilled dairy, where a leftover loses 60% of its cost,
   or too low on dry goods ordered at the 0.9 quantile.
3. The paired difference per week with its interval, and the regret by category: a decision should not
   rest on a gap the weeks cannot separate from noise.

## Lab 3.4 · Stress-test the plan

**Questions**

1. Two products each run short 10% of weeks. When is the chance both run short the same week far above 1%?
2. Why does a scale above 1 matter more for dry goods ordered at the 0.9 quantile than for dairy?
3. What do you add to the plan before the head of supply planning signs it?

**Answers**

1. When their demand shares a shock (the same week, the same weather, the same holiday): independence
   multiplies the probabilities; correlation does not.
2. A high quantile sits far in the tail, where a narrow band moves it most; a low quantile sits near the middle.
3. The shortage probability and fill rate per product under the measured error scale, and the chance that
   several products run short together.

## Lab 4.1 · Adversarial validation

**Questions**

1. The adversarial AUC is 0.95. Does that mean the late model will fail in the north?
2. Why are the folds grouped by customer?
3. Which of the three shifts can importance weighting correct?

**Answers**

1. Not by itself: it says the inputs differ. Whether the model fails is measured on northern outcomes (Lab 4.2).
2. Customers belong to one region; random folds would let the classifier recognise customers it has seen.
3. Covariate shift, where the link from features to outcome holds. Not concept shift.

## Lab 4.2 · Four schemes against deployed error

**Questions**

1. Which two schemes leaked, and how?
2. Region-held-out came closest on AUC. Why did it still miss the log loss?
3. What do you promise the northern region's operations manager before the north has outcomes?

**Answers**

1. Random and temporal: the same customers' orders were in training and test.
2. The old regions resemble each other; the north differs in its late rate and its distance effect, which no
   old region shows.
3. The region-held-out AUC as an upper estimate of ranking, no calibrated probabilities until northern outcomes
   are in, and a date to recalibrate.

## Lab 4.3 · Weighted conformal intervals

**Questions**

1. What assumption does split conformal need, and which Lab 4.1 result breaks it?
2. Why are the classifier's probabilities scored out of fold?
3. Coverage is back near 90% overall. What do you still tell the northern region's operations manager?

**Answers**

1. Calibration and new orders exchangeable; the adversarial AUC of 0.95 says they are not.
2. In-sample probabilities are overconfident near 0 and 1; their ratios explode into a few huge weights.
3. That the guarantee is overall, not per segment: institutional orders still fall outside more often, until
   northern outcomes recalibrate the intervals.

## Lab 4.4 · Licence, cost and residency

**Questions**

1. A candidate's weights are Apache-2.0. Is the adoption question settled?
2. Why is Google Colab treated as outside the Kingdom?
3. Which of the four checks blocked a candidate outright in this lab?

**Answers**

1. No: the data, its residency and the evidence of accuracy still decide.
2. The user does not choose where the machine runs, so the wholesaler cannot show the data stayed in the Kingdom.
3. The licence: TabPFN-2.6's outputs are for non-commercial use only.

