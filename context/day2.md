---
course: "Advanced Modelling for Structured Data"
code: "DS-404"
version: "2027.1.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-404/slides/day2.html"
---

# Advanced Modelling for Structured Data

## Day 2: Forecasting with pretrained models

Zero-shot forecasts on 400 series, by group, with holidays and stacking

#### [day2#title] Forecasting with pretrained models

*SDAIA Academy · Advanced Modelling for Structured Data*

Day 2: Zero-shot forecasts on 400 series, by group, with holidays and stacking

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-404

#### [day2#agenda] Forecasting with pretrained models

*Today*

- **Session 1 · Zero-shot against a benchmark floor**: A zero-shot forecaster is one more method in the same rolling-origin backtest, scored on the same windows
- **Session 2 · Where zero-shot loses**: An average over 400 series hides the groups where a benchmark wins
- **Session 3 · Holidays that move**: Ramadan comes about eleven days earlier each Gregorian year, so a yearly lag misses it and a covariate finds it
- **Session 4 · Ensembles worth their cost**: A stack learned on earlier windows must beat the best single model on later windows by more than its interval

#### [day2#review-day1] What would change the data scientist's verdict?

*Review of Day 1*

**Question:** Yesterday the learning curves of the tuned baseline and the pretrained model overlapped at every size, with paired intervals around zero. Which new evidence would justify writing "the pretrained model wins below 1,000 orders"?

- A. A vendor table with 35 wins out of 36
- B. A higher mean AUC at 500 orders in one more run
- C. More repeats at 500 and 1,000 orders whose paired interval stays above zero
- D. Rerunning the curves with random K-fold instead of held-out customers

#### [day2#recap-backtest] A forecaster counts only if it beats the floor in a rolling-origin backtest

*Recap from DS-304, not retaught*

1. **Origin** cut the history at a date
2. **Forecast** 28 days ahead from what was known
3. **Score** against what happened
4. **Roll** to the next origin

> DS-304 built the floor, the smoothing and ARIMA models, Hijri regressors and the simple average. Today they are **supplied**: six origins, 400 series, three benchmarks.

### Session 1: Zero-shot against a benchmark floor

#### [day2#s1] Zero-shot against a benchmark floor

*Session 1*

- Run a zero-shot forecaster on 400 series at four origins
- Score scaled point error and quantile loss on the same windows as supplied benchmarks
- Report each method against the seasonal naive floor

#### [day2#zero-shot-is-one-more-method] A zero-shot forecaster needs no training on your series, but it is scored like any other method

*What changes with a pretrained forecaster*

- **Input**: each series' history up to the origin. No product, no depot, no features unless you pass covariates.
- **Output**: quantiles for the next 28 days.
- **No fit** on Bustan's data, so no tuning budget, and nothing to retrain each month.
- **Same windows** as the benchmarks, or the comparison means nothing.

- **Chronos-2.** A pretrained model for univariate, multivariate and covariate-informed forecasting, trained on synthetic data. Weights under Apache-2.0.

#### [day2#scaled-scores] Divide every error by the series' own scale, or the staples decide alone

*Two numbers per series and origin*

| Score | What it measures | Read |
| --- | --- | --- |
| **MASE** | mean absolute error of the median, divided by the in-sample error of last week's copy | below 1 beats the naive in-sample |
| **Scaled quantile loss** | pinball loss over the 0.1, 0.5 and 0.9 quantiles, same scale | rewards sharp bands that still hold |
| **80% coverage** | share of days inside the 0.1 to 0.9 band | should be near 80% |

#### [day2#pinball-loss] The pinball loss charges a quantile forecast unequally for being low and being high

*The loss behind every quantile*

```python
# file: bustan.pinball
def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)

# tau = 0.9: a forecast 10 below costs 9,
# a forecast 10 above costs 1
```

- **Tomorrow's decision.** The same asymmetry is the newsvendor's: when a shortage costs nine times a leftover, order the 0.9 quantile. Day 3 starts here.

#### [day2#zero-shot-beats-floor] The zero-shot forecaster beats the floor and smoothing, not the tuned LightGBM

*Lab 2.1, the course run (stand-in), four origins, 1,504 series-origins*

| Method | MASE | Scaled quantile loss | Loss against the floor | 80% coverage |
| --- | --- | --- | --- | --- |
| Seasonal naive (floor) | 1.141 | 0.811 | 1.000 | 75% |
| Smoothing | 0.973 | 0.676 | 0.833 | 71% |
| Zero-shot (stand-in) | 0.883 | 0.610 | 0.751 | 74% |
| LightGBM, tuned | 0.722 | 0.491 | 0.605 | 81% |

#### [day2#same-windows] Same origins, same horizon, same series, same scale

*What makes the comparison fair*

- **Fair.** The zero-shot model is run at the four origins of the supplied backtests and scored with the same function.
- **Unfair.** A vendor's accuracy on its benchmark, set beside Bustan's backtest. Different series, different windows, different scale.

> **Check it in code.** Lab 2.1 asserts that your scores match the helper's before printing a table.

#### [day2#checkpoint-1] Is the zero-shot forecaster useful here?

*Checkpoint*

**Question:** The zero-shot forecaster scores 0.75 of the floor's quantile loss; the tuned LightGBM scores 0.61. The head of supply planning asks whether the pretrained model is worth keeping. What is the best answer today?

- A. Not as a replacement; test where it wins and what it adds to an ensemble first
- B. No: it loses to LightGBM, so it has no use
- C. Yes: it needs no training, so it should replace LightGBM
- D. Yes: it beats the floor, which is all a forecaster must do

#### [day2#lab-2-1] Zero-shot against the supplied backtests

Lab 2.1 · 25 min

Score zero-shot forecasts for 400 series against supplied benchmark backtests: the same four origins and 28-day horizon, scaled error, quantile loss and 80% coverage against a seasonal naive, a smoothing model and a tuned LightGBM.

[D2_1_score_zero_shot.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_1_score_zero_shot.ipynb)

- [ ] Who answers, and the supplied backtests (3 min)
- [ ] Zero-shot at four origins (7 min)
- [ ] Scaled error and quantile loss (8 min)
- [ ] Against the floor (4 min)
- [ ] Coverage of the 80% band (3 min)
- [ ] ✱ Stretch: Shorten the context to 120 days and score again

### Session 2: Where zero-shot loses

#### [day2#s2] Where zero-shot loses

*Session 2*

- Classify series as smooth, intermittent or short from their own history
- Compare methods by series group, point and quantile
- Turn a group table into a routing rule

#### [day2#averages-hide-groups] An average over 400 series hides the groups where a method fails

*Why one number is not enough*

- **Regular.** 160 series: staples and dairy, sold most days.
- **Intermittent.** 100 series: specialty imports and catering items, many zero days.
- **Ramadan items.** 80 series: dates and juices, from the product master.
- **Short.** 60 series: products launched in the last six months.

#### [day2#classify-from-history] Two numbers describe a demand pattern: how often it sells, and how much the sizes vary

*Classifying from the series itself*

- **ADI**: average days between non-zero days over the last year.
- **CV squared**: variability of the non-zero sizes.
- In the lab: **short** under 180 days of history; **intermittent** when ADI is 1.32 or more; the rest regular.

- **A class has a date.** A product launched in December is short in October and regular by May. Classify at the origin you forecast from.

#### [day2#scores-by-group] The tuned LightGBM wins every group; the zero-shot gap is smallest on intermittent items

*Lab 2.2, the course run (stand-in), scaled quantile loss*

| Group | Seasonal naive | Smoothing | Zero-shot | LightGBM | Zero-shot gap |
| --- | --- | --- | --- | --- | --- |
| Intermittent | 0.792 | 0.662 | 0.501 | 0.469 | +0.032 |
| Regular | 0.715 | 0.559 | 0.551 | 0.440 | +0.112 |
| Short | 0.958 | 0.848 | 0.839 | 0.653 | +0.186 |
| Ramadan items | 0.962 | 0.851 | 0.760 | 0.549 | +0.211 |

The gap is the paired difference, zero-shot minus LightGBM; every interval excludes zero. Against smoothing, the zero-shot model ties on short series.

#### [day2#short-series-borrow] A short series borrows strength from other series, or it has nothing to learn from

*Recap from DS-304, applied*

- **Global model.** The LightGBM learns from all 400 series at once, so a new product starts with its category's pattern.
- **Zero-shot, one series.** Sees only the product's own few weeks; the stand-in falls back to its last eight weeks.
- **In context, many series.** Models that read a group of related series together can borrow without training.

#### [day2#routing-rule] Choose the method per group on earlier windows, then score it on later ones

*From a group table to a rule*

| Group | Chosen on 2025-10-05 and 2025-11-16 | Why |
| --- | --- | --- |
| Regular, intermittent, Ramadan items | LightGBM, tuned | lowest loss on the earlier windows |
| Short | zero-shot | no short series existed then: a method that needs no history |

> **A rule picked on the scored windows scores itself.** It will look better than it will be next quarter.

#### [day2#checkpoint-2] What do you do with this group?

*Checkpoint*

**Question:** For 60 short series the zero-shot forecaster and smoothing differ by -0.009 in scaled quantile loss, with a 95% interval from -0.064 to +0.050. Both trail LightGBM by about 0.19. What do you recommend for new products?

- A. Switch new products to the zero-shot model, which scored lower
- B. Keep smoothing because the two are proven equal
- C. Treat short series as unforecastable and order by hand
- D. Use the tuned LightGBM, which wins the group, and retest the pretrained model later

#### [day2#lab-2-2] Where the benchmark wins

Lab 2.2 · 25 min

Find the series groups, such as intermittent items, where the benchmark wins: classify by zero share and variability, compare methods per group and write a routing rule.

[D2_2_find_series_groups.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_2_find_series_groups.ipynb)

- [ ] Classify the series (7 min)
- [ ] Scores by group (7 min)
- [ ] Where does the benchmark win? (6 min)
- [ ] A routing rule (5 min)
- [ ] ✱ Stretch: Score the routed forecast as a fifth method

### Session 3: Holidays that move

#### [day2#s3] Holidays that move

*Session 3*

- Show why a yearly lag must respect both the week and the Hijri year
- Supply Ramadan and Eid as known future covariates
- Measure error in holiday weeks separately from ordinary weeks

#### [day2#two-cycles] Demand follows the week and the Hijri year at once, and they do not line up

*Why holidays break yearly lags*

- **364 days.** 52 weeks: same weekday, but Ramadan has moved about eleven days.
- **354 days.** One Hijri year: right Ramadan day, wrong weekday.
- **357 days.** 51 weeks: same weekday, within three days of the Hijri date.

Ramadan 1446 began on 1 March 2025; Ramadan 1447 on 18 February 2026 (Umm al-Qura).

#### [day2#three-lags-result] From pre-Ramadan to Eid al-Fitr, the 51-week lag beats both yearly lags

*Lab 2.3, the course run*

| Item | Value |
| --- | --- |
| Lag 354 days | 0.615 |
| Lag 364 days | 0.574 |
| Lag 357 days | 0.487 |

Mean absolute error relative to the window's mean, 80 Ramadan items, 4 February to 23 March 2026.

#### [day2#known-future-covariates] The calendar is a known future covariate; next week's sales are not

*What may go into a forecast*

| Input | Known at the origin? | Use |
| --- | --- | --- |
| Pre-Ramadan, Ramadan, pre-Eid, Eid days | yes, published in advance | future covariate |
| A planned promotion | yes, if decided before the origin | future covariate |
| Temperature | only as a forecast | with care: pass the forecast, not the actual |
| Next week's sales of a related product | no | leakage |

#### [day2#covariates-in-code] The covariates for the past and for the next 28 days go in the same call

*Passing the calendar*

```python
# file: bustan.zero_shot (Colab path)
pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
pred = pipe.predict_df(
    context_df,              # id, timestamp, target, ramadan, pre_eid, ...
    future_df=future_df,     # id, timestamp, ramadan, pre_eid, ... (next 28 days)
    prediction_length=28,
    quantile_levels=[0.1, 0.5, 0.9],
    id_column="id", timestamp_column="timestamp", target="target")
```

#### [day2#holiday-split] Covariates cut the zero-shot holiday-day loss by 10% and did not hurt ordinary days

*Lab 2.3, the course run (stand-in), scaled quantile loss*

| Method | Holiday days | Ordinary days |
| --- | --- | --- |
| Smoothing | 0.808 | 0.608 |
| Zero-shot | 0.744 | 0.517 |
| Zero-shot + covariates | 0.666 | 0.482 |
| LightGBM, tuned (had the calendar) | 0.471 | 0.473 |

On the 80 Ramadan items alone: 0.997 without covariates, 0.727 with them.

#### [day2#checkpoint-3] Which lag for a Ramadan item?

*Checkpoint*

**Question:** A planner forecasts dates (the fruit) for next Ramadan by copying last year. Bustan's demand is low on Fridays. Which single lag gives the smallest error over Ramadan and Eid?

- A. 364 days, one Gregorian year in whole weeks
- B. 357 days, 51 whole weeks
- C. 354 days, one Hijri year
- D. 365 days, one calendar year

#### [day2#lab-2-3] Ramadan and Eid as covariates

Lab 2.3 · 25 min

Add Ramadan and Eid covariates and measure holiday-week error: the 364-, 357- and 354-day lags, future covariates for the zero-shot model, and error split by holiday and ordinary weeks.

[D2_3_add_ramadan_eid.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_3_add_ramadan_eid.ipynb)

- [ ] Three lags: 364, 357 and 354 days (5 min)
- [ ] Build the future covariates (6 min)
- [ ] Zero-shot with covariates (6 min)
- [ ] Holiday weeks against ordinary weeks (8 min)
- [ ] ✱ Stretch: Drop the pre-Eid flag and see which weeks suffer

### Session 4: Ensembles worth their cost

#### [day2#s4] Ensembles worth their cost

*Session 4*

- Build a stacking set from rolling-origin forecasts without leakage
- Fit non-negative stacking weights and test them on later windows
- Report the improvement over the best single model with a bootstrap interval

#### [day2#recap-simple-average] The simple average is hard to beat; learned weights must earn their extra risk

*Recap from DS-304, then one step further*

- **Simple average.** No weights to estimate, so nothing to overfit. Works when the members are comparably good.
- **Stacking.** Weights learned from earlier forecasts. Wins when the members differ in quality, if the weights are estimated honestly.

#### [day2#rolling-origin-stacking] Weights for an origin come only from windows that ended before it

*How the weights are learned*

| Scored origin | Weights fitted on |
| --- | --- |
| 2026-01-04 | 2025-10-05, 2025-11-16 |
| 2026-02-15 | the three before it |
| 2026-03-15 | the four before it |
| 2026-05-10 | the five before it |

> **The rolling-origin forecasts are the out-of-fold predictions of time series.** Each was made without its own answers.

#### [day2#fit-the-judged-loss] Fit the weights on the loss you will be judged on

*Lab 2.4, the course run (stand-in)*

| Fitted on | LightGBM | Smoothing | Zero-shot + covariates | Floor |
| --- | --- | --- | --- | --- |
| Scaled quantile loss | 0.81 to 0.95 | 0 | 0.05 to 0.19 | 0 |
| Least squares on medians | 0.58 to 0.61 | 0.18 to 0.39 | 0 to 0.24 | 0 |

Ranges over the four scored origins. Least squares chases the large Ramadan spikes and gives smoothing weight it does not deserve on quantile loss.

#### [day2#stack-gain-interval] The stack's gain is real and tiny: 0.4%, for running four models

*Lab 2.4, the course run (stand-in), against the best single model*

| Item | Value |
| --- | --- |
| Stack, judged loss | +0.4% (+0.0012 to +0.0028) |
| Least-squares stack | -7.5% (-0.041 to -0.033) |
| Simple average | -18% (-0.094 to -0.083) |

Gain in scaled quantile loss over the best single model (always the tuned LightGBM), bootstrap over series.

#### [day2#ensemble-cost-line] An ensemble is adopted when its gain beats its running cost

*The decision*

- **Gain.** With an interval, against the best single model chosen fairly.
- **Cost.** Every member fitted, run and monitored every cycle; one more licence to check.
- **Decision.** Here: keep LightGBM alone, and keep the zero-shot model on watch for holiday windows.

#### [day2#checkpoint-4] Was the stack fitted honestly?

*Checkpoint*

**Question:** An analyst fits stacking weights on all six origins and reports that the stack beats the best single model on origins three to six. What is wrong?

- A. Four members are too many for six origins
- B. The weights were fitted on quantile loss
- C. The weights saw the windows they are scored on
- D. The best single model was the tuned LightGBM

#### [day2#lab-2-4] Stacking on rolling-origin windows

Lab 2.4 · 25 min

Stack forecasters on rolling-origin windows and test the improvement against its interval: four fitted candidates, weights learned on earlier origins, a series bootstrap for the gain over the best single model.

[D2_4_stack_forecasters_rolling.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ds-404/blob/main/labs/D2_4_stack_forecasters_rolling.ipynb)

- [ ] The four candidates and the windows (4 min)
- [ ] Weights from earlier windows only (8 min)
- [ ] Best single, average and stack on later windows (6 min)
- [ ] The gain and its interval (7 min)
- [ ] ✱ Stretch: Learn one weight set per series group

#### [day2#wrap-up] Score a pretrained forecaster like any other method, by group and by holiday

*Day 2 · Three things to keep*

- **Same windows.** The supplied backtest's origins, horizon and scale.
- **Groups and holidays.** Averages hide where a method fails; the calendar is a covariate.
- **Ensembles pay or go.** Weights from earlier windows, on the judged loss, with an interval.

#### [day2#next] From forecast to order

*Tomorrow · Day 3*

Newsvendor quantities, an order and truck programme for one depot week, forecasters ranked by regret, and the plan under simulated demand.

- Revisit the pre-work on newsvendor logic and linear programmes.
- Run the setup check's small optimisation once more: it proves the solver works.
