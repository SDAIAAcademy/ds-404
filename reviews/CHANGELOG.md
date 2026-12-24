# Changes

## 2027.5.1 (2026-12-24)

No slide, lab, data, outcome or question changed.

- The audience line now opens with "Practitioners", the word the Academy uses for people who do, or are training to do, the hands-on work of a field. It said "Specialists". Who the course is for has not changed.

## 2027.5.0 (2026-12-22)

Source: SDAIA's official texts, read on 22 December 2026. No outcome, data, figure, decision or answer key changed.

- Corrected: safeguards and a transfer risk assessment are not needed for every transfer of personal data outside the Kingdom. A transfer needs a listed purpose, the minimum data and an adequate level of protection. Without adequate protection it is possible only in the exempted cases of the transfer regulation, with safeguards and a risk assessment. The assessment is also needed when sensitive data is sent continuously or on a large scale.
- Clarified: the exempted cases lift the conditions on protection and minimum data, not the listed purpose, so the lab's answer and `q-residency-01` now say that the purpose is needed on both routes. The right option also names the risk assessment.
- Where: day 4 slide `residency` and its notes, Lab 4.4 (its rules, its answer and its supplied reference), the right option and explanation of `q-residency-01`, and the README's summary of the rules.
- The lab's result is the same: the orders may not go to the hosted options, because the wholesaler has shown neither adequate protection nor an exempted case.

## 2027.4.0 (2026-12-20)

The course promises only what it has. No topic, data, outcome or answer changes.

- Removed: the supervised check, which had no paper in the course. Its 20% of the marks goes to the other two parts in proportion: the capstone rubric is now 75% (was 60%) and the defence before two assessors 25% (was 20%). The points inside the rubric are unchanged.
- Changed: passing is 70% overall and at least 60% on the capstone rubric. The second floor, 60% on the supervised check, goes with the check. AI stays off for the Day 1 baseline (Lab 1.1).
- Changed: the pre-work stays (three topics to revise, the setup check and the entry quiz of four practice questions). The README and the setup check now say that the quiz is a self-check with no marks, and no longer promise three hours, because the course supplies only the notebook and the questions.

## 2027.3.1 (2026-12-20)

- Corrected: day 2's `interaction-groups` and Lab 2.2 said that an interaction constraint acts on a whole tree; it acts on a branch, and one tree can hold columns of several groups.
- Corrected: day 1 notes on pretraining data. Chronos-2 was trained on real and synthetic series, and the default TabPFN-2.5 classifier was trained further on real data. The slide `training-rows-as-context` now says "mostly on synthetic tables".
- Corrected: day 3 notes. The week of Eid al-Adha in `two-rankings` is 25 to 31 May (it said 24 to 30 May); the three-reefer demonstration in `checkpoint-2` needs `gapRel=0.0`.
- Corrected: day 4 notes. Lab 4.2 makes fifteen fits (they said fourteen); the transfer regulation asks for a risk assessment in the cases of its Article 7 (notes of `residency` and Lab 4.4), not before every transfer.
- Corrected: lab text. Lab 2.3's stretch on which loss keeps the training total, Lab 3.3's last remark (a case of dairy, not a SAR), Lab 4.4's reference to Days 1 and 3, and a comment in `labs/wholesale.py`.
- Corrected: the wrong option "466" of `q-prework-newsvendor-01` is now 464, the 0.9 quantile that its feedback names.
- Changed: day 1 `checkpoint-2`, day 3 `checkpoint-4`, day 4 `checkpoint-4` and `q-prework-coverage-01` are reworded so that only the key can be defended. Day 4's checkpoints 2, 3 and 4 are shorter, so that an answered checkpoint fits its slide.
- Answer keys, outcomes, slide ids, measured numbers and lab results are unchanged.

## 2027.3.0 (2026-12-20)

- Changed: pacing of every day. Answers, results and rules now appear step by step after the question they answer; terms are defined once, where they are first needed, and listed under `terms` in `course.json`. New day 1 slides `course-map` and `course-assumes` (a short refresher). Slide ids, answer keys, outcomes, measured numbers and lab code are unchanged.
- Changed: day 3's `median-costs-more` now says that the newsvendor order saves a third of the expected cost; it said that the median order costs a third more (it costs 49% more: SAR 10,592 against 7,127).
- Changed: day 3's worked order shows the week's spread as 55.97 cases (it was rounded to 56.0, which does not give 526.6); the day 4 notes say that the predicted late rate in the north was about 13 points too low (they said 12; 43.6% against 31.0%).
- Changed: text of Labs 2.4 and 4.3 and of the capstone README no longer refers to other courses.

## 2027.2.0 (2026-12-14)

- Changed: day 2 is now "Stronger tabular models, built honestly", with four new sessions and labs on the late-delivery orders: "Many categories: target statistics without leakage" (Lab 2.1, `D2_1_encode_customer_out_of_fold`), "Constraints that encode what you know" (Lab 2.2, `D2_2_constrain_monotone_distance`), "The loss decides what is estimated" (Lab 2.3, `D2_3_fit_four_objectives`) and "Stacking worth its cost" (Lab 2.4, `D2_4_stack_four_table_models`). Every lab is scored in grouped folds, on 300 held-out customers and on the northern region, and runs on a laptop processor with no download.
- Removed: the forecasting day, now taught in DS-304: the old day 2 slides, labs `D2_1_score_zero_shot`, `D2_2_find_series_groups`, `D2_3_add_ramadan_eid` and `D2_4_stack_forecasters_rolling` with their solutions, and practice questions `q-scaled-error-01`, `q-same-windows-01`, `q-intermittent-01`, `q-future-covariate-01` and `q-stack-leak-01`.
- Changed: outcomes LO2 (target statistics, constraints and the choice of loss) and LO3 (stacking table models out of fold); the tool group "Baselines, encoders and ensembling"; a new source group "Stronger table models".
- Added: `labs/data/reference/stack_pretrained.csv.gz` and `.json`, the pretrained slot's supplied out-of-fold and test predictions for Lab 2.4, written by `labs/_tools/make_reference.py`; helpers `day2_split`, `customer_bootstrap`, `fast_lgbm` and `hours_late` in the helper module (now `labs/wholesale.py`).
- Changed: day 1 session 1 is now "A fair baseline under a stated budget": grouped against random folds and tuning are one recall slide of AE-201 (`recall-validation-tuning`), with a new checkpoint; day 1 session 2 recalls AE-201's challenger comparison in one line.
- Changed: day 3 starts with a recall slide of DS-304 (`recall-supplied-forecasts`): the quantile forecasts are supplied, with their backtest error and coverage. New slides `worked-order-p001`, `programme-in-words`, `regret-one-week` and `shortage-and-fill`, and one line on how regret differs from a Bayesian decision table (DS-401). Labs 3.1, 3.3 and 3.4 no longer refer to day 2.
- Changed: day 4's split conformal slide is a recall of DS-305. New slides `reading-adversarial-auc`, `region-held-out-folds`, `ranking-vs-calibration`, `weights-worked-example`, `marginal-coverage` and `memo-line`. Lab 4.4 reads its evidence from days 1 and 3.
- Changed: acronyms spelled out once a day and long sentences split; the case summary and the day 1 case slide describe depots by region, not by city.
- Changed: the case organisation is described instead of named (a fictional food wholesaler), and places carry coded labels: depots D1 to D6 in Cities C1 to C6, with series ids such as `P001-D5`. The data was regenerated with the same seed; every number is unchanged. The helper module is now `labs/wholesale.py`, and its environment variables are `WHOLESALE_QUICK`, `WHOLESALE_WRITE_REF` and `WHOLESALE_PRETRAINED`.
- Added: 21 practice questions in exam style, one or more for each of the 16 sessions, including two with two answers; four questions re-pointed to the new slides and options lengthened on others so that the key is not usually the longest.
- Review (2026-12-15): `lgbm()` and `lgbm_reg()` default to one thread (`n_jobs=1`), like the Day 2 labs: on busy
  machines several threads were far slower, never faster; every lab result is unchanged. The Day 2 recall of DS-301
  names the Poisson family only (DS-301 does not teach Tweedie).
