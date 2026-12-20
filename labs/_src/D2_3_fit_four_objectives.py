# %% [markdown]
# # Lab 2.3 · Four objectives, one target
#
# Day 2 · Session 3 (The loss decides what is estimated) · 25 min.
#
# The delivery contract charges a penalty for every hour an order arrives after its promise, up to 48 hours an
# order. Four orders in five are on time, so the target, **hours late**, is mostly zeros with a long tail. The
# finance team needs next quarter's total penalty; the sales team wants to quote each customer a delay it will
# beat nine times in ten. You fit one boosted model with four objectives, score each with four rules, and match
# each model to the decision it serves.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `data/orders.csv.gz` only; `U.hours_late` builds the target.
#
# **Tasks**
# - [ ] 1 · Hours late: zeros and a long tail (4')
# - [ ] 2 · Four objectives on the same rows (6')
# - [ ] 3 · Each score rewards its own objective (6')
# - [ ] 4 · Totals for the budget, coverage for the promise (5')
# - [ ] 5 · Write which model serves which decision (4')
# - [ ] ✱ Stretch · Fit a Tweedie objective with power 1.5 and compare its total with the Poisson model's

# %%
import os, sys, subprocess, time
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/ds-404.git"
    if not Path("/content/ds-404").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/ds-404"], check=True)
    os.chdir("/content/ds-404/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("_tools").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import wholesale as U

plt = U.style()

# %% [markdown]
# ## 1 · Hours late: zeros and a long tail (4')
#
# Train on orders of the known customers, test on 300 customers the model never saw (the same held-out
# customers as Lab 2.1, all their orders). The penalty rate is synthetic: SAR 25 per late hour.

# %%
o = U.orders(U.OLD_REGIONS).assign(hours_late=lambda d: U.hours_late(d))
rng = np.random.default_rng(U.SEED)
held = set(rng.choice(np.sort(o.customer.unique()), 300, replace=False))
train = o[~o.customer.isin(held)].sample(U.pick(15000, 7000), random_state=U.SEED).reset_index(drop=True)
test = o[o.customer.isin(held)].reset_index(drop=True)
X, y = U.xy(train, "hours_late")
Xt, yt = U.xy(test, "hours_late")
SAR_PER_HOUR = 25
q = np.quantile(y, [0.5, 0.8, 0.9, 0.99])
print(f"training orders {len(train):,}: on time {np.mean(y == 0):.1%}; mean {y.mean():.2f} h; "
      f"median {q[0]:.1f}; 80th {q[1]:.1f}; 90th {q[2]:.1f}; 99th {q[3]:.1f}; capped at {U.HOURS_CAP}")
print(f"test orders {len(test):,} of {test.customer.nunique()} new customers; actual penalty "
      f"SAR {yt.sum() * SAR_PER_HOUR:,.0f}")
plt.hist(y[y > 0], bins=48); plt.title("Hours late, late orders only"); plt.xlabel("hours"); plt.show()

# %% [markdown]
# **Look at.** The median order is on time: a model of the median predicts zero for most orders. The mean is
# carried by the few orders that arrive a day late.
#
# ## 2 · Four objectives on the same rows (6')
#
# Same features, same trees, four objectives: squared error, absolute error, Poisson deviance (a log link:
# predictions are never negative) and the pinball loss at 0.9.

# %%
OBJECTIVES = {"squared": {"objective": "regression"},
              "absolute": {"objective": "regression_l1"},
              "poisson": {"objective": "poisson"},
              "quantile 0.9": {"objective": "quantile", "alpha": 0.9}}
TREES = U.pick(200, 120)
pred, pred_in, secs = {}, {}, {}
for name, params in OBJECTIVES.items():
    t0 = time.perf_counter()
    m = U.fast_lgbm_reg(n_estimators=TREES, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                        subsample=1.0, subsample_freq=0, colsample_bytree=1.0, **params).fit(X, y)
    pred[name], pred_in[name] = m.predict(Xt), m.predict(X)
    secs[name] = time.perf_counter() - t0
    print(f"{name:13s} fitted in {secs[name]:.1f} s; share of predictions below zero {np.mean(pred[name] < 0):.1%}")

# %% [markdown]
# ## 3 · Each score rewards its own objective (6')
#
# A scoring rule is **consistent** for a quantity when the forecast of that quantity scores best on average:
# squared error for the mean, absolute error for the median, Poisson deviance for the mean of a count-like
# target, the pinball loss at 0.9 for the 0.9 quantile.
#
# ✏️ **Exercise** · Complete `poisson_deviance` and `pinball`.

# %%
def poisson_deviance(y, mu) -> float:
    """Mean Poisson deviance: 2 * mean(y * log(y / mu) - (y - mu)), with y * log(y / mu) = 0 when y = 0."""
    # BEGIN SOLUTION
    y = np.asarray(y, float)
    mu = np.maximum(np.asarray(mu, float), 1e-6)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(np.mean(2 * (t - (y - mu))))
    # END SOLUTION


def pinball(y, qhat, tau: float = 0.9) -> float:
    """Mean pinball loss: tau * (y - q) when y is above q, (1 - tau) * (q - y) when it is below."""
    # BEGIN SOLUTION
    d = np.asarray(y, float) - np.asarray(qhat, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))
    # END SOLUTION

# %%
def ref_poisson_deviance(y, mu):
    y = np.asarray(y, float); mu = np.maximum(np.asarray(mu, float), 1e-6)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(np.mean(2 * (t - (y - mu))))


def ref_pinball(y, qhat, tau=0.9):
    d = np.asarray(y, float) - np.asarray(qhat, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


try:
    poisson_deviance([0, 2], [1, 1]); pinball([0, 2], [1, 1])
except NotImplementedError:
    poisson_deviance, pinball = ref_poisson_deviance, ref_pinball
U.check(np.isclose(pinball([10], [6], 0.9), 3.6) and np.isclose(pinball([2], [6], 0.9), 0.4), "pinball: 0.9 x 4 above, 0.1 x 4 below")
U.check(np.isclose(poisson_deviance([0, 2], [1, 2]), 1.0), "Poisson deviance of a zero predicted as 1 is 2, averaged with a perfect 2")
scores = pd.DataFrame({name: {"RMSE (mean)": float(np.sqrt(np.mean((yt - p) ** 2))),
                              "MAE (median)": float(np.mean(np.abs(yt - p))),
                              "Poisson deviance (mean)": poisson_deviance(yt, p),
                              "pinball 0.9 (0.9 quantile)": pinball(yt, p, 0.9)} for name, p in pred.items()}).T
print(scores.round(3).to_string())
best = scores.idxmin()
print("\nbest row per column:", best.to_dict())
U.check(best["MAE (median)"] == "absolute" and best["pinball 0.9 (0.9 quantile)"] == "quantile 0.9",
        "the median model wins on absolute error, the 0.9-quantile model on the pinball loss")
U.check(best["Poisson deviance (mean)"] in ("poisson", "squared"), "a model of the mean wins on Poisson deviance")

# %% [markdown]
# **Look at.** No row wins every column. "Which model is most accurate?" has no answer until you name the
# quantity, and the decision names it.
#
# ## 4 · Totals for the budget, coverage for the promise (5')
#
# The finance team adds up predictions: the total must match. The sales team quotes the 0.9 quantile: nine
# orders in ten must arrive within the quote.

# %%
use = pd.DataFrame({name: {"total, share of actual": float(p.sum() / yt.sum()),
                           "training total, share of actual": float(pred_in[name].sum() / y.sum()),
                           "penalty forecast, SAR": float(p.sum() * SAR_PER_HOUR),
                           "orders predicted on time (< 0.05 h)": float(np.mean(p < 0.05)),
                           "orders within the prediction": float(np.mean(yt <= p))} for name, p in pred.items()}).T
print(f"actual penalty on the test orders: SAR {yt.sum() * SAR_PER_HOUR:,.0f}")
print(use.round(3).to_string())
U.check(use.loc["absolute", "total, share of actual"] < 0.6, "the median model misses most of the total")
U.check(abs(use.loc["poisson", "training total, share of actual"] - 1) < 0.01, "on its training rows the Poisson model's total matches")
U.check(abs(use.loc["quantile 0.9", "orders within the prediction"] - 0.9) < 0.03, "the 0.9-quantile model is beaten by about nine orders in ten")

# %% [markdown]
# **Look at.** On its own training rows a Poisson model with a log link adds up to the observed total (the
# balance property of that pairing). On new customers it can still miss: they may simply be later than the
# customers it learned from. Compare the test total of the squared and Poisson models.
#
# ## 5 · Write which model serves which decision (4')
#
# ✏️ **Exercise** · Complete `choose`: for each decision, the name of the model in `pred` that serves it.

# %%
def choose() -> dict:
    """Decision -> the name of the model in `pred` that serves it."""
    # BEGIN SOLUTION
    return {"quarterly penalty budget (a total)": "poisson",
            "delay quoted to a customer, beaten 9 times in 10": "quantile 0.9",
            "the delay of a typical order, for a dashboard": "absolute"}
    # END SOLUTION

# %%
try:
    CHOICE = choose()
except NotImplementedError:
    CHOICE = {"quarterly penalty budget (a total)": "poisson",
              "delay quoted to a customer, beaten 9 times in 10": "quantile 0.9",
              "the delay of a typical order, for a dashboard": "absolute"}
for k, v in CHOICE.items():
    print(f"{k:50s} -> {v}")
U.check(CHOICE["quarterly penalty budget (a total)"] in ("poisson", "squared"), "the budget needs a model of the mean")
U.save_reference("d2_3", {"n_train": len(train), "n_test": len(test), "on_time_share": float(np.mean(y == 0)),
                          "mean": float(y.mean()), "quantiles": dict(zip(["q50", "q80", "q90", "q99"], q.tolist())),
                          "sar_per_hour": SAR_PER_HOUR, "actual_penalty": float(yt.sum() * SAR_PER_HOUR),
                          "negative_share": {k: float(np.mean(p < 0)) for k, p in pred.items()},
                          "scores": scores.reset_index(names="model").to_dict("records"),
                          "use": use.reset_index(names="model").to_dict("records"), "choice": CHOICE})

# %% [markdown]
# ## ✱ Stretch · Fit a Tweedie objective with power 1.5 and compare its total with the Poisson model's
#
# `{"objective": "tweedie", "tweedie_variance_power": 1.5}` treats the target as a mass at zero plus a positive
# amount. Compare its training total with the Poisson model's. The Poisson deviance with a log link keeps the
# training total, nearly in boosting; a Tweedie deviance need not. Read the LightGBM parameter page for what the power changes.
#
# ## Checkpoint
#
# 1. The median model predicts zero for most orders. Is it a bad model?
# 2. Why does the squared-error model sometimes predict negative hours, and the Poisson model never?
# 3. The sales team asks for "the expected delay" on each quote. What do you ask them first?
#
# <details><summary>Answers</summary>
#
# 1. No: most orders are on time, so zero is the best median. It is the wrong model for a total.
# 2. Squared error fits the hours directly; the Poisson objective fits the logarithm of the mean, so its
#    predictions are exponentials and stay above zero.
# 3. Whether they will promise it to the customer: a promise needs a quantile that the delay beats most of the
#    time, not the mean.
#
# </details>
#
# **Carry forward.** The scores and the choices are in `data/reference/d2_3.json`.
