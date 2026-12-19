# %% [markdown]
# # Lab 2.4 · A stack of four table models
#
# Day 2 · Session 4 (Stacking worth its cost) · 25 min.
#
# Four models predict late deliveries: the tuned boosted model of Day 1, a logistic regression, a
# nearest-neighbour vote and the pretrained tabular slot of Day 1. The pretrained slot's predictions are
# **supplied**, out of fold and on the test orders, so nothing downloads and the lab runs on a laptop CPU.
# For forecasts of similar quality, a simple average is hard to beat. Here you learn weights instead, on
# out-of-fold predictions, and test them on customers no model saw. The gain must beat its interval and pay
# for running four models.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `data/orders.csv.gz`; Lab 1.3's split of the established regions (`U.curve_split()`);
# `data/reference/stack_pretrained.csv.gz` (the pretrained slot's predictions, written by the course's run with
# the stand-in; `stack_pretrained.json` says who answered and how long it took).
#
# **Tasks**
# - [ ] 1 · Four candidates, one set of folds (6')
# - [ ] 2 · Out-of-fold predictions (5')
# - [ ] 3 · Weights on the judged loss (5')
# - [ ] 4 · Best single, average and stack on new customers (4')
# - [ ] 5 · The gain, its interval and its run time (5')
# - [ ] ✱ Stretch · Drop the weakest candidate and refit the weights; in Colab, recompute the pretrained column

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
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import wholesale as U

plt = U.style()

# %% [markdown]
# ## 1 · Four candidates, one set of folds (6')
#
# Every candidate is scored on the **same** five folds, grouped by customer. The boosted model uses Day 1's best
# configuration. The pretrained slot's supplied predictions were made on these same folds; the cell checks that
# its orders are your orders.

# %%
pool, test = U.curve_split()
train = pool.sample(8000, random_state=U.SEED).reset_index(drop=True)      # the rows the supplied predictions used
X, y = U.xy(train)
Xt, yt = U.xy(test)
NUM = [c for c in X.columns if c != "segment"]


def prep():
    return ColumnTransformer([("n", StandardScaler(), NUM), ("c", OneHotEncoder(handle_unknown="ignore"), ["segment"])])


CANDIDATES = {
    "boosted (Day 1)": lambda: U.fast_lgbm(num_leaves=7, learning_rate=0.021, n_estimators=400, colsample_bytree=0.6),
    "logistic": lambda: make_pipeline(prep(), LogisticRegression(C=1.0, max_iter=2000)),
    "nearest neighbours": lambda: make_pipeline(prep(), KNeighborsClassifier(n_neighbors=75, weights="distance")),
}
NAMES = list(CANDIDATES) + ["pretrained slot"]
FOLDS = U.grouped_folds(train.customer, 5)
sup = pd.read_csv("data/reference/stack_pretrained.csv.gz")
sup_info = U.reference("stack_pretrained")
pre_oof = sup[sup.set == "oof"].set_index("order").p.reindex(train.order)
pre_test = sup[sup.set == "test"].set_index("order").p.reindex(test.order)
print(f"training orders {len(train):,} of {train.customer.nunique():,} customers; test orders {len(test):,} of "
      f"{test.customer.nunique():,} other customers")
print("pretrained slot supplied by:", sup_info["model"])
U.check(set(train.customer).isdisjoint(test.customer), "no test customer is in training")
U.check(pre_oof.notna().all() and pre_test.notna().all(), "the supplied predictions cover every training and test order")

# %% [markdown]
# ## 2 · Out-of-fold predictions (5')
#
# For each candidate: fit on four folds, predict the fifth, five times. Every training row then has a
# prediction from a model that never saw it. Then refit on all training rows and predict the test orders.
# The pretrained column is filled from the supplied file, with its supplied run time.
#
# ✏️ **Exercise** · Complete `oof_predictions`.

# %%
def oof_predictions(make, X: pd.DataFrame, y: np.ndarray, folds) -> np.ndarray:
    """One out-of-fold probability per row of X."""
    # BEGIN SOLUTION
    p = np.zeros(len(X))
    for tr, va in folds:
        p[va] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    return p
    # END SOLUTION

# %%
def ref_oof_predictions(make, X, y, folds):
    p = np.zeros(len(X))
    for tr, va in folds:
        p[va] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    return p


try:
    oof_predictions(CANDIDATES["logistic"], X.head(200), y[:200], U.random_folds(200, 2))
except NotImplementedError:
    oof_predictions = ref_oof_predictions
OOF = np.zeros((len(train), len(NAMES)))
TEST = np.zeros((len(test), len(NAMES)))
secs = {}
for j, n in enumerate(NAMES[:-1]):
    t0 = time.perf_counter()
    OOF[:, j] = oof_predictions(CANDIDATES[n], X, y, FOLDS)
    TEST[:, j] = CANDIDATES[n]().fit(X, y).predict_proba(Xt)[:, 1]
    secs[n] = time.perf_counter() - t0
OOF[:, -1], TEST[:, -1] = pre_oof.to_numpy(), pre_test.to_numpy()
secs["pretrained slot"] = sup_info["seconds_oof"] + sup_info["seconds_refit"]
single = pd.DataFrame({"out-of-fold log loss": [U.logloss(y, OOF[:, j]) for j in range(len(NAMES))],
                       "out-of-fold AUC": [U.auc(y, OOF[:, j]) for j in range(len(NAMES))],
                       "seconds (5 folds + refit)": [secs[n] for n in NAMES]}, index=NAMES)
print(single.round(4).to_string())
print("\ncorrelation of the out-of-fold predictions:\n", pd.DataFrame(np.corrcoef(OOF.T), NAMES, NAMES).round(2).to_string())

# %% [markdown]
# **Look at.** Two candidates that are 0.9 correlated add little to each other. A weak candidate can still
# earn a weight if it errs where the others do not.
#
# ## 3 · Weights on the judged loss (5')
#
# The stacker is a logistic regression on the **logits** of the four out-of-fold probabilities: an intercept
# and one weight per candidate, fitted on log loss, the loss the memo of a fictional food wholesaler (the case organisation) judges probabilities by. The weights
# are kept non-negative: a negative weight bets against a model, and such bets rarely survive new data.
#
# ✏️ **Exercise** · Complete `stack_fit`: return `[intercept, w1, w2, w3, w4]` minimising the log loss of
# `stack_predict(v, P)` on `y`, with every weight at least zero (L-BFGS-B takes `bounds`).

# %%
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stack_predict(v: np.ndarray, P: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(v[0] + logit(P) @ v[1:])))


def stack_fit(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Intercept and non-negative weights minimising the log loss of stack_predict(v, P)."""
    # BEGIN SOLUTION
    k = P.shape[1]
    r = minimize(lambda v: U.logloss(y, stack_predict(v, P)), np.r_[0.0, np.full(k, 1 / k)],
                 method="L-BFGS-B", bounds=[(None, None)] + [(0, None)] * k)
    return r.x
    # END SOLUTION

# %%
def ref_stack_fit(P, y):
    k = P.shape[1]
    r = minimize(lambda v: U.logloss(y, stack_predict(v, P)), np.r_[0.0, np.full(k, 1 / k)],
                 method="L-BFGS-B", bounds=[(None, None)] + [(0, None)] * k)
    return r.x


try:
    V = stack_fit(OOF, y)
except NotImplementedError:
    stack_fit = ref_stack_fit
    V = stack_fit(OOF, y)
W = V[1:]
print(f"intercept {V[0]:+.3f}")
print(pd.Series(W, NAMES).round(3).to_string())
U.check((W >= 0).all() and len(V) == len(NAMES) + 1, "an intercept and one non-negative weight per candidate")
U.check(U.logloss(y, stack_predict(V, OOF)) <= single["out-of-fold log loss"].min() + 1e-6,
        "on the rows it was fitted on, the stack is never worse than the best candidate")

# %% [markdown]
# ## 4 · Best single, average and stack on new customers (4')
#
# The best single model is chosen on the out-of-fold scores, as the weights were: neither may look at the
# test customers.

# %%
best = single["out-of-fold log loss"].idxmin()
P = {"best single: " + best: TEST[:, NAMES.index(best)], "simple average": TEST.mean(axis=1), "stack": stack_predict(V, TEST)}
result = pd.DataFrame({k: {"test log loss": U.logloss(yt, p), "test AUC": U.auc(yt, p)} for k, p in P.items()}).T
print(result.round(4).to_string())

# %% [markdown]
# ## 5 · The gain, its interval and its run time (5')
#
# Orders of one customer are not independent, so the bootstrap resamples **customers**.
#
# ✏️ **Exercise** · Return the mean difference in log loss per order, stack minus best single (negative means
# the stack is better), with a customer bootstrap interval (`U.customer_bootstrap`).

# %%
def stack_gain(p_stack, p_best, y, customers):
    # BEGIN SOLUTION
    d = U.row_logloss(y, p_stack) - U.row_logloss(y, p_best)
    return U.customer_bootstrap(d, customers)
    # END SOLUTION

# %%
try:
    g = stack_gain(P["stack"], P["best single: " + best], yt, test.customer)
except NotImplementedError:
    g = U.customer_bootstrap(U.row_logloss(yt, P["stack"]) - U.row_logloss(yt, P["best single: " + best]), test.customer)
ga = U.customer_bootstrap(U.row_logloss(yt, P["simple average"]) - U.row_logloss(yt, P["best single: " + best]), test.customer)
run_single, run_stack = secs[best], sum(secs[n] for n, w in zip(NAMES, W) if w > 0.01)
print(f"stack minus best single: {g[0]:+.4f} log loss per order, 95% interval {g[1]:+.4f} to {g[2]:+.4f}")
print(f"average minus best single: {ga[0]:+.4f}, 95% interval {ga[1]:+.4f} to {ga[2]:+.4f}")
print(f"run time: best single {run_single:.0f} s; the stack's members with weight above 1% {run_stack:.0f} s")
verdict = ("the stack is worth running" if g[2] < 0 else
           "the stack is worse: keep the single model" if g[1] > 0 else
           "the gain is inside the noise: keep the single model")
print("verdict:", verdict)
U.check(g[1] <= g[0] <= g[2], "the gain sits inside its interval")
U.save_reference("d2_4", {"answered_by": sup_info["model"], "n_train": len(train), "n_test": len(test),
                          "single": single.reset_index(names="model").to_dict("records"),
                          "intercept": V[0], "weights": dict(zip(NAMES, W)), "best": best,
                          "result": result.reset_index(names="method").to_dict("records"),
                          "gain": g, "average_gain": ga, "seconds_single": run_single, "seconds_stack": run_stack,
                          "verdict": verdict})

# %% [markdown]
# ## ✱ Stretch · Drop the weakest candidate and refit the weights; in Colab, recompute the pretrained column
#
# Remove the candidate with the smallest weight, refit `stack_fit` on the other three and score again. Then
# try a stack fitted on the test customers' own predictions and see how much better it looks: that is the leak
# the out-of-fold rule prevents. In a Colab runtime where Lab 1.2 installed `tabicl`, `U.tabular_model()` returns
# the real pretrained model: recompute its out-of-fold column with `oof_predictions` and compare the weights.
#
# ## Checkpoint
#
# 1. Why are the weights fitted on out-of-fold predictions and not on predictions of the refitted models?
# 2. The stack's test log loss is 0.0010 lower, with an interval from -0.0021 to +0.0002. What do you recommend?
# 3. Why is the simple average worse than the best single model here, when it is hard to beat for models of similar quality?
#
# <details><summary>Answers</summary>
#
# 1. A refitted model has seen every training row, so its predictions there are too good, and the weights would
#    favour whichever candidate memorises most.
# 2. Keep the single model: the gain is inside the noise and the stack runs more models.
# 3. The average gives the two weak candidates half the weight. An average helps when candidates are about
#    equally good and err differently.
#
# </details>
#
# **Carry forward.** The weights and the gain are in `data/reference/d2_4.json`.
