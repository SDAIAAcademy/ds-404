# %% [markdown]
# # Lab 2.2 · A model that respects distance
#
# Day 2 · Session 2 (Constraints that encode what you know) · 25 min.
#
# Every planner at a fictional food wholesaler (the case organisation) knows that a farther delivery is not safer, that a fuller truck is not faster and
# that an experienced driver is not slower. A boosted model does not know it. You sweep distance through a
# fitted model and count the orders whose risk falls as the trip gets longer, then forbid it with monotone
# constraints and measure what the constraint costs on grouped folds and what it does on the new northern
# region, where three orders in ten are farther than almost any order the model was trained on.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `data/orders.csv.gz` only.
#
# **Tasks**
# - [ ] 1 · Sweep distance and count the reversals (6')
# - [ ] 2 · Fit the monotone constraints (5')
# - [ ] 3 · Grouped folds: what the constraint cost (5')
# - [ ] 4 · The new region and the far orders (5')
# - [ ] 5 · Interaction constraints, and the rule to keep (4')
# - [ ] ✱ Stretch · Constrain the promised hours too and explain why the sign is not obvious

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
# ## 1 · Sweep distance and count the reversals (6')
#
# Train an unconstrained model on orders of the established regions. Then take 2,000 orders, add 10 km to each
# trip and predict again. A **reversal** is an order whose predicted risk went down.
#
# ✏️ **Exercise** · Complete `reversal_share`.

# %%
o = U.orders(U.OLD_REGIONS)
train = o.sample(U.pick(12000, 6000), random_state=U.SEED).reset_index(drop=True)
north = U.orders("northern")
X, y = U.xy(train)
COLS = list(X.columns)
TREES = U.pick(200, 120)
far_km = float(o.distance_km.quantile(0.99))
print(f"training orders {len(train):,}; distance median {train.distance_km.median():.0f} km, 99th percentile {far_km:.0f} km")
print(f"northern orders farther than that: {(north.distance_km > far_km).mean():.0%}")
free = U.fast_lgbm(n_estimators=TREES, learning_rate=0.05).fit(X, y)


def reversal_share(model, X: pd.DataFrame, col: str = "distance_km", step: float = 10, n: int = 2000) -> float:
    """Share of n sampled rows whose predicted probability falls when `col` increases by `step`."""
    # BEGIN SOLUTION
    Xs = X.sample(min(n, len(X)), random_state=1)
    p0 = model.predict_proba(Xs)[:, 1]
    p1 = model.predict_proba(Xs.assign(**{col: Xs[col] + step}))[:, 1]
    return float(np.mean(p1 < p0 - 1e-9))
    # END SOLUTION

# %%
def ref_reversal_share(model, X, col="distance_km", step=10, n=2000):
    Xs = X.sample(min(n, len(X)), random_state=1)
    p0 = model.predict_proba(Xs)[:, 1]
    p1 = model.predict_proba(Xs.assign(**{col: Xs[col] + step}))[:, 1]
    return float(np.mean(p1 < p0 - 1e-9))


try:
    rev_free = reversal_share(free, X)
except NotImplementedError:
    reversal_share = ref_reversal_share
    rev_free = reversal_share(free, X)
print(f"unconstrained: {rev_free:.0%} of orders look safer 10 km farther away")
U.check(rev_free > 0.05, "the unconstrained model reverses the direction for many orders")


def mean_curve(model, grid=(5, 10, 20, 30, 40, 60, 80, 120, 200), n: int = 1000) -> pd.Series:
    """Average predicted risk when every one of n orders is moved to each distance (a partial dependence)."""
    Xs = X.sample(n, random_state=2)
    return pd.Series({g: float(model.predict_proba(Xs.assign(distance_km=g))[:, 1].mean()) for g in grid})


curves = {"unconstrained": mean_curve(free)}
print(curves["unconstrained"].round(3).to_string())

# %% [markdown]
# **Look at.** Where does the average curve go down as distance goes up? The dips come from customers: a
# customer's distance never changes, so a bump at one distance is often one or two customers' habits.
#
# ## 2 · Fit the monotone constraints (5')
#
# LightGBM takes one number per column in `monotone_constraints`: +1 (risk may only rise with the column),
# -1 (may only fall) or 0 (free). The business view: distance +1, truck utilisation +1, lines +1, chilled share
# +1, driver tenure -1.
#
# ✏️ **Exercise** · Complete `constraint_vector`.

# %%
DIRECTIONS = {"distance_km": 1, "truck_util": 1, "lines": 1, "chilled_share": 1, "driver_tenure_m": -1}


def constraint_vector(columns: list, directions: dict) -> list:
    # BEGIN SOLUTION
    return [int(directions.get(c, 0)) for c in columns]
    # END SOLUTION

# %%
try:
    MONO = constraint_vector(COLS, DIRECTIONS)
except NotImplementedError:
    MONO = [int(DIRECTIONS.get(c, 0)) for c in COLS]
print(dict(zip(COLS, MONO)))
U.check(len(MONO) == len(COLS) and MONO[COLS.index("driver_tenure_m")] == -1, "one direction per column, tenure falling")
VARIANTS = {"unconstrained": {},
            "monotone": {"monotone_constraints": MONO, "monotone_constraints_method": "advanced"}}
mono = U.fast_lgbm(n_estimators=TREES, learning_rate=0.05, **VARIANTS["monotone"]).fit(X, y)
rev_mono = reversal_share(mono, X)
curves["monotone"] = mean_curve(mono)
print(f"monotone: {rev_mono:.1%} of orders look safer 10 km farther away")
U.check(rev_mono == 0, "the constrained model never lowers risk as distance grows")
ax = pd.DataFrame(curves).plot(marker="o", title="Average predicted late risk by distance")
ax.set_xlabel("distance, km"); ax.set_ylabel("predicted risk")
plt.show()

# %% [markdown]
# ## 3 · Grouped folds: what the constraint cost (5')
#
# A constraint removes shapes the model could have fitted, so it may cost accuracy on rows like the training
# rows. Measure it on five folds grouped by customer, as on Day 1: AUC and log loss.

# %%
FOLDS = U.grouped_folds(train.customer, 5)


def grouped_scores(params: dict) -> dict:
    a, l = [], []
    for tr, va in FOLDS:
        p = U.fast_lgbm(n_estimators=TREES, learning_rate=0.05, **params).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
        a.append(U.auc(y[va], p)); l.append(U.logloss(y[va], p))
    return {"grouped AUC": float(np.mean(a)), "grouped log loss": float(np.mean(l))}


t0 = time.perf_counter()
table = pd.DataFrame({v: grouped_scores(p) for v, p in VARIANTS.items()}).T
print(table.round(4).to_string(), f"\n({time.perf_counter() - t0:.0f} s)")

# %% [markdown]
# **Look at.** Did the constraint cost anything at all? A model that fits customers' bumps fits noise for a
# customer it has not seen, and grouped folds hold out whole customers.
#
# ## 4 · The new region and the far orders (5')
#
# The north has longer trips, new drivers and, as Day 4 shows, a distance that costs more there. Score both
# models on all northern orders and on the northern orders beyond the old 99th percentile of distance.

# %%
Xn, yn = U.xy(north)
far = (north.distance_km > far_km).to_numpy()
for v, m in (("unconstrained", free), ("monotone", mono)):
    p = m.predict_proba(Xn)[:, 1]
    table.loc[v, "north AUC"] = U.auc(yn, p)
    table.loc[v, "north log loss"] = U.logloss(yn, p)
    table.loc[v, "far north AUC"] = U.auc(yn[far], p[far])
    table.loc[v, "far north mean risk"] = float(p[far].mean())
observed_far = float(yn[far].mean())
print(table.round(4).to_string())
print(f"observed late rate of the far northern orders: {observed_far:.3f}")
U.check(table["far north mean risk"].max() < observed_far,
        "both models under-predict the far northern orders: a constraint fixes direction, not slope")

# %% [markdown]
# **Look at.** Beyond the last training distance every tree is flat: the constraint keeps the risk from
# falling, it cannot make it rise. The gap to the observed rate is Day 4's concept shift, not a constraint
# problem.
#
# ## 5 · Interaction constraints, and the rule to keep (4')
#
# `interaction_constraints` lists groups of columns that may meet inside one tree; columns in different groups
# never interact. Here the route columns stay together, the calendar and customer columns stay together, and
# the load columns stay together.

# %%
GROUPS = [["distance_km", "chilled_share", "driver_tenure_m", "truck_util"],
          ["segment", "ramadan", "pre_eid", "dow", "lines", "promised_hours"],
          ["cases", "weight_kg", "lines", "truck_util", "chilled_share"]]
VARIANTS["monotone + interactions"] = {**VARIANTS["monotone"],
                                       "interaction_constraints": [[COLS.index(c) for c in g] for g in GROUPS]}
both = U.fast_lgbm(n_estimators=TREES, learning_rate=0.05, **VARIANTS["monotone + interactions"]).fit(X, y)
row = grouped_scores(VARIANTS["monotone + interactions"])
p = both.predict_proba(Xn)[:, 1]
row.update({"north AUC": U.auc(yn, p), "north log loss": U.logloss(yn, p), "far north AUC": U.auc(yn[far], p[far]),
            "far north mean risk": float(p[far].mean())})
table.loc["monotone + interactions"] = pd.Series(row)
print(table.round(4).to_string())
RULE = ("Keep the monotone constraints: no order looks safer farther away, and grouped folds lost nothing. "
        "Add interaction groups only if they win on grouped folds and on the north. "
        "Neither fixes the north's steeper distance cost: that needs northern data.")
print(RULE)
U.save_reference("d2_2", {"n_train": len(train), "far_km": far_km, "north_far_share": float(far.mean()),
                          "observed_far": observed_far,
                          "reversal_free": rev_free, "reversal_mono": rev_mono,
                          "curves": {k: v.round(4).to_dict() for k, v in curves.items()},
                          "table": table.reset_index(names="variant").to_dict("records"), "rule": RULE})

# %% [markdown]
# ## ✱ Stretch · Constrain the promised hours too and explain why the sign is not obvious
#
# A longer promise gives more time (fewer late orders) but is offered to larger, harder orders. Try +1 and -1
# for `promised_hours` and compare the grouped scores. When the business cannot say the sign, leave it free.
#
# ## Checkpoint
#
# 1. The unconstrained model says 30% of orders would be safer 10 km farther away. Is that a finding about
#    deliveries?
# 2. Why can a constraint improve grouped cross-validation?
# 3. The constrained model still under-predicts the far northern orders. What would fix it?
#
# <details><summary>Answers</summary>
#
# 1. No: it is a finding about the model. The dips follow individual customers whose distance never changes.
# 2. It forbids shapes that only fit the training customers; grouped folds score customers the model never saw.
# 3. Northern labels: a model or a correction that learns the north's steeper cost of distance (Day 4).
#
# </details>
#
# **Carry forward.** The table and the curves are in `data/reference/d2_2.json`.
