# %% [markdown]
# # Lab 2.1 · Customer late rates, out of fold
#
# Day 2 · Session 1 (Many categories: target statistics without leakage) · 25 min.
#
# A fictional food wholesaler (the case organisation) has 1,500 customers in its established regions, and the customer is the strongest signal of a late
# delivery that no column describes. One-hot encoding would add 1,500 columns. A **target statistic** adds one:
# each customer's own late rate. Computed on all training rows, it leaks every row's own label. You build the
# naive version, then an out-of-fold version shrunk toward the overall rate, and score both on three sets:
# later orders of known customers, orders of new customers, and the new northern region.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `data/orders.csv.gz` only; `U.day2_split()` cuts it into the four sets.
#
# **Tasks**
# - [ ] 1 · Three test sets and the high-cardinality column (4')
# - [ ] 2 · The naive encoding and its cross-validation (5')
# - [ ] 3 · Out-of-fold encoding with shrinkage (7')
# - [ ] 4 · Known customers, new customers, the new region (5')
# - [ ] 5 · A routing rule for new customers (4')
# - [ ] ✱ Stretch · Vary the shrinkage weight m from 1 to 200 and plot the score on new customers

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
# ## 1 · Three test sets and the high-cardinality column (4')
#
# The model is trained on orders before 1 September 2025. After that date it meets three kinds of order:
# the same customers again, customers it never saw, and a region it never saw.

# %%
S = U.day2_split()
train = S["train"]
for name, d in S.items():
    print(f"{name:12s} {len(d):6,d} orders, {d.customer.nunique():5,d} customers, late rate {d.late.mean():.3f}")
per_cust = train.customer.value_counts()
print(f"\norders per customer in training: median {per_cust.median():.0f}; "
      f"{(per_cust <= 3).mean():.0%} of customers have 3 orders or fewer")
PRIOR = float(train.late.mean())
TREES = U.pick(200, 100)
MODEL = lambda: U.fast_lgbm(n_estimators=TREES, learning_rate=0.05, num_leaves=15)
X, y = U.xy(train)
FOLDS = U.random_folds(len(train), 5)       # random folds: the question is "a known customer orders again"
U.check(set(S["new_cust"].customer).isdisjoint(train.customer), "no new customer appears in training")

# %% [markdown]
# **Look at.** A customer with one order has a "late rate" of 0 or 1: their own label. The fewer orders a
# customer has, the more their rate is the answer rather than a description.
#
# ## 2 · The naive encoding and its cross-validation (5')
#
# The naive encoding computes every customer's late rate on **all** training rows, then cross-validates the
# model. Run it and read the score.

# %%
def naive_rates(df: pd.DataFrame) -> pd.Series:
    """Each customer's late rate on every row given, its own rows included."""
    return df.groupby("customer").late.mean()


def cv_auc_with(encoder) -> float:
    """Five-fold AUC; encoder(train_rows, valid_rows) returns the column for both, or None for no column."""
    s = []
    for tr, va in FOLDS:
        Xt, Xv = X.iloc[tr].copy(), X.iloc[va].copy()
        enc = encoder(train.iloc[tr], train.iloc[va])
        if enc is not None:
            Xt["cust_rate"], Xv["cust_rate"] = enc
        m = MODEL().fit(Xt, y[tr])
        s.append(U.auc(y[va], m.predict_proba(Xv)[:, 1]))
    return float(np.mean(s))


rates_all = naive_rates(train)                                       # computed once, on every row: the leak
naive_enc = lambda a, b: (a.customer.map(rates_all).to_numpy(), b.customer.map(rates_all).to_numpy())
t0 = time.perf_counter()
cv = {"no customer column": cv_auc_with(lambda a, b: None), "naive rate": cv_auc_with(naive_enc)}
print({k: round(v, 3) for k, v in cv.items()}, f"({time.perf_counter() - t0:.0f} s)")
U.check(cv["naive rate"] > cv["no customer column"] + 0.05, "the naive rate lifts the cross-validated AUC a lot")

# %% [markdown]
# **Look at.** The validation rows' own labels were inside the rates the model read. The score is a promise
# the model cannot keep on a new order.
#
# ## 3 · Out-of-fold encoding with shrinkage (7')
#
# Two repairs, together:
#
# - **Shrinkage.** A customer with *n* orders and *k* late gets `(k + m * prior) / (n + m)`: few orders stay
#   near the overall rate, many orders earn their own rate. `m` is a weight in orders (here 20).
# - **Out of fold.** A training row's rate is computed from the other folds only, so its own label is never
#   inside it. New rows (validation or test) get rates from all training rows. A customer never seen gets the
#   prior.
#
# ✏️ **Exercise** · Complete `shrunk_rates` and `oof_rates`.

# %%
def shrunk_rates(df: pd.DataFrame, m: float = 20, prior: float = PRIOR) -> pd.Series:
    """Each customer's late rate shrunk toward the prior: (late orders + m * prior) / (orders + m)."""
    # BEGIN SOLUTION
    g = df.groupby("customer").late.agg(["sum", "count"])
    return (g["sum"] + m * prior) / (g["count"] + m)
    # END SOLUTION


def oof_rates(df: pd.DataFrame, k: int = 5, m: float = 20, prior: float = PRIOR) -> np.ndarray:
    """For every row of df, the shrunk rate of its customer computed on the other k-1 folds of df."""
    # BEGIN SOLUTION
    out = np.full(len(df), prior)
    for a, b in U.random_folds(len(df), k, seed=7):
        r = shrunk_rates(df.iloc[a], m, prior)
        out[b] = df.iloc[b].customer.map(r).fillna(prior).to_numpy()
    return out
    # END SOLUTION

# %%
def ref_shrunk_rates(df, m=20, prior=PRIOR):
    g = df.groupby("customer").late.agg(["sum", "count"])
    return (g["sum"] + m * prior) / (g["count"] + m)


def ref_oof_rates(df, k=5, m=20, prior=PRIOR):
    out = np.full(len(df), prior)
    for a, b in U.random_folds(len(df), k, seed=7):
        r = ref_shrunk_rates(df.iloc[a], m, prior)
        out[b] = df.iloc[b].customer.map(r).fillna(prior).to_numpy()
    return out


try:
    shrunk_rates(train.head(50)); oof_rates(train.head(50))
except NotImplementedError:
    shrunk_rates, oof_rates = ref_shrunk_rates, ref_oof_rates
toy = pd.DataFrame({"customer": ["A"] * 4 + ["B"], "late": [1, 1, 0, 0, 1]})
U.check(np.isclose(shrunk_rates(toy, m=2, prior=0.2)["B"], (1 + 0.4) / 3), "one late order out of one is shrunk to 0.467")


def oof_enc(a, b):
    return oof_rates(a), b.customer.map(shrunk_rates(a)).fillna(PRIOR).to_numpy()


cv["out-of-fold, shrunk"] = cv_auc_with(oof_enc)
print({k: round(v, 3) for k, v in cv.items()})
U.check(cv["out-of-fold, shrunk"] < cv["naive rate"], "out of fold, the promise is smaller")

# %% [markdown]
# ## 4 · Known customers, new customers, the new region (5')
#
# Fit each version on all training rows and score the three sets. For the out-of-fold model the training
# column is `oof_rates(train)`; every new row gets `shrunk_rates(train)`, or the prior for a customer never seen.

# %%
def fit_version(version: str):
    Xt = X.copy()
    if version == "naive rate":
        Xt["cust_rate"], rates = train.customer.map(rates_all).to_numpy(), rates_all
    elif version == "out-of-fold, shrunk":
        Xt["cust_rate"], rates = oof_rates(train), shrunk_rates(train)
    else:
        rates = None
    return MODEL().fit(Xt, y), rates


def score_on(model, rates, d: pd.DataFrame) -> float:
    Xd, yd = U.xy(d)
    if rates is not None:
        Xd["cust_rate"] = d.customer.map(rates).fillna(PRIOR).to_numpy()
    return U.auc(yd, model.predict_proba(Xd)[:, 1])


FITTED = {v: fit_version(v) for v in cv}
table = pd.DataFrame({v: {"cross-validated": cv[v], **{s: score_on(m, r, S[s]) for s in ("later_known", "new_cust", "north")}}
                      for v, (m, r) in FITTED.items()}).T
print(table.round(3).to_string())
U.check(table.loc["naive rate", "later_known"] < table.loc["naive rate", "cross-validated"] - 0.03,
        "the naive rate promised more than it delivered on later orders")
U.check(table.loc["out-of-fold, shrunk", "later_known"] > table.loc["no customer column", "later_known"],
        "out of fold, the customer rate helps known customers")
U.check(table.loc["naive rate", "new_cust"] < table.loc["no customer column", "new_cust"],
        "on new customers the naive model falls below the model without the column")

# %% [markdown]
# **Look at.** Compare the cross-validated column with `later_known`, row by row: which version kept its promise?
# Then compare `new_cust` and `north` with the model that has no customer column at all.
#
# ## 5 · A routing rule for new customers (4')
#
# A new customer's rate is the prior for everyone: the model learned to lean on a column that now says
# nothing. Route instead: customers with at least `MIN_ORDERS` training orders go to the out-of-fold model,
# everyone else to the model without the column.
#
# ✏️ **Exercise** · Complete `route`: return a boolean array, True where the encoded model should answer.

# %%
MIN_ORDERS = 1


def route(d: pd.DataFrame, counts: pd.Series, min_orders: int = MIN_ORDERS) -> np.ndarray:
    # BEGIN SOLUTION
    return (d.customer.map(counts).fillna(0) >= min_orders).to_numpy()
    # END SOLUTION

# %%
try:
    route(S["new_cust"].head(5), per_cust)
except NotImplementedError:
    route = lambda d, counts, min_orders=MIN_ORDERS: (d.customer.map(counts).fillna(0) >= min_orders).to_numpy()
m_enc, r_enc = FITTED["out-of-fold, shrunk"]
m_none, _ = FITTED["no customer column"]
routed = {}
for s in ("later_known", "new_cust", "north"):
    d = S[s]
    Xd, yd = U.xy(d)
    p_none = m_none.predict_proba(Xd)[:, 1]
    Xe = Xd.copy(); Xe["cust_rate"] = d.customer.map(r_enc).fillna(PRIOR).to_numpy()
    p_enc = m_enc.predict_proba(Xe)[:, 1]
    use = route(d, per_cust)
    routed[s] = U.auc(yd, np.where(use, p_enc, p_none))
    use5 = route(d, per_cust, 5)
    print(f"{s:12s} routed to the encoded model: {use.mean():.0%}   AUC routed {routed[s]:.3f}   "
          f"(with at least 5 orders: {use5.mean():.0%}, AUC {U.auc(yd, np.where(use5, p_enc, p_none)):.3f})")
U.check(np.isclose(routed["new_cust"], table.loc["no customer column", "new_cust"]), "every new customer is routed to the model without the column")

U.save_reference("d2_1", {"n_train": len(train), "customers_train": int(train.customer.nunique()),
                          "orders_per_customer_median": float(per_cust.median()), "share_3_or_fewer": float((per_cust <= 3).mean()),
                          "prior": PRIOR, "table": table.reset_index(names="version").to_dict("records"), "routed": routed,
                          "late_rates": {k: float(d.late.mean()) for k, d in S.items()}})

# %% [markdown]
# **Look at.** Raising the bar to 5 orders sends thin customers away from the encoded model, and known customers
# lose: shrinkage has already pulled their rates toward the prior. Routing is for customers the model never saw.

# %% [markdown]
# ## ✱ Stretch · Vary the shrinkage weight m from 1 to 200 and plot the score on new customers
#
# Refit the out-of-fold model with m in (1, 5, 20, 50, 200) and plot AUC on `later_known` and `new_cust`
# against m. Where does more shrinkage stop helping known customers? scikit-learn's `TargetEncoder` does the same
# cross fitting inside `fit_transform`; read its note on why `fit(X, y).transform(X)` gives different values.
#
# ## Checkpoint
#
# 1. A customer has one order in training, and it was late. What does the naive encoding put in its row?
# 2. Why did the out-of-fold model score below the model without the column on new customers?
# 3. Is the out-of-fold cross-validated AUC an estimate for known customers or for new customers?
#
# <details><summary>Answers</summary>
#
# 1. 1.0: the row's own label. The model learns to copy the column, and cross-validation rewards it.
# 2. Every new customer gets the same prior, so the column carries nothing, and trees that split on it first
#    spend their capacity where it no longer helps.
# 3. For known customers: random folds put each customer on both sides. For new customers, use grouped folds
#    or the held-out customers, as on Day 1.
#
# </details>
#
# **Carry forward.** The table and the routing result are in `data/reference/d2_1.json`.
