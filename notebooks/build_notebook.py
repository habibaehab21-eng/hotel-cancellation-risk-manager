"""Builds notebooks/Hotel_Cancellation_Risk.ipynb from the cells below.
Run from the project root:  python notebooks/build_notebook.py
Then execute it:            jupyter nbconvert --to notebook --execute --inplace notebooks/Hotel_Cancellation_Risk.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Hotel Cancellation Risk Manager

**Goal:** predict, at booking time, the probability that a hotel reservation will be cancelled, explain the
prediction, and turn it into actions (who to contact, revenue at risk, safe overbooking).

This notebook walks through all eight project sections. Heavy work lives in `src/` so the notebook, the training
script and the Streamlit app share one implementation:

| File | Role |
|---|---|
| `src/features.py` | cleaning, feature engineering, input schema and validation |
| `src/train.py` | full pipeline incl. hyperparameter search (~25 min) |
| `src/explain.py` | SHAP, one-hot columns merged back to original features |
| `streamlit_app.py` | the application |

Everything below runs in about two minutes. Only the hyperparameter search is loaded from `reports/metrics.json`
instead of being re-run.
""")
code("""
import os, sys, json, warnings
from pathlib import Path
if Path.cwd().name == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import Markdown, display
from src.features import *
from src.features import MONTHS
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 40)
""")

# ---------------- 01
md("""
## 01 Problem definition and data understanding

| | |
|---|---|
| **Problem** | ~37% of bookings are cancelled. Empty rooms are lost revenue; blind overbooking angers guests. |
| **Users** | Revenue managers (overbooking, pricing) and reservation agents (who to remind, who to ask for a deposit). |
| **Why ML** | Risk depends on interactions (lead time x price x channel x season) that hand-written rules miss. |
| **Task** | Binary classification. Target `is_canceled` (1 = cancelled or no-show). |
| **Output** | Calibrated probability, risk band, recommended action, explanation. |
| **Success criteria** | On future months: ROC-AUC >= 0.80 without leaky fields, PR-AUC well above the dummy, ECE < 0.05. |

**Dataset.** *Hotel Booking Demand*, Antonio, Almeida & Nunes, *Data in Brief* 22 (2019). Real bookings of a resort
hotel and a city hotel in Portugal with arrivals from July 2015 to August 2017, extracted from the hotels' property
management systems and anonymised by the authors. Licence CC BY 4.0; distributed on Kaggle. **Limitations:** two
hotels in one country, pre-COVID, and some fields are filled in at check-in (see the leakage audit).
""")
code("""
raw = load_raw()
print("shape:", raw.shape)
raw.sample(5, random_state=0).T
""")
code("""
info = pd.DataFrame({"dtype": raw.dtypes.astype(str), "unique": raw.nunique(), "missing": raw.isna().sum()})
info
""")
code("raw.describe().T.round(2)")
code("""
ax = raw[TARGET].value_counts(normalize=True).rename({0: "kept", 1: "cancelled"}).plot.bar(rot=0)
ax.set_title("Target balance"); ax.set_ylabel("share"); plt.show()
raw[TARGET].value_counts()
""")
md("""
The classes are **63 / 37**: imbalanced but not severely, so accuracy alone would be misleading but resampling is
probably unnecessary (tested in section 04).

**IDs and personal data.** There are no names, emails or card numbers. `agent` and `company` are IDs of
intermediaries, kept as categories (agent) or reduced to a flag (company, 94% missing).

**Leakage audit.** A model may only use what the hotel knows at booking time:
""")
code("""
leak = pd.Series(LEAKY).to_frame("why it is removed")
leak["cancel rate evidence"] = [
    "", "", "",
    f"{raw.loc[raw.required_car_parking_spaces > 0, TARGET].mean():.0%} cancel when parking > 0",
    f"mean changes: kept {raw.loc[raw[TARGET]==0,'booking_changes'].mean():.2f} vs cancelled {raw.loc[raw[TARGET]==1,'booking_changes'].mean():.2f}",
    f"PRT {raw.loc[raw.country=='PRT', TARGET].mean():.0%} vs others {raw.loc[raw.country!='PRT', TARGET].mean():.0%}",
]
leak
""")

# ---------------- 02
md("""
## 02 Data cleaning

All rules are in `src.features.clean()`, so the same logic is reused by training. Decisions:

| Issue | Decision | Why |
|---|---|---|
| `children` 4 missing | fill 0 | the booking has adults; 0 kids is the safe reading |
| `agent` missing | category `none` | NULL means booked without an agent: informative, not missing |
| `company` 94% missing | flag `has_company` | too sparse as an ID, the presence itself is useful |
| `meal = Undefined` | relabel to `SC` | the data dictionary says both mean "no meal package" |
| 0 guests | drop | impossible booking |
| ADR < 0 or > 1000 | drop | one negative price, one 5,400 typo |
| exact duplicates | **keep** | no booking ID: identical rows are most likely rooms of one group booking |
""")
code("""
df, log = clean(raw)
before = raw[["children", "agent", "company", "country"]].isna().sum().rename("missing before")
after = df[["children", "agent", "has_company"]].isna().sum().rename("missing after")
display(pd.concat([before, after], axis=1))
pd.Series(log, name="cleaning log").to_frame()
""")
code("""
num_cols = ["lead_time", "adr", "stays_in_week_nights", "stays_in_weekend_nights",
            "days_in_waiting_list", "previous_cancellations"]
rows = []
for c in num_cols:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    z = (df[c] - df[c].mean()) / df[c].std()
    rows.append({"feature": c, "IQR outliers": int(((df[c] < q1 - 1.5*iqr) | (df[c] > q3 + 1.5*iqr)).sum()),
                 "|z| > 3": int((z.abs() > 3).sum()), "skew": df[c].skew(), "kurtosis": df[c].kurt()})
pd.DataFrame(rows).set_index("feature").round(2)
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x=raw.adr, ax=ax[0]); ax[0].set_title("ADR before cleaning (5,400 typo)")
sns.boxplot(x=df.adr, ax=ax[1]); ax[1].set_title("ADR after removing impossible values")
plt.show()
""")
md("""
**Outlier decision.** After removing impossible values the remaining outliers are kept: year-ahead tour-operator
bookings and long stays are real business. Tree models do not care about scale; for logistic regression we add
`log_lead_time` and standard scaling.
""")

# ---------------- 03
md("## 03 Exploratory data analysis\n\n### 03.A Univariate")
code("""
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, c in zip(axes.flat, num_cols):
    sns.histplot(df[c], bins=50, kde=True, ax=ax); ax.set_title(f"{c}  (skew {df[c].skew():.1f})")
plt.tight_layout(); plt.show()
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, c in zip(axes, ["lead_time", "adr", "stays_in_week_nights"]):
    sns.boxplot(data=df, x="hotel", y=c, ax=ax)
plt.tight_layout(); plt.show()
""")
code("""
fig, axes = plt.subplots(2, 2, figsize=(15, 8))
for ax, c in zip(axes.flat, ["market_segment", "deposit_type", "customer_type", "meal"]):
    sns.countplot(data=df, y=c, order=df[c].value_counts().index, ax=ax)
plt.tight_layout(); plt.show()
""")
md("""
All numeric features are right-skewed with long tails (lead time skew ~1.3, ADR ~1.0). City Hotel charges more,
Resort Hotel has longer stays. Online travel agents dominate the bookings.

### 03.B Bivariate
""")
code("""
fe = add_features(df)
corr_cols = ["lead_time", "adr", "total_nights", "total_guests", "previous_cancellations",
             "previous_bookings_not_canceled", "days_in_waiting_list", "total_of_special_requests",
             "is_repeated_guest", "adr_per_guest", TARGET]
plt.figure(figsize=(10, 8))
sns.heatmap(fe[corr_cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Spearman correlation (robust to skew)"); plt.show()
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
s = fe.sample(5000, random_state=0)
sns.scatterplot(data=s, x="lead_time", y="adr", hue=TARGET, alpha=.4, s=12, ax=ax[0])
ax[0].set_title("Lead time vs price, coloured by outcome")
fe["lead_bucket"] = pd.cut(fe.lead_time, [-1, 7, 30, 90, 180, 365, 800],
                           labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"])
sns.barplot(data=fe, x="lead_bucket", y=TARGET, ax=ax[1]); ax[1].set_ylabel("cancellation rate")
ax[1].set_title("Cancellation rate by lead time"); plt.show()
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
fe["adr_bucket"] = pd.qcut(fe.adr, 8)
sns.barplot(data=fe, x="adr_bucket", y=TARGET, hue="hotel", ax=ax[0]); ax[0].tick_params(axis="x", rotation=45)
fe.groupby(["arrival_date_month", "hotel"])[TARGET].mean().unstack().loc[MONTHS].plot(marker="o", ax=ax[1])
ax[1].set_ylabel("cancellation rate"); plt.tight_layout(); plt.show()
""")
code("""
for c in ["deposit_type", "market_segment", "customer_type"]:
    display(fe.groupby(c)[TARGET].agg(cancel_rate="mean", bookings="size").sort_values("cancel_rate", ascending=False).round(3))
""")
md("### 03.C Multivariate and quality checks")
code("""
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif_cols = ["lead_time", "adr", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
            "total_of_special_requests", "previous_cancellations", "days_in_waiting_list", "total_nights"]
Xv = fe[vif_cols].astype(float); Xv = (Xv - Xv.mean()) / Xv.std()
pd.Series([variance_inflation_factor(Xv.values, i) for i in range(len(vif_cols))], index=vif_cols, name="VIF").round(2)
""")
md("""
`total_nights` is the exact sum of weekend + week nights, hence the infinite VIF. Trees are unaffected; the
logistic regression is L2-regularised, which absorbs the collinearity.
""")
code("""
pd.Series({
    "0-night stays": (fe.total_nights == 0).sum(),
    "children without adults": ((fe.adults == 0) & (fe.children > 0)).sum(),
    "repeat guest with 0 previous stays": ((fe.is_repeated_guest == 1) & (fe.previous_bookings_not_canceled == 0)).sum(),
    "Non Refund deposit AND cancelled": ((fe.deposit_type == "Non Refund") & (fe[TARGET] == 1)).sum(),
}, name="rows").to_frame()
""")
code("""
rare = {c: {"levels": fe[c].nunique(), "levels < 50 rows": int((fe[c].value_counts() < 50).sum())}
        for c in ["agent", "market_segment", "reserved_room_type", "distribution_channel"]}
pd.DataFrame(rare).T
""")
code("""
m = fe.set_index("arrival_date").resample("MS")[TARGET].agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(m.index, m["mean"], marker="o", color="C3"); ax.set_ylabel("cancellation rate")
ax2 = ax.twinx(); ax2.bar(m.index, m["size"], width=20, alpha=.2); ax2.set_ylabel("bookings")
ax.set_title("Cancellation rate drifts over time"); plt.show()
""")
md("""
### 03.D Findings

1. **Lead time is the strongest numeric signal**: ~10% of last-week bookings cancel vs ~68% of bookings made a year
   ahead. Led to `log_lead_time`.
2. **Non-refundable deposits cancel 99% of the time** (vs 28% with no deposit). This is a known quirk of this dataset
   (tour-operator blocks booked as Non Refund and released later). The field is known at booking time so it stays,
   but the app warns about it.
3. **Engagement lowers risk**: guests with a special request cancel 22% vs 48%; repeat guests 15% vs 38%.
   Led to `prev_cancel_rate`.
4. **Price and season interact**: higher ADR and spring/summer arrivals cancel more, mostly at the City Hotel.
   Led to `adr_per_guest`, `est_revenue` and a cyclical month encoding.
5. **The data drifts over time**, so a random split would be optimistic. We split by arrival date.
6. **Leakage is easy**: parking > 0 never cancels, PRT country is over-represented among cancellations. Both are
   recorded at check-in and are removed.
7. **Rare categories** (agents with < 50 bookings) are pooled into an `infrequent` bucket so the model cannot
   memorise them.
""")

# ---------------- 04
md("""
## 04 Preprocessing

* **X** = the 23 booking-time inputs in `RAW_INPUTS`; **y** = `is_canceled`.
* **Time-aware split**: train on 2015-2016 arrivals, validate on Jan-Apr 2017, test once on May-Aug 2017.
* Scaling and one-hot encoding sit **inside** the sklearn `Pipeline`, so they are fitted on training folds only.
* Feature engineering is a `FunctionTransformer` in the same pipeline: the saved model takes raw inputs, so the app
  cannot drift from training.
""")
code("""
from src.modeling import make_pipeline, scores, ece, psi, VAL_START, TEST_START
df = df.sort_values("arrival_date").reset_index(drop=True)
train = df[df.arrival_date < VAL_START]
val = df[(df.arrival_date >= VAL_START) & (df.arrival_date < TEST_START)]
test = df[df.arrival_date >= TEST_START]
schema = build_schema(train)
Xtr, Xva, Xte = (coerce(d, schema) for d in (train, val, test))
ytr, yva, yte = (d[TARGET].values for d in (train, val, test))
pd.DataFrame({"from": [d.arrival_date.min().date() for d in (train, val, test)],
              "to": [d.arrival_date.max().date() for d in (train, val, test)],
              "rows": [len(d) for d in (train, val, test)],
              "cancel rate": [y.mean() for y in (ytr, yva, yte)]}, index=["train", "validation", "test"]).round(3)
""")
code("""
new = pd.DataFrame({"feature": ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL, "status": "created"})
removed = pd.DataFrame({"feature": list(LEAKY) + list(DROPPED_OTHER), "status": "removed"})
pd.concat([new, removed]).set_index("feature")
""")
md("**With vs without engineered features, and the leakage proof** (validation set):")
code("""
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
rows = {}
for name, mk in [("LogReg", lambda: LogisticRegression(max_iter=3000)),
                 ("LightGBM", lambda: LGBMClassifier(random_state=42, verbose=-1))]:
    for label, num, cat in [("raw only", list(NUMERIC_INPUTS), CATEGORICAL_INPUTS), ("raw + engineered", None, None)]:
        p = make_pipeline(mk(), num, cat).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
        rows[f"{name} | {label}"] = scores(yva, p)
pd.DataFrame(rows).T[["roc_auc", "pr_auc", "f1", "brier"]].round(4)
""")
code("""
Xtr_l, Xva_l = train.copy(), val.copy()
for d in (Xtr_l, Xva_l):
    for c in ["country", "assigned_room_type", "agent", "has_company"]:
        d[c] = d[c].astype(str)
rows = {}
for label, n_extra, c_extra in [("honest", [], []), ("+ country", [], ["country"]),
                                ("+ all check-in fields", ["required_car_parking_spaces", "booking_changes"],
                                 ["country", "assigned_room_type"])]:
    p = make_pipeline(LGBMClassifier(random_state=42, verbose=-1),
                      list(NUMERIC_INPUTS) + ENGINEERED_NUMERIC + n_extra,
                      CATEGORICAL_INPUTS + ENGINEERED_CATEGORICAL + c_extra).fit(Xtr_l, ytr).predict_proba(Xva_l)[:, 1]
    rows[label] = scores(yva, p)
pd.DataFrame(rows).T[["roc_auc", "pr_auc", "f1"]].round(4)
""")
md("""
Engineered features add a small but consistent gain for both models, so they are kept. The leaky fields would add
~0.05 AUC that would disappear in production: we ship the honest model.

**Class imbalance.** In `src/train.py`, `class_weight="balanced"` gave the same AUC but a worse Brier score
(distorted probabilities), so we do not reweight and tune the decision threshold instead.
""")

# ---------------- 05
md("""
## 05 Build and train models

| Model | Why it was chosen |
|---|---|
| Logistic Regression | linear, fast, coefficients are interpretable; a strong transparent baseline |
| Random Forest | bagging of deep trees: captures interactions, robust, low variance |
| LightGBM | gradient boosting: corrects errors sequentially; usually the strongest on tabular data |
| Dummy (prior) | the floor every model must beat |

All four share the same pipeline and features. CV is `TimeSeriesSplit(4)` on the time-ordered training set
(forward chaining, never trains on the future).
""")
code("""
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
base = {"Dummy": DummyClassifier(), "LogisticRegression": LogisticRegression(max_iter=3000),
        "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
        "LightGBM": LGBMClassifier(random_state=42, verbose=-1)}
rows, fitted = {}, {}
for name, model in base.items():
    pipe = make_pipeline(model)
    cv = cross_val_score(pipe, Xtr, ytr, cv=TimeSeriesSplit(4), scoring="roc_auc")
    t = time.time(); pipe.fit(Xtr, ytr); fit_s = time.time() - t
    fitted[name] = pipe
    rows[name] = {"cv_auc": cv.mean(), "cv_std": cv.std(), **scores(yva, pipe.predict_proba(Xva)[:, 1]), "fit_s": fit_s}
pd.DataFrame(rows).T[["cv_auc", "cv_std", "roc_auc", "pr_auc", "f1", "brier", "fit_s"]].round(4)
""")
md("""
**Hyperparameter tuning** (`RandomizedSearchCV`, same forward-chaining CV, training data only) is in
`src/train.py` and takes ~20 minutes, so its saved results are loaded here:

* Logistic Regression: regularisation strength, class weight (15 draws)
* Random Forest: n_estimators, max_depth, min_samples_leaf, max_features (10 draws)
* LightGBM: n_estimators, learning_rate, num_leaves, min_child_samples, subsample, colsample_bytree, reg_lambda (30 draws)
""")
code("""
metrics = json.loads(Path("reports/metrics.json").read_text())
display(pd.DataFrame(metrics["tuning"]).T.round(4))
print("Selected:", metrics["selected_model"])
""")
md("""
Tuning improved the CV score on 2015-16 for every model, but on the more recent 2017 validation period the
**default LightGBM** still had the best PR-AUC. We select by the most recent evidence, so the default LightGBM is
the candidate. PR-AUC is the selection metric because the business acts on the positive (cancel) class.
""")

# ---------------- 06
md("## 06 Evaluation, error analysis and reliability\n\n### Calibration\nRaw model scores are not probabilities. We fit isotonic regression on the validation period (the model itself is frozen).")
code("""
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
best = fitted["LightGBM"]
cal = CalibratedClassifierCV(FrozenEstimator(best), method="isotonic").fit(Xva, yva)
p_raw, p_te, p_va = best.predict_proba(Xte)[:, 1], cal.predict_proba(Xte)[:, 1], cal.predict_proba(Xva)[:, 1]
fig, ax = plt.subplots(figsize=(6, 6))
for p, lab in [(p_raw, "raw"), (p_te, "calibrated")]:
    fx, fy = calibration_curve(yte, p, n_bins=10)
    ax.plot(fy, fx, marker="o", label=f"{lab}  ECE={ece(yte, p):.3f}")
ax.plot([0, 1], [0, 1], "k--"); ax.set(xlabel="predicted", ylabel="observed", title="Reliability diagram (test)")
ax.legend(); plt.show()
""")
md("### Decision threshold\nA missed cancellation costs ~100 EUR (empty room), an unnecessary reminder or discount ~20 EUR. With calibrated probabilities the optimal rule is: act when p >= FP / (FP + FN).")
code("""
from sklearn.metrics import f1_score
grid = np.linspace(.05, .95, 91)
cost = [((p_va < t) & (yva == 1)).sum() * 100 + ((p_va >= t) & (yva == 0)).sum() * 20 for t in grid]
f1s = [f1_score(yva, p_va >= t) for t in grid]
thr_cost, thr_f1 = grid[np.argmin(cost)], grid[np.argmax(f1s)]
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(grid, cost); ax[0].axvline(thr_cost, ls="--", c="r"); ax[0].set_title(f"Expected cost, best {thr_cost:.2f} (theory 0.17)")
ax[1].plot(grid, f1s); ax[1].axvline(thr_f1, ls="--", c="r"); ax[1].set_title(f"F1, best {thr_f1:.2f}")
plt.show()
""")
md("### Final test (May-Aug 2017, used once)")
code("""
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay, confusion_matrix
final = {"LightGBM + calibration @F1 threshold": scores(yte, p_te, thr_f1),
         "Dummy": scores(yte, fitted["Dummy"].predict_proba(Xte)[:, 1])}
for n in ["LogisticRegression", "RandomForest", "LightGBM"]:
    final[f"{n} raw @0.5"] = scores(yte, fitted[n].predict_proba(Xte)[:, 1])
display(pd.DataFrame(final).T.round(4))
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ConfusionMatrixDisplay(confusion_matrix(yte, p_te >= thr_f1), display_labels=["kept", "cancelled"]).plot(ax=ax[0], colorbar=False)
for n in ["LogisticRegression", "RandomForest", "LightGBM"]:
    RocCurveDisplay.from_predictions(yte, fitted[n].predict_proba(Xte)[:, 1], name=n, ax=ax[1])
    PrecisionRecallDisplay.from_predictions(yte, fitted[n].predict_proba(Xte)[:, 1], name=n, ax=ax[2])
plt.tight_layout(); plt.show()
""")
md("### Error analysis")
code("""
from sklearn.metrics import roc_auc_score, recall_score, precision_score
res = test.assign(p=p_te, pred=(p_te >= thr_f1).astype(int))
res["error"] = np.select([(res.pred == 1) & (res[TARGET] == 0), (res.pred == 0) & (res[TARGET] == 1)], ["FP", "FN"], "ok")
seg = []
for col in ["hotel", "market_segment", "deposit_type", "customer_type"]:
    for lvl, g in res.groupby(col):
        if len(g) >= 100 and g[TARGET].nunique() == 2:
            seg.append({"segment": f"{col}={lvl}", "n": len(g), "cancel rate": g[TARGET].mean(), "predicted": g.p.mean(),
                        "auc": roc_auc_score(g[TARGET], g.p), "recall": recall_score(g[TARGET], g.pred)})
pd.DataFrame(seg).set_index("segment").round(3)
""")
code("""
fn, fp = res[res.error == "FN"], res[res.error == "FP"]
print(f"FN (missed cancellations): {len(fn)}, median lead {fn.lead_time.median():.0f} days, "
      f"{(fn.total_of_special_requests > 0).mean():.0%} with special requests")
print(f"FP (false alarms):         {len(fp)}, median lead {fp.lead_time.median():.0f} days, "
      f"{(fp.market_segment == 'Online TA').mean():.0%} Online TA")
res[res.error != "ok"].assign(conf=lambda d: (d.p - .5).abs()).nlargest(8, "conf")[
    ["error", "p", "lead_time", "adr", "deposit_type", "market_segment", "total_of_special_requests"]]
""")
code("""
monthly = res.groupby(res.arrival_date.dt.to_period("M")).apply(
    lambda g: pd.Series({"auc": roc_auc_score(g[TARGET], g.p), "actual": g[TARGET].mean(), "predicted": g.p.mean()}),
    include_groups=False)
display(monthly.round(3))
pd.Series({c: psi(train[c], test[c]) for c in ["lead_time", "adr", "total_of_special_requests", "stays_in_week_nights"]},
          name="PSI train -> test").round(3).to_frame()
""")
md("""
**Reading the errors.**
* Missed cancellations have short lead times and special requests: they look like committed guests. Booking-time
  data cannot catch them.
* The model is weakest on Direct, Complementary and Contract bookings (few cancellations, little signal) and
  strongest on Groups and Non Refund.
* **Drift**: ADR has PSI ~0.9 (prices rose in 2017), which explains most of the AUC drop from validation (0.87) to test
  (0.82). Retraining each season is part of the deployment plan.
""")

# ---------------- 07
md("## 07 Explainable AI (SHAP)\n\nTreeExplainer on the LightGBM model. One-hot columns are summed back into their original feature so explanations speak the business language.")
code("""
import shap
from src.explain import make_explainer, shap_by_feature
explainer = make_explainer(best, Xtr.sample(500, random_state=42))
sample = Xte.sample(1500, random_state=42)
sv, _ = shap_by_feature(best, explainer, sample)
fe_s = add_features(sample)[sv.columns]
sv.abs().mean().sort_values().tail(15).plot.barh(figsize=(8, 6), title="Global importance: mean |SHAP|"); plt.show()
num = [c for c in sv.abs().mean().sort_values(ascending=False).index if c in fe_s.select_dtypes("number")][:10]
shap.summary_plot(sv[num].values, fe_s[num].astype(float))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for a, f, parts in [(ax[0], "lead_time", ["lead_time", "log_lead_time"]),
                    (ax[1], "adr", ["adr", "adr_per_guest", "est_revenue"])]:
    a.scatter(fe_s[f], sv[parts].sum(axis=1), s=6, alpha=.4); a.axhline(0, c="k", lw=.5)
    a.set(xlabel=f, ylabel="SHAP (log-odds)", title=f"Effect of {f}")
plt.show()
""")
md("""
**Global, in plain language.**
* **Deposit type** dominates because of the Non Refund quirk.
* **Special requests** lower risk: engaged guests show up.
* **Lead time** risk climbs fast over the first ~50 days and then plateaus. Last-minute bookings are very safe.
* **Price**: below ~110 EUR per night it lowers risk, above ~120 it raises it. Expensive bookings get shopped around.
* **Market segment / agent**: some online agents bring far riskier customers.
""")
code("""
cases = {"high-risk, cancelled": res[(res.error == "ok") & (res[TARGET] == 1)].p.idxmax(),
         "low-risk, kept": res[(res.error == "ok") & (res[TARGET] == 0)].p.idxmin(),
         "missed cancellation": res[res.error == "FN"].p.idxmin()}
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for a, (title, i) in zip(axes, cases.items()):
    s = shap_by_feature(best, explainer, Xte.loc[[i]])[0].iloc[0]
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(8)[::-1]
    a.barh(s.index, s.values, color=["#d62728" if v > 0 else "#1f77b4" for v in s.values])
    a.set_title(f"{title}: p={res.loc[i, 'p']:.2f}"); a.axvline(0, c="k", lw=.5)
plt.tight_layout(); plt.show()
""")
md("""
**Local.** Red bars push towards cancellation, blue towards a kept booking. The missed cancellation shows the
model's limit: every booking-time signal said "safe".

**Domain check, bias and limitations.** Lead time, engagement and price effects match revenue-management
experience. The Non Refund effect does not: it is a recording artefact of this dataset. SHAP shows associations,
not causes: lowering the price will not by itself make a guest arrive. No protected attributes are used; dropping
`country` also avoids treating guests differently by nationality.
""")

# ---------------- 08
md("""
## 08 Application and deployment

`src/train.py` saves **one bundle** (`models/cancellation_model.joblib`) holding the full fitted pipeline (feature
engineering + encoding + model), the calibrator, the input schema learned from training data, and the thresholds.
Below we reload it and use exactly what the app uses:
""")
code("""
import joblib
bundle = joblib.load("models/cancellation_model.joblib")
print("model:", bundle["model_name"], "| inputs:", len(bundle["raw_inputs"]))
booking = test.loc[test.deposit_type == "No Deposit", RAW_INPUTS].iloc[[0]].copy()
print("valid booking ->", validate(booking, bundle["schema"]) or "OK",
      "| P(cancel) =", round(float(bundle["calibrated"].predict_proba(coerce(booking, bundle["schema"]))[:, 1][0]), 3))
bad = booking.assign(lead_time=-3, hotel="Moon Hotel")
print("invalid booking ->", validate(bad, bundle["schema"]))
""")
md("""
**The Streamlit app** (`streamlit run streamlit_app.py`) has four pages:

1. **Booking risk**: validated form, calibrated probability, risk band, recommended action, SHAP explanation,
   what-if curves for lead time and price.
2. **Batch scoring**: upload a CSV; schema, range and unknown-category checks with friendly errors; download the scored file.
3. **Reservations dashboard**: expected vs actual cancellations, revenue at risk, a 90%-confidence overbooking
   planner, highest-risk bookings.
4. **Model card**: metrics, calibration, explanations, limitations.

The sidebar holds the two business costs; the action threshold updates on every page.

**Launch** (see `README.md`): create a venv, `pip install -r requirements.txt`, `python -m src.train`,
`streamlit run streamlit_app.py`.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/Hotel_Cancellation_Risk.ipynb")
print("written", len(cells), "cells")
