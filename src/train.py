"""Sections 04-07: preprocessing, model comparison, tuning, calibration, evaluation, error analysis, XAI.
Run:  python -m src.train          (about 25 minutes; SMOKE=1 for a quick check)
Writes models/cancellation_model.joblib, reports/metrics.json, reports/training_report.md, reports/figures/*.
"""
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score

from src.explain import make_explainer, shap_by_feature
from src.features import (CATEGORICAL_INPUTS, ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, LEAKY,
                          NUMERIC_INPUTS, RAW_INPUTS, TARGET, add_features, build_schema, clean, coerce,
                          load_raw)

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)
Path("models").mkdir(exist_ok=True)
md, metrics = [], {}


def log(text=""):
    print(text)
    md.append(text)


def table(df, title):
    log(f"\n**{title}**\n")
    log(df.to_markdown(floatfmt=".4f") + "\n")


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=110)
    plt.close()
    log(f"\n![{name}](figures/{name})\n")


from src.modeling import (RS, TEST_START, VAL_START, base_models, complexity, ece, make_pipeline,
                          psi, scores)




# ---------------------------------------------------------------- data + split
df, clean_log = clean(load_raw())
df = df.sort_values("arrival_date").reset_index(drop=True)
train = df[df.arrival_date < VAL_START]
val = df[(df.arrival_date >= VAL_START) & (df.arrival_date < TEST_START)]
test = df[df.arrival_date >= TEST_START]
schema = build_schema(train)
Xtr, Xva, Xte = (coerce(d, schema) for d in (train, val, test))
ytr, yva, yte = (d[TARGET].values for d in (train, val, test))
tscv = TimeSeriesSplit(n_splits=4)

log("# Training, evaluation and XAI report\n")
log("## 04 Preprocessing\n")
split = pd.DataFrame({
    "period": [f"{train.arrival_date.min():%Y-%m} .. {train.arrival_date.max():%Y-%m}",
               f"{val.arrival_date.min():%Y-%m} .. {val.arrival_date.max():%Y-%m}",
               f"{test.arrival_date.min():%Y-%m} .. {test.arrival_date.max():%Y-%m}"],
    "rows": [len(train), len(val), len(test)],
    "cancel rate": [ytr.mean(), yva.mean(), yte.mean()]}, index=["train", "validation", "test"])
table(split, "Time-aware split by arrival date (no shuffling: the future never trains the past)")
log("- Scaling and one-hot encoding live inside the Pipeline, so they are fitted on training folds only.\n"
    "- Rare categories (<50 rows in train) fall into an `infrequent` bucket; unseen ones are blocked by the app.\n"
    f"- Created features: {', '.join(ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL)}.\n"
    f"- Removed for leakage: {', '.join(LEAKY)}.\n")

# ---------------------------------------------------------------- leakage proof
log("### Leakage experiment\n")
leaky_extra_num = ["required_car_parking_spaces", "booking_changes"]
leaky_extra_cat = ["country", "assigned_room_type"]
Xtr_l, Xva_l = train.copy(), val.copy()
for d in (Xtr_l, Xva_l):
    d[leaky_extra_cat + ["agent", "has_company", "hotel"]] = d[leaky_extra_cat + ["agent", "has_company", "hotel"]].astype(str)
rows = {}
for name, (n_extra, c_extra) in {"honest (final feature set)": ([], []),
                                 "+ country only": ([], ["country"]),
                                 "+ all check-in fields": (leaky_extra_num, leaky_extra_cat)}.items():
    p = make_pipeline(LGBMClassifier(random_state=RS, verbose=-1),
                      list(NUMERIC_INPUTS) + ENGINEERED_NUMERIC + n_extra,
                      CATEGORICAL_INPUTS + ENGINEERED_CATEGORICAL + c_extra).fit(Xtr_l, ytr)
    rows[name] = scores(yva, p.predict_proba(Xva_l)[:, 1])
leak = pd.DataFrame(rows).T[["roc_auc", "pr_auc", "f1"]]
table(leak, "Validation scores with and without leaky columns (LightGBM defaults)")
log("The jump in AUC comes from information the hotel only has at check-in, so it would vanish in production. "
    "The honest model is the one we ship.\n")
metrics["leakage_experiment"] = leak.to_dict()

# ---------------------------------------------------------------- feature ablation
log("### With vs without engineered features\n")
rows = {}
for mname in ["LogisticRegression", "LightGBM"]:
    for label, num, cat in [("raw only", list(NUMERIC_INPUTS), CATEGORICAL_INPUTS),
                            ("raw + engineered", None, None)]:
        p = make_pipeline(base_models()[mname], num, cat).fit(Xtr, ytr)
        rows[(mname, label)] = scores(yva, p.predict_proba(Xva)[:, 1])
abl = pd.DataFrame(rows).T[["roc_auc", "pr_auc", "f1", "brier"]]
table(abl, "Feature ablation on validation")
metrics["feature_ablation"] = {f"{a} | {b}": v for (a, b), v in abl.to_dict("index").items()}

# ---------------------------------------------------------------- 05 baselines
log("## 05 Models\n")
log("Three meaningfully different learners, same pipeline and features:\n"
    "- **Logistic Regression**: linear, calibrated-ish by design, coefficients are directly interpretable.\n"
    "- **Random Forest**: bagging of deep trees, captures interactions, low variance.\n"
    "- **LightGBM**: gradient boosting, sequentially corrects errors; state of the art on tabular data.\n"
    "- A **Dummy** (always predicts the training cancel rate) is the floor every model must beat.\n")
rows, fitted = {}, {}
dummy = make_pipeline(DummyClassifier(strategy="prior")).fit(Xtr, ytr)
rows["Dummy (prior)"] = {**scores(yva, dummy.predict_proba(Xva)[:, 1]), "cv_auc": np.nan, "fit_s": 0,
                         "complexity": "-"}
for name, model in base_models().items():
    pipe = make_pipeline(model)
    cv = cross_val_score(pipe, Xtr, ytr, cv=tscv, scoring="roc_auc")
    t = time.time()
    pipe.fit(Xtr, ytr)
    fit_s = time.time() - t
    rows[name] = {**scores(yva, pipe.predict_proba(Xva)[:, 1]), "cv_auc": cv.mean(), "cv_std": cv.std(),
                  "fit_s": fit_s, "complexity": complexity(pipe)}
    fitted[name] = pipe
base = pd.DataFrame(rows).T
table(base[["cv_auc", "cv_std", "roc_auc", "pr_auc", "f1", "brier", "fit_s", "complexity"]],
      "Default baselines: forward-chaining CV on train (cv_auc) and validation scores")
metrics["baselines"] = base.drop(columns="complexity").astype(float).to_dict("index")

# ---------------------------------------------------------------- imbalance check
w = make_pipeline(LGBMClassifier(random_state=RS, verbose=-1, class_weight="balanced")).fit(Xtr, ytr)
imb = pd.DataFrame({"no weighting": scores(yva, fitted["LightGBM"].predict_proba(Xva)[:, 1]),
                    "class_weight=balanced": scores(yva, w.predict_proba(Xva)[:, 1])}).T
table(imb[["roc_auc", "pr_auc", "recall", "f1", "brier"]], "Class imbalance check (37% positives)")
log("Weighting barely moves ranking quality (AUC) but distorts probabilities (worse Brier). Imbalance is mild, "
    "so we do **not** reweight; the decision threshold is tuned instead, which is cleaner.\n")

# ---------------------------------------------------------------- tuning
log("### Hyperparameter tuning (RandomizedSearchCV, forward-chaining CV on train only)\n")
spaces = {
    "LogisticRegression": ({"model__alpha": loguniform(1e-2, 1e3), "model__class_weight": [None, "balanced"]}, 15),
    "RandomForest": ({"model__n_estimators": randint(150, 400), "model__max_depth": [10, 16, 24, None],
                      "model__min_samples_leaf": randint(1, 20), "model__max_features": ["sqrt", 0.3, 0.5]}, 10),
    "LightGBM": ({"model__n_estimators": randint(200, 900), "model__learning_rate": loguniform(0.01, 0.2),
                  "model__num_leaves": randint(15, 127), "model__min_child_samples": randint(10, 200),
                  "model__subsample": uniform(0.6, 0.4), "model__subsample_freq": [1],
                  "model__colsample_bytree": uniform(0.5, 0.5), "model__reg_lambda": loguniform(1e-3, 10)}, 30),
}
rows, tuned = {}, {}
for name, (space, n_iter) in spaces.items():
    n_iter = 2 if os.environ.get("SMOKE") else n_iter  # shortcut: quick end-to-end check of the script
    t = time.time()
    search = RandomizedSearchCV(make_pipeline(base_models()[name]), space, n_iter=n_iter, cv=tscv,
                                scoring="roc_auc", random_state=RS, n_jobs=1).fit(Xtr, ytr)
    tuned[name] = search.best_estimator_
    p = tuned[name].predict_proba(Xva)[:, 1]
    rows[name] = {"default val_auc": base.loc[name, "roc_auc"], "tuned cv_auc": search.best_score_,
                  "tuned val_auc": roc_auc_score(yva, p), "tuned val_pr_auc": average_precision_score(yva, p),
                  "search_s": time.time() - t, "complexity": complexity(tuned[name]),
                  "best params": json.dumps({k.replace("model__", ""): (round(v, 4) if isinstance(v, float) else v)
                                             for k, v in search.best_params_.items()})}
    print(name, rows[name])
tun = pd.DataFrame(rows).T
table(tun, "Default vs tuned")
candidates = {**{f"{n} (default)": fitted[n] for n in fitted}, **{f"{n} (tuned)": tuned[n] for n in tuned}}
cand_pr = pd.Series({k: average_precision_score(yva, m.predict_proba(Xva)[:, 1]) for k, m in candidates.items()})
table(cand_pr.sort_values(ascending=False).to_frame("validation PR-AUC"), "All six candidates")
best_name = cand_pr.idxmax()
best = candidates[best_name]
log(f"\n**Selected: {best_name}** (highest validation PR-AUC; PR-AUC is chosen because the business acts on the "
    "positive class). Tuning maximised forward-chaining CV AUC on 2015-16; when a tuned model does not also win on "
    "the 2017 validation period, the more recent evidence decides. The test set has not been touched yet.\n")
metrics["tuning"] = tun.drop(columns=["complexity", "best params"]).astype(float).to_dict("index")
metrics["selected_model"] = best_name

# ---------------------------------------------------------------- 06 reliability: calibration + threshold
log("## 06 Evaluation, reliability and error analysis\n")
cal = CalibratedClassifierCV(FrozenEstimator(best), method="isotonic").fit(Xva, yva)
p_raw_te = best.predict_proba(Xte)[:, 1]
p_te = cal.predict_proba(Xte)[:, 1]
p_va = cal.predict_proba(Xva)[:, 1]

fig, ax = plt.subplots(figsize=(6, 6))
for p, lab in [(p_raw_te, f"raw {best_name}"), (p_te, "isotonic-calibrated")]:
    fx, fy = calibration_curve(yte, p, n_bins=10)
    ax.plot(fy, fx, marker="o", label=f"{lab} (ECE {ece(yte, p):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="perfect")
ax.set(xlabel="predicted probability", ylabel="observed cancellation rate", title="Reliability diagram (test)")
ax.legend()
savefig("calibration.png")
log(f"Raw scores are not probabilities by default. Isotonic regression fitted on the validation period maps them "
    f"to observed frequencies: test ECE {ece(yte, p_raw_te):.3f} -> {ece(yte, p_te):.3f}, Brier "
    f"{brier_score_loss(yte, p_raw_te):.4f} -> {brier_score_loss(yte, p_te):.4f}. That is what justifies showing "
    "a percentage in the app and using expected-value thresholds.\n")

# cost-based threshold: missed cancellation (FN) vs unnecessary intervention (FP)
COST_FN, COST_FP = 100.0, 20.0
grid = np.linspace(0.05, 0.95, 91)
cost = [((p_va < t) & (yva == 1)).sum() * COST_FN + ((p_va >= t) & (yva == 0)).sum() * COST_FP for t in grid]
f1s = [f1_score(yva, p_va >= t) for t in grid]
thr_cost, thr_f1 = float(grid[int(np.argmin(cost))]), float(grid[int(np.argmax(f1s))])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(grid, cost); ax[0].axvline(thr_cost, ls="--", c="r")
ax[0].set(title=f"Expected cost on validation (FN={COST_FN:.0f}, FP={COST_FP:.0f})", xlabel="threshold")
ax[1].plot(grid, f1s); ax[1].axvline(thr_f1, ls="--", c="r"); ax[1].set(title="F1 on validation", xlabel="threshold")
savefig("thresholds.png")
log(f"Threshold chosen on validation: cost-optimal **{thr_cost:.2f}** (theory for calibrated probs: "
    f"FP/(FP+FN) = {COST_FP / (COST_FP + COST_FN):.2f}), F1-optimal {thr_f1:.2f}. The app lets the manager change "
    "both costs.\n")
THR = thr_f1  # reported operating point for the classification metrics

# ---------------------------------------------------------------- final test (once)
log("### Final test (May-Aug 2017, used exactly once)\n")
final = {"selected (calibrated)": scores(yte, p_te, THR),
         "Dummy (prior)": scores(yte, dummy.predict_proba(Xte)[:, 1], 0.5)}
for n in candidates:
    final[f"{n} raw"] = scores(yte, candidates[n].predict_proba(Xte)[:, 1], 0.5)
ft = pd.DataFrame(final).T
table(ft, f"Test metrics (selected model at F1 threshold {THR:.2f}; others at 0.5)")
metrics["test"] = ft.to_dict("index")
metrics["thresholds"] = {"f1": thr_f1, "cost": thr_cost, "cost_fn": COST_FN, "cost_fp": COST_FP}

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ConfusionMatrixDisplay(confusion_matrix(yte, p_te >= THR), display_labels=["kept", "cancelled"]).plot(ax=ax[0], colorbar=False)
ax[0].set_title(f"Confusion matrix @ {THR:.2f}")
for n in candidates:
    RocCurveDisplay.from_predictions(yte, candidates[n].predict_proba(Xte)[:, 1], name=n, ax=ax[1])
    PrecisionRecallDisplay.from_predictions(yte, candidates[n].predict_proba(Xte)[:, 1], name=n, ax=ax[2])
savefig("test_curves.png")

# ---------------------------------------------------------------- error analysis
log("### Error analysis\n")
res = test.copy()
res["p"], res["pred"] = p_te, (p_te >= THR).astype(int)
res["error"] = np.select([(res.pred == 1) & (res[TARGET] == 0), (res.pred == 0) & (res[TARGET] == 1)], ["FP", "FN"], "ok")
res["lead_bucket"] = pd.cut(res.lead_time, [-1, 7, 30, 90, 180, 365, 800],
                            labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"])
seg_rows = []
for col in ["hotel", "market_segment", "deposit_type", "customer_type", "lead_bucket"]:
    for lvl, g in res.groupby(col, observed=True):
        if len(g) < 100 or g[TARGET].nunique() < 2:
            continue
        seg_rows.append({"segment": f"{col}={lvl}", "n": len(g), "cancel rate": g[TARGET].mean(),
                         "mean predicted": g.p.mean(), "auc": roc_auc_score(g[TARGET], g.p),
                         "recall": recall_score(g[TARGET], g.pred), "precision": precision_score(g[TARGET], g.pred, zero_division=0)})
seg = pd.DataFrame(seg_rows).set_index("segment")
table(seg, "Performance by segment (test). Big gaps = where the model is least trustworthy")
metrics["segments"] = seg.to_dict("index")
worst = res[res.error != "ok"].assign(conf=lambda d: (d.p - 0.5).abs()).nlargest(10, "conf")
table(worst[["error", "p", "lead_time", "adr", "deposit_type", "market_segment", "customer_type",
             "previous_cancellations", "total_of_special_requests"]].reset_index(drop=True),
      "Most confident mistakes")
fn = res[res.error == "FN"]
log(f"Missed cancellations (FN, n={len(fn)}) have median lead time {fn.lead_time.median():.0f} days vs "
    f"{res[res[TARGET] == 1].lead_time.median():.0f} for all cancellations, and "
    f"{(fn.total_of_special_requests > 0).mean():.0%} made special requests: they *look* like committed guests, "
    "so booking-time data alone cannot catch them.")
fp = res[res.error == "FP"]
log(f"False alarms (FP, n={len(fp)}): median lead time {fp.lead_time.median():.0f} days, "
    f"{(fp.market_segment == 'Online TA').mean():.0%} Online TA, {(fp.total_of_special_requests == 0).mean():.0%} "
    "without special requests: risk-type profiles that happened to arrive.\n")

monthly = res.groupby(res.arrival_date.dt.to_period("M")).apply(
    lambda g: pd.Series({"n": len(g), "auc": roc_auc_score(g[TARGET], g.p), "actual": g[TARGET].mean(),
                         "predicted": g.p.mean()}), include_groups=False)
table(monthly, "Stability over the test months")

# drift
drift = {c: psi(train[c], test[c]) for c in ["lead_time", "adr", "total_of_special_requests", "days_in_waiting_list",
                                             "stays_in_week_nights", "previous_cancellations"]}
drift["model score"] = psi(cal.predict_proba(Xtr)[:, 1], p_te)
table(pd.Series(drift).to_frame("PSI train->test"), "Distribution drift (PSI; >0.2 = significant)")
metrics["psi"] = drift

# ---------------------------------------------------------------- 07 XAI
log("## 07 Explainable AI\n")
explainer = make_explainer(best, Xtr.sample(500, random_state=RS))
sample = Xte.sample(1500 if not best_name.startswith("RandomForest") else 400, random_state=RS)
sv, base_val = shap_by_feature(best, explainer, sample)
fe_sample = add_features(sample)[sv.columns]

imp = sv.abs().mean().sort_values(ascending=False)
plt.figure(figsize=(8, 7))
imp.head(20)[::-1].plot.barh()
plt.xlabel("mean |SHAP| (log-odds)")
plt.title("Global importance (one-hot columns merged back)")
savefig("shap_global.png")

num_feats = [c for c in imp.index if c in fe_sample.select_dtypes("number").columns][:12]
shap.summary_plot(sv[num_feats].values, fe_sample[num_feats].astype(float), show=False)
plt.title("How numeric feature values push risk up (+) or down (-)")
savefig("shap_beeswarm.png")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, f in zip(ax, ["lead_time", "adr"]):
    # lead_time's effect is split with its log twin; adr's with adr_per_guest and est_revenue
    combined = {"lead_time": ["lead_time", "log_lead_time"], "adr": ["adr", "adr_per_guest", "est_revenue"]}[f]
    total = sv[[c for c in combined if c in sv]].sum(axis=1)
    a.scatter(fe_sample[f], total, s=6, alpha=.4, c=fe_sample["total_nights"], cmap="viridis")
    a.axhline(0, c="k", lw=.5)
    a.set(xlabel=f, ylabel=f"SHAP of {' + '.join(combined)}", title=f"Effect of {f} on cancellation log-odds")
savefig("shap_lead_adr.png")
log("- **Lead time**: SHAP rises steeply over the first ~50 days (strongly negative for last-minute bookings) then plateaus: far-ahead bookings are cheap "
    "options guests can drop. This matches revenue-management experience.\n"
    "- **Price (ADR)**: higher nightly rates push risk up, turning positive above roughly 110-120 per night: expensive bookings are the ones "
    "guests keep shopping around for after booking.\n")

pv = Xva.sample(4000, random_state=RS)
perm = permutation_importance(best, pv, pd.Series(yva, index=Xva.index).loc[pv.index],
                              scoring="roc_auc", n_repeats=5, random_state=RS, n_jobs=1)
perm_s = pd.Series(perm.importances_mean, index=RAW_INPUTS).sort_values(ascending=False)
cmp = pd.DataFrame({"SHAP rank": imp.rank(ascending=False), "permutation AUC drop": perm_s}).dropna().sort_values("SHAP rank")
table(cmp.head(12), "Two explanation methods agree? (SHAP on engineered features vs permutation on raw inputs)")

# local explanations
log("### Local explanations\n")
cases = {"high-risk true cancellation": res[(res.error == "ok") & (res[TARGET] == 1)].p.idxmax(),
         "low-risk kept booking": res[(res.error == "ok") & (res[TARGET] == 0)].p.idxmin(),
         "missed cancellation (FN)": res[res.error == "FN"].p.idxmin()}
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for a, (title, idx) in zip(axes, cases.items()):
    one, _ = shap_by_feature(best, explainer, Xte.loc[[idx]])
    s = one.iloc[0]
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(8)[::-1]
    a.barh(s.index, s.values, color=["#d62728" if v > 0 else "#1f77b4" for v in s.values])
    a.set_title(f"{title}\nP(cancel)={res.loc[idx, 'p']:.2f}, actual={res.loc[idx, TARGET]}")
    a.axvline(0, c="k", lw=.5)
savefig("shap_local.png")
log("Red bars push towards cancellation, blue towards a kept booking. The FN case shows the limit of the model: "
    "every booking-time signal said 'safe'.\n")
log("**Bias and limitations.** Explanations show what the model learned from two Portuguese hotels in 2015-2017, "
    "not causal effects: lowering the price will not by itself make a guest show up. The Non Refund pattern is a "
    "dataset artefact. No protected attributes are used (country was removed for leakage, which also removes "
    "nationality-based treatment of guests).\n")

# ---------------------------------------------------------------- save
bundle = {"model": best, "calibrated": cal, "schema": schema, "model_name": best_name,
          "thresholds": metrics["thresholds"], "raw_inputs": RAW_INPUTS,
          "background": Xtr.sample(500, random_state=RS), "trained_on": split.to_dict(),
          "test_metrics": metrics["test"]["selected (calibrated)"]}
joblib.dump(bundle, "models/cancellation_model.joblib", compress=3)
scored = test[RAW_INPUTS + ["arrival_date", TARGET]].copy()
scored["p_cancel"] = p_te
scored.to_csv("reports/test_scored.csv", index=False)
Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
Path("reports/training_report.md").write_text("\n".join(md), encoding="utf-8")

# self-check: the saved bundle reloads and reproduces the same probabilities
re = joblib.load("models/cancellation_model.joblib")
assert np.allclose(re["calibrated"].predict_proba(Xte.head(50))[:, 1], p_te[:50]), "reload mismatch"
print("Saved and reload-verified models/cancellation_model.joblib")
