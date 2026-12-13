"""Sections 01-03: data understanding, cleaning evidence and EDA.
Writes figures to reports/eda/ and every table/number to reports/eda_summary.md.
Run:  python -m src.eda
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.features import LEAKY, TARGET, add_features, clean, load_raw

OUT = Path("reports/eda")
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
md = []


def section(title):
    md.append(f"\n## {title}\n")


def table(df, title=None):
    if title:
        md.append(f"**{title}**\n")
    md.append(df.to_markdown() + "\n")


def save(name, caption):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=110)
    plt.close()
    md.append(f"![{caption}](eda/{name})\n\n*{caption}*\n")


raw = load_raw()

# ---------- 01 understanding ----------
section("01 Data understanding")
md.append(f"Shape: **{raw.shape[0]:,} rows x {raw.shape[1]} columns**\n")
table(raw.sample(5, random_state=0).T, "Five random records")
table(raw.dtypes.astype(str).to_frame("dtype").join(raw.nunique().rename("unique")), "Types and unique counts")
table(raw.describe().T.round(2), "Numeric statistics")
bal = raw[TARGET].value_counts().to_frame("count")
bal["share"] = (bal["count"] / len(raw)).round(3)
table(bal, "Target balance (1 = cancelled)")
table(pd.Series(LEAKY).to_frame("why it leaks"), "Leakage audit: columns removed from X")
md.append("No personal identifiers (names, emails, card numbers) exist. `agent` and `company` are IDs "
          "of intermediaries, not people.\n")

# ---------- 02 cleaning ----------
section("02 Data cleaning")
miss = raw.isna().sum()
miss = miss[miss > 0].to_frame("missing")
miss["pct"] = (miss["missing"] / len(raw) * 100).round(2)
table(miss, "Missing values BEFORE cleaning")
df, log = clean(raw)
table(pd.Series(log).to_frame("value"), "Cleaning log")
md.append(
    f"Exact duplicates: **{log['exact_duplicates_kept']:,}** kept on purpose. The dataset has no booking ID, "
    "so identical rows are most likely separate rooms of one group booking (same agent, date, price). "
    "Dropping them would under-count group cancellations. The time-based split keeps those twins in the "
    "same split, so they cannot leak from train to test.\n")
num_cols = ["lead_time", "adr", "stays_in_week_nights", "stays_in_weekend_nights",
            "days_in_waiting_list", "previous_cancellations"]
rows = []
for c in num_cols:
    q1, q3 = df[c].quantile([.25, .75])
    iqr = q3 - q1
    z = (df[c] - df[c].mean()) / df[c].std()
    rows.append({"feature": c, "IQR outliers": int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()),
                 "|z|>3": int((z.abs() > 3).sum()), "skew": round(df[c].skew(), 2),
                 "kurtosis": round(df[c].kurt(), 2)})
table(pd.DataFrame(rows).set_index("feature"), "Outliers (after removing impossible values)")
md.append("Decision: remaining outliers are **kept**. Long lead times and long stays are real business "
          "(tour operators book a year ahead). Tree models are insensitive to scale; for logistic regression "
          "`log_lead_time` and standard scaling reduce their pull. Only physically impossible values were removed "
          "(zero guests, negative price, one ADR of 5,400).\n")
md.append(f"Missing AFTER cleaning (model inputs): **{int(df[['children', 'agent', 'meal']].isna().sum().sum())}**\n")

# ---------- 03.A univariate ----------
section("03.A Univariate analysis")
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.flat, num_cols):
    sns.histplot(df[c], bins=50, kde=True, ax=ax)
    ax.set_title(f"{c} (skew {df[c].skew():.1f})")
save("hist_numeric.png", "Numeric distributions: all right-skewed; lead_time and adr have long tails")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, c in zip(axes, ["lead_time", "adr", "stays_in_week_nights"]):
    sns.boxplot(data=df, x="hotel", y=c, ax=ax)
save("box_by_hotel.png", "Boxplots by hotel type: City Hotel charges more; Resort has longer stays")

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for ax, c in zip(axes.flat, ["market_segment", "deposit_type", "customer_type", "meal"]):
    order = df[c].value_counts().index
    sns.countplot(data=df, y=c, order=order, ax=ax)
save("count_categorical.png", "Count plots: Online TA dominates; Non Refund deposits are a sizeable minority")

# ---------- 03.B bivariate ----------
section("03.B Bivariate analysis")
fe = add_features(df)
corr_cols = ["lead_time", "adr", "total_nights", "total_guests", "previous_cancellations",
             "previous_bookings_not_canceled", "days_in_waiting_list", "total_of_special_requests",
             "is_repeated_guest", "adr_per_guest", TARGET]
plt.figure(figsize=(10, 8))
sns.heatmap(fe[corr_cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
save("corr_heatmap.png", "Spearman correlations (robust to skew). lead_time has the strongest link to cancellation")

sample = fe.sample(5000, random_state=0)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=sample, x="lead_time", y="adr", hue=TARGET, alpha=.4, s=12)
save("scatter_lead_adr.png", "Lead time vs price: cancellations concentrate at long lead times")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.kdeplot(data=fe, x="lead_time", hue=TARGET, common_norm=False, fill=True, ax=axes[0])
fe["lead_bucket"] = pd.cut(fe["lead_time"], [-1, 7, 30, 90, 180, 365, 800],
                           labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"])
sns.barplot(data=fe, x="lead_bucket", y=TARGET, ax=axes[1])
axes[1].set_ylabel("cancellation rate")
save("lead_time_vs_target.png", "Cancellation rate climbs from ~10% (last-minute) to >55% (booked 6+ months ahead)")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fe["adr_bucket"] = pd.qcut(fe["adr"], 8)
sns.barplot(data=fe, x="adr_bucket", y=TARGET, hue="hotel", ax=axes[0])
axes[0].tick_params(axis="x", rotation=45)
monthly = fe.groupby(["arrival_date_month", "hotel"])[TARGET].mean().unstack()
from src.features import MONTHS
monthly.loc[MONTHS].plot(marker="o", ax=axes[1])
axes[1].set_ylabel("cancellation rate")
save("adr_and_season_vs_target.png", "Price and season: higher ADR and summer arrivals cancel more (City Hotel)")

for c in ["deposit_type", "market_segment", "customer_type", "hotel"]:
    g = fe.groupby(c)[TARGET].agg(rate="mean", n="size").sort_values("rate", ascending=False)
    g["rate"] = g["rate"].round(3)
    table(g, f"Cancellation rate by {c}")

# ---------- 03.C multivariate & quality ----------
section("03.C Multivariate and quality checks")
vif_cols = ["lead_time", "adr", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
            "total_of_special_requests", "previous_cancellations", "previous_bookings_not_canceled",
            "days_in_waiting_list", "total_nights", "total_guests"]
Xv = fe[vif_cols].astype(float)
Xv = (Xv - Xv.mean()) / Xv.std()
vif = pd.Series([variance_inflation_factor(Xv.values, i) for i in range(len(vif_cols))], index=vif_cols)
table(vif.round(2).to_frame("VIF"), "Variance inflation factors")
md.append("total_nights = weekend + week nights (and total_guests ~ adults) are exact sums, so their VIF is "
          "infinite/high. Trees do not care; for logistic regression L2 regularisation absorbs it. "
          "This was kept because the ratios built on them carry new information.\n")
checks = {
    "0-night stays": int((fe["total_nights"] == 0).sum()),
    "children without adults": int(((fe["adults"] == 0) & (fe["children"] > 0)).sum()),
    "repeated guest with 0 previous bookings": int(((fe["is_repeated_guest"] == 1) &
                                                    (fe["previous_bookings_not_canceled"] == 0)).sum()),
    "Non Refund deposit but cancelled": int(((fe["deposit_type"] == "Non Refund") & (fe[TARGET] == 1)).sum()),
}
table(pd.Series(checks).to_frame("rows"), "Unusual / suspicious combinations")
rare = []
for c in ["agent", "market_segment", "reserved_room_type", "distribution_channel", "meal"]:
    vc = fe[c].value_counts()
    rare.append({"feature": c, "levels": len(vc), "levels with <50 rows": int((vc < 50).sum()),
                 "rows in rare levels": int(vc[vc < 50].sum())})
table(pd.DataFrame(rare).set_index("feature"), "Rare categories")
md.append("Rare levels are merged into an `infrequent` bucket by the OneHotEncoder (min_frequency=50, "
          "learned on train only), so the model never memorises a 3-row agent.\n")

monthly_n = fe.set_index("arrival_date").resample("MS")[TARGET].agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(monthly_n.index, monthly_n["mean"], marker="o")
ax.set_ylabel("cancellation rate")
ax2 = ax.twinx()
ax2.bar(monthly_n.index, monthly_n["size"], width=20, alpha=.2)
ax2.set_ylabel("bookings")
save("time_drift.png", "Cancellation rate and volume over time: non-stationary, so a random split would be optimistic")

# ---------- 03.D findings ----------
section("03.D Evidence-based findings")
lt = fe.groupby("lead_bucket", observed=True)[TARGET].mean()
nr = fe.groupby("deposit_type")[TARGET].mean()
rep = fe.groupby("is_repeated_guest")[TARGET].mean()
sr = fe.groupby(fe["total_of_special_requests"] > 0)[TARGET].mean()
md.append(f"""
1. **Lead time is the strongest single signal.** Bookings made 0-7 days ahead cancel {lt.iloc[0]:.0%} of the time;
   bookings made 365+ days ahead cancel {lt.iloc[-1]:.0%}. -> created `log_lead_time` for the linear model.
2. **Non-refundable deposits cancel {nr['Non Refund']:.0%} of the time vs {nr['No Deposit']:.0%} for no deposit.**
   This is counter-intuitive and is a known quirk of this dataset (bulk tour-operator blocks booked as Non Refund and
   released later). It is a legitimate booking-time field, so it is kept, but the app warns that the model learned
   a dataset-specific pattern, not a law of economics.
3. **Engagement lowers risk.** Guests with at least one special request cancel {sr[True]:.0%} vs {sr[False]:.0%};
   repeated guests cancel {rep[1]:.0%} vs {rep[0]:.0%}. -> kept both, added `prev_cancel_rate`.
4. **Price and season matter together.** Cancellation rises with ADR and peaks in spring/summer arrivals for the City
   Hotel. -> `adr_per_guest`, `est_revenue` and cyclical month encoding.
5. **The data drifts over time** (see time_drift.png). -> train on 2015-2016, validate on Jan-Apr 2017, test once on
   May-Aug 2017; forward-chaining CV inside train.
6. **Leakage is easy to fall into.** `required_car_parking_spaces > 0` has a 0% cancellation rate and `country == PRT`
   57% vs 24%: both are filled in at check-in. They are removed (ablation in the training report).
""")

Path("reports/eda_summary.md").write_text("# EDA and cleaning report\n" + "\n".join(md), encoding="utf-8")
print("EDA written to reports/eda_summary.md and", OUT)
