"""Single source of truth for cleaning, feature engineering and the input schema.

Imported by eda.py, train.py and app.py, so training and serving can never drift apart.
"""
import numpy as np
import pandas as pd

TARGET = "is_canceled"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Columns that are only known AFTER the outcome (or recorded at check-in). Using them is leakage.
LEAKY = {
    "reservation_status": "is the outcome itself (Canceled / No-Show / Check-Out)",
    "reservation_status_date": "date the final status was set: after the outcome",
    "assigned_room_type": "assigned at check-in; cancelled bookings never get a real assignment",
    "required_car_parking_spaces": "recorded on arrival: 0% of bookings with parking > 0 cancel",
    "booking_changes": "keeps growing until arrival; cancelled bookings stop being changed",
    "country": "often only confirmed at check-in; unknown guests default to PRT (57% vs 24% cancel rate)",
}
DROPPED_OTHER = {
    "company": "94% missing; replaced by has_company flag",
    "arrival_date_year": "a calendar year never repeats in production; would only encode time drift",
    "arrival_date_week_number": "redundant with month + day of month",
}

# What a reservations agent knows at booking time = what the app asks for.
NUMERIC_INPUTS = {  # name: (min, max) sanity range used by the app validator
    "lead_time": (0, 800),
    "arrival_date_day_of_month": (1, 31),
    "stays_in_weekend_nights": (0, 30),
    "stays_in_week_nights": (0, 60),
    "adults": (0, 10),
    "children": (0, 10),
    "babies": (0, 10),
    "is_repeated_guest": (0, 1),
    "previous_cancellations": (0, 30),
    "previous_bookings_not_canceled": (0, 80),
    "days_in_waiting_list": (0, 400),
    "adr": (0, 1000),
    "total_of_special_requests": (0, 5),
}
CATEGORICAL_INPUTS = ["hotel", "arrival_date_month", "meal", "market_segment",
                      "distribution_channel", "reserved_room_type", "deposit_type",
                      "customer_type", "agent", "has_company"]
RAW_INPUTS = list(NUMERIC_INPUTS) + CATEGORICAL_INPUTS

ENGINEERED_NUMERIC = ["total_nights", "weekend_share", "total_guests", "adr_per_guest",
                      "est_revenue", "prev_cancel_rate", "log_lead_time",
                      "month_sin", "month_cos", "arrival_dow"]
ENGINEERED_CATEGORICAL = ["has_kids", "is_direct"]


def load_raw(path="data/hotel_bookings.csv"):
    return pd.read_csv(path, na_values=["NULL"])


def clean(df):
    """Returns (clean_df, log). Every step is counted so the report can show before/after."""
    log = {"rows_in": len(df)}
    df = df.copy()
    df["children"] = df["children"].fillna(0)            # 4 NAs; same booking has adults -> 0 kids is the safe reading
    df["agent"] = df["agent"].fillna(0).astype(int).astype(str).replace("0", "none")  # NULL = booked without an agent
    df["has_company"] = df["company"].notna().map({True: "yes", False: "no"})
    log["meal_undefined_relabelled_SC"] = int((df["meal"] == "Undefined").sum())
    df["meal"] = df["meal"].replace("Undefined", "SC")    # data dictionary: Undefined and SC both mean no meal package

    empty = (df["adults"] + df["children"] + df["babies"]) == 0
    log["dropped_zero_guests"] = int(empty.sum())
    bad_adr = (df["adr"] < 0) | (df["adr"] > 1000)        # one negative price, one 5400 typo
    log["dropped_invalid_adr"] = int(bad_adr.sum())
    df = df[~empty & ~bad_adr]

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"] + "-"
        + df["arrival_date_day_of_month"].astype(str), format="%Y-%B-%d")
    log["exact_duplicates_kept"] = int(df.duplicated().sum())
    log["rows_out"] = len(df)
    return df.reset_index(drop=True), log


def add_features(X):
    """Stateless feature engineering on raw inputs. Lives inside the sklearn Pipeline."""
    X = X.copy()
    nights = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
    guests = X["adults"] + X["children"] + X["babies"]
    m = X["arrival_date_month"].map({name: i for i, name in enumerate(MONTHS, 1)}).astype(float)
    X["total_nights"] = nights
    X["weekend_share"] = np.where(nights > 0, X["stays_in_weekend_nights"] / nights.replace(0, 1), 0)
    X["total_guests"] = guests
    X["adr_per_guest"] = X["adr"] / guests.replace(0, 1)
    X["est_revenue"] = X["adr"] * nights
    prev = X["previous_cancellations"] + X["previous_bookings_not_canceled"]
    X["prev_cancel_rate"] = np.where(prev > 0, X["previous_cancellations"] / prev.replace(0, 1), -1)
    X["log_lead_time"] = np.log1p(X["lead_time"])
    X["month_sin"] = np.sin(2 * np.pi * m / 12)
    X["month_cos"] = np.cos(2 * np.pi * m / 12)
    # day of week of arrival; year is unknown to the model so use a fixed reference year per month position
    X["arrival_dow"] = pd.to_datetime(
        dict(year=2016, month=m.fillna(1).astype(int),
             day=X["arrival_date_day_of_month"].clip(1, 28).astype(int))).dt.dayofweek
    X["has_kids"] = np.where(X["children"] + X["babies"] > 0, "yes", "no")
    X["is_direct"] = np.where(X["distribution_channel"] == "Direct", "yes", "no")
    return X


def build_schema(train_df):
    """Allowed categories come from TRAINING data only; the app rejects anything else."""
    return {
        "numeric": {k: list(v) for k, v in NUMERIC_INPUTS.items()},
        "categorical": {c: sorted(train_df[c].astype(str).unique().tolist()) for c in CATEGORICAL_INPUTS},
        "medians": {k: float(train_df[k].median()) for k in NUMERIC_INPUTS},
    }


def validate(df, schema):
    """Returns a list of human-readable problems. Empty list = OK to score."""
    problems = []
    missing = [c for c in RAW_INPUTS if c not in df.columns]
    if missing:
        return [f"Missing required column(s): {', '.join(missing)}"]
    for col, (lo, hi) in schema["numeric"].items():
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any():
            problems.append(f"`{col}`: {int(vals.isna().sum())} empty or non-numeric value(s)")
        elif ((vals < lo) | (vals > hi)).any():
            problems.append(f"`{col}`: values must be between {lo} and {hi}")
    for col, allowed in schema["categorical"].items():
        bad = set(df[col].astype(str)) - set(allowed)
        if bad:
            problems.append(f"`{col}`: unknown value(s) {sorted(bad)[:5]} (not seen in training)")
    if not problems:
        guests = df["adults"].astype(float) + df["children"].astype(float) + df["babies"].astype(float)
        if (guests == 0).any():
            problems.append("A booking must have at least one guest")
    return problems


def coerce(df, schema):
    """Cast validated input to the dtypes the pipeline was trained on."""
    out = df[RAW_INPUTS].copy()
    for c in schema["numeric"]:
        out[c] = pd.to_numeric(out[c]).astype(float)
    for c in schema["categorical"]:
        out[c] = out[c].astype(str)
    return out
