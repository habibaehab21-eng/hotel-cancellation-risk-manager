"""Cached loaders and scoring shared by all app pages."""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.explain import make_explainer, shap_by_feature
from src.features import coerce, validate

PRETTY = {
    "lead_time": "Lead time", "log_lead_time": "Lead time", "deposit_type": "Deposit type",
    "market_segment": "Market segment", "adr": "Price per night", "adr_per_guest": "Price per guest",
    "est_revenue": "Booking value", "total_of_special_requests": "Special requests", "agent": "Booking agent",
    "previous_cancellations": "Past cancellations", "prev_cancel_rate": "Past cancellation rate",
    "customer_type": "Customer type", "arrival_date_month": "Arrival month", "month_sin": "Season",
    "month_cos": "Season", "hotel": "Hotel", "total_nights": "Length of stay", "is_repeated_guest": "Repeat guest",
    "distribution_channel": "Channel", "is_direct": "Channel", "has_company": "Company booking",
    "days_in_waiting_list": "Days on waiting list", "reserved_room_type": "Room type", "meal": "Meal plan",
}


@st.cache_resource
def load_bundle():
    return joblib.load("models/cancellation_model.joblib")


@st.cache_resource
def load_explainer():
    b = load_bundle()
    return make_explainer(b["model"], b["background"])


@st.cache_data
def load_scored():
    return pd.read_csv("reports/test_scored.csv", parse_dates=["arrival_date"])


def threshold():
    """Bayes-optimal cut-off for calibrated probabilities: act when p * cost_fn > (1 - p) * cost_fp."""
    fn, fp = st.session_state.get("cost_fn", 100.0), st.session_state.get("cost_fp", 20.0)
    return fp / (fp + fn)


def score(df):
    """Validate then score. Returns (probabilities or None, list of problems)."""
    b = load_bundle()
    problems = validate(df, b["schema"])
    if problems:
        return None, problems
    X = coerce(df, b["schema"])
    return b["calibrated"].predict_proba(X)[:, 1], []


def explain_one(row_df):
    b = load_bundle()
    sv, _ = shap_by_feature(b["model"], load_explainer(), coerce(row_df, b["schema"]))
    s = sv.iloc[0].rename(index=lambda c: PRETTY.get(c, c.replace("_", " ")))
    return s.groupby(level=0).sum().sort_values(key=np.abs, ascending=False)


def risk_band(p, thr):
    if p >= max(thr, 0.6):
        return "High", "red"
    if p >= thr:
        return "Elevated", "orange"
    return "Low", "green"
