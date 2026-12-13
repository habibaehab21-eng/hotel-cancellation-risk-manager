import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.app_common import load_bundle

b = load_bundle()
m = json.loads(Path("reports/metrics.json").read_text())
t = b["test_metrics"]

st.title("Model card")
st.markdown(f"**Model:** {b['model_name']} + isotonic calibration · **Data:** Hotel Booking Demand "
            "(Antonio, Almeida & Nunes 2019, two Portuguese hotels, 2015-2017) · "
            "**Use:** rank upcoming bookings by cancellation risk at booking time.")

k = st.columns(5)
for col, (name, key) in zip(k, [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("F1", "f1"),
                                ("Recall", "recall"), ("Brier", "brier")]):
    col.metric(f"Test {name}", f"{t[key]:.3f}", border=True)
st.caption("Test = bookings arriving May-Aug 2017, used once after all choices were made on earlier data.")

st.subheader("Model comparison (test)")
st.dataframe(pd.DataFrame(m["test"]).T.round(3), alt="Test metrics of all models")

st.subheader("Training split")
st.dataframe(pd.DataFrame(b["trained_on"]), alt="Time-based split periods, row counts and cancel rates")

FIGS = [("calibration.png", "Reliability diagram: calibrated probabilities follow the diagonal"),
        ("shap_global.png", "Global SHAP importance per original feature"),
        ("shap_lead_adr.png", "How lead time and price shift cancellation risk"),
        ("shap_local.png", "Local explanations of three individual bookings"),
        ("test_curves.png", "Confusion matrix, ROC and precision-recall curves on test"),
        ("thresholds.png", "Expected cost and F1 across decision thresholds")]
for f, cap in FIGS:
    path = Path("reports/figures") / f
    if path.exists():
        with st.expander(cap):
            st.image(str(path), alt=cap)

st.subheader("Limitations")
st.markdown("""
- Trained on two hotels in Portugal; other markets need retraining before use.
- Leaky check-in fields (country, parking, room assignment, booking changes) were removed, so scores are honest
  but lower than leaky models published online.
- Non Refund deposits look extremely risky because of how this dataset recorded tour-operator blocks.
- SHAP shows associations the model learned, not causes. Monitor drift (PSI) monthly and retrain each season.
""")
