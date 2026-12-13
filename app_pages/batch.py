import pandas as pd
import streamlit as st

from src.app_common import load_scored, score, threshold
from src.features import RAW_INPUTS

st.title("Batch scoring")
st.caption("Upload a CSV of upcoming bookings. Every row is checked against the training schema before scoring.")

template = load_scored()[RAW_INPUTS].head(20)
st.download_button("Download a template CSV (20 example bookings)", template.to_csv(index=False),
                   "bookings_template.csv", icon=":material/download:")

up = st.file_uploader("Bookings CSV", type="csv")
if up is None:
    st.stop()
try:
    df = pd.read_csv(up)
except Exception as e:  # malformed file must not crash the app
    st.error(f"Could not read this file as CSV: {e}")
    st.stop()
if df.empty:
    st.error("The file has no rows.")
    st.stop()

p, problems = score(df)
if problems:
    st.error("The file can't be scored yet. Fix these and upload again:", icon=":material/error:")
    for msg in problems:
        st.markdown(f"- {msg}")
    st.stop()

thr = threshold()
out = df.copy()
out["cancel_probability"] = p
out["action"] = (p >= thr).map({True: "contact guest", False: "-"})
out = out.sort_values("cancel_probability", ascending=False)

k1, k2, k3 = st.columns(3)
k1.metric("Bookings", f"{len(out):,}", border=True)
k2.metric("Expected cancellations", f"{p.sum():,.1f}", border=True)
k3.metric(f"Flagged (risk ≥ {thr:.0%})", f"{(p >= thr).sum():,}", border=True)
st.dataframe(out, column_config={"cancel_probability": st.column_config.ProgressColumn(
    "Cancel probability", format="percent", min_value=0, max_value=1)}, hide_index=True,
    alt="Uploaded bookings sorted by cancellation probability")
st.download_button("Download scored CSV", out.to_csv(index=False), "bookings_scored.csv",
                   icon=":material/download:", type="primary")
