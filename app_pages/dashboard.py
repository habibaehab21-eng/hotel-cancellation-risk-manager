import numpy as np
import pandas as pd
import streamlit as st

from src.app_common import load_scored, threshold

st.title("Reservations risk dashboard")
st.caption("Held-out bookings arriving May-Aug 2017 (never seen in training), with the actual outcome for comparison.")

df = load_scored()
f1, f2 = st.columns([1, 2], vertical_alignment="bottom")
hotel = f1.segmented_control("Hotel", ["Both", "City Hotel", "Resort Hotel"], default="Both")
lo, hi = df.arrival_date.min().date(), df.arrival_date.max().date()
dates = f2.slider("Arrival dates", lo, hi, (lo, min(hi, lo + pd.Timedelta(days=30))))
d = df[(df.arrival_date.dt.date >= dates[0]) & (df.arrival_date.dt.date <= dates[1])]
if hotel and hotel != "Both":
    d = d[d.hotel == hotel]
if d.empty:
    st.warning("No bookings in this selection.")
    st.stop()

thr = threshold()
nights = d.stays_in_weekend_nights + d.stays_in_week_nights
d = d.assign(value=d.adr * nights, at_risk=d.adr * nights * d.p_cancel)

k = st.columns(4)
k[0].metric("Bookings", f"{len(d):,}", border=True)
k[1].metric("Expected cancellations", f"{d.p_cancel.sum():,.0f}",
            delta=f"actual {int(d.is_canceled.sum()):,}", delta_color="off", border=True)
k[2].metric("Revenue at risk", f"€{d.at_risk.sum():,.0f}", border=True)
k[3].metric(f"Bookings to contact (≥ {thr:.0%})", f"{(d.p_cancel >= thr).sum():,}", border=True)

daily = d.groupby(d.arrival_date.dt.date).agg(expected=("p_cancel", "sum"), actual=("is_canceled", "sum"),
                                               var=("p_cancel", lambda p: (p * (1 - p)).sum()), bookings=("p_cancel", "size"))
# Poisson-binomial normal approximation: overbook only what we are 90% sure will cancel
daily["safe overbooking"] = np.floor(np.maximum(daily.expected - 1.2816 * np.sqrt(daily["var"]), 0)).astype(int)
daily.index.name = "arrival date"

c1, c2 = st.columns(2)
with c1, st.container(border=True):
    st.markdown("**Expected vs actual cancellations per arrival day**")
    st.line_chart(daily[["expected", "actual"]], alt="Daily expected cancellations from the model tracking actual ones")
with c2, st.container(border=True):
    st.markdown("**Overbooking planner**")
    st.bar_chart(daily["safe overbooking"], alt="Rooms that can be overbooked per day with 90% confidence")
    st.caption("Rooms you can overbook per arrival day while staying 90% confident that at least that many "
               "bookings will cancel. Only valid because the probabilities are calibrated.")

st.subheader("Highest-risk bookings")
cols = ["arrival_date", "hotel", "p_cancel", "lead_time", "adr", "value", "deposit_type", "market_segment",
        "customer_type", "total_of_special_requests", "is_canceled"]
st.dataframe(d.nlargest(100, "at_risk")[cols], hide_index=True, column_config={
    "arrival_date": st.column_config.DateColumn("Arrival"),
    "p_cancel": st.column_config.ProgressColumn("Risk", format="percent", min_value=0, max_value=1),
    "value": st.column_config.NumberColumn("Value €", format="%.0f"),
    "is_canceled": st.column_config.CheckboxColumn("Actually cancelled"),
}, alt="Top 100 bookings by revenue at risk")
