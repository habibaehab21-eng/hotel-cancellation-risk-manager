import numpy as np
import pandas as pd
import streamlit as st

from src.app_common import PRETTY, explain_one, load_bundle, risk_band, score, threshold
from src.features import MONTHS

b = load_bundle()
cats = b["schema"]["categorical"]


def pick(label, col, default):
    opts = cats[col]
    return st.selectbox(label, opts, index=opts.index(default) if default in opts else 0, key=f"in_{col}")


st.title("Booking cancellation risk")
st.caption("Enter what is known when the booking is made. Nothing from check-in is used.")

with st.form("booking"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Stay**")
        hotel = pick("Hotel", "hotel", "City Hotel")
        month = st.selectbox("Arrival month", MONTHS, index=6)
        day = st.number_input("Arrival day of month", 1, 31, 15)
        lead = st.number_input("Lead time (days between booking and arrival)", 0, 800, 60)
        wk_end = st.number_input("Weekend nights", 0, 30, 1)
        wk = st.number_input("Week nights", 0, 60, 2)
    with c2:
        st.markdown("**Guests and price**")
        adults = st.number_input("Adults", 0, 10, 2)
        children = st.number_input("Children", 0, 10, 0)
        babies = st.number_input("Babies", 0, 10, 0)
        adr = st.number_input("Average daily rate (€)", 0.0, 1000.0, 100.0, step=5.0)
        meal = pick("Meal plan", "meal", "BB")
        room = pick("Reserved room type", "reserved_room_type", "A")
        requests = st.number_input("Special requests", 0, 5, 0)
    with c3:
        st.markdown("**Channel and history**")
        segment = pick("Market segment", "market_segment", "Online TA")
        channel = pick("Distribution channel", "distribution_channel", "TA/TO")
        deposit = pick("Deposit type", "deposit_type", "No Deposit")
        ctype = pick("Customer type", "customer_type", "Transient")
        agent = pick("Agent ID ('none' = no agent)", "agent", "9")
        company = pick("Booked through a company", "has_company", "no")
        repeated = st.toggle("Repeat guest")
        prev_c = st.number_input("Previous cancellations", 0, 30, 0)
        prev_ok = st.number_input("Previous stays (not cancelled)", 0, 80, 0)
        wait = st.number_input("Days on waiting list", 0, 400, 0)
    submitted = st.form_submit_button("Assess risk", type="primary", icon=":material/analytics:")

if not submitted and "last_booking" not in st.session_state:
    st.info("Fill in the booking and press **Assess risk**.", icon=":material/info:")
    st.stop()

if submitted:
    st.session_state.last_booking = pd.DataFrame([{
        "hotel": hotel, "arrival_date_month": month, "arrival_date_day_of_month": day, "lead_time": lead,
        "stays_in_weekend_nights": wk_end, "stays_in_week_nights": wk, "adults": adults, "children": children,
        "babies": babies, "adr": adr, "meal": meal, "reserved_room_type": room, "total_of_special_requests": requests,
        "market_segment": segment, "distribution_channel": channel, "deposit_type": deposit, "customer_type": ctype,
        "agent": agent, "has_company": company, "is_repeated_guest": int(repeated),
        "previous_cancellations": prev_c, "previous_bookings_not_canceled": prev_ok, "days_in_waiting_list": wait}])
row = st.session_state.last_booking

p, problems = score(row)
if problems:
    for msg in problems:
        st.error(msg, icon=":material/error:")
    st.stop()
if row.stays_in_weekend_nights.iloc[0] + row.stays_in_week_nights.iloc[0] == 0:
    st.warning("0-night (day-use) bookings are rare in the training data, so treat this score with care.")

p, thr = float(p[0]), threshold()
band, color = risk_band(p, thr)
nights = int(row.stays_in_weekend_nights.iloc[0] + row.stays_in_week_nights.iloc[0])
value = float(row.adr.iloc[0]) * nights

st.divider()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Cancel risk", f"{p:.0%}", border=True, height="stretch",
          help="Calibrated: among past bookings scored like this, about this share cancelled.")
k2.metric("Risk band", band, border=True, height="stretch")
k3.metric("Booking value", f"€{value:,.0f}", border=True, height="stretch")
k4.metric("Expected revenue at risk", f"€{p * value:,.0f}", border=True, height="stretch")

if p >= thr:
    st.markdown(f":{color}[**Recommended action:**] risk {p:.0%} is above your action threshold {thr:.0%}. "
                "Send a confirmation reminder, offer a small prepayment discount, or count this room in the "
                "overbooking buffer.")
else:
    st.markdown(f":green[**No action needed:**] risk {p:.0%} is below your action threshold {thr:.0%}.")
if row.deposit_type.iloc[0] == "Non Refund":
    st.caption(":material/warning: In this dataset most Non Refund bookings were bulk tour-operator blocks that "
               "got cancelled, so the model scores them very high. Check before acting.")

left, right = st.columns([1, 1])
with left:
    st.subheader("Why this score")
    drivers = explain_one(row)
    top = drivers.head(8)
    chart = pd.DataFrame({"raises risk": top.clip(lower=0), "lowers risk": top.clip(upper=0)})
    st.bar_chart(chart, horizontal=True, sort=False, stack=True, color=["#d62728", "#1f77b4"],
                 y_label="", x_label="impact on log-odds",
                 alt="Top factors pushing this booking's cancellation risk up or down")

    def label(name):
        col = next((c for c, p in PRETTY.items() if p == name and c in row.columns), None)
        return f"{name} ({row[col].iloc[0]})" if col else name

    up = [label(k) for k, v in top.items() if v > 0][:3]
    down = [label(k) for k, v in top.items() if v < 0][:3]
    st.markdown(f"**Raising risk:** {', '.join(up) or 'nothing notable'}  \n"
                f"**Lowering risk:** {', '.join(down) or 'nothing notable'}")
    st.caption("SHAP values of the underlying model, one-hot columns merged back into the original field.")

with right:
    st.subheader("What if")
    lever = st.segmented_control("Vary", ["Lead time", "Price per night"], default="Lead time")
    if lever == "Price per night":
        grid = np.linspace(20, 400, 40)
        what = pd.concat([row.assign(adr=v) for v in grid])
        x = "price per night (€)"
    else:
        grid = np.arange(0, 400, 10)
        what = pd.concat([row.assign(lead_time=v) for v in grid])
        x = "lead time (days)"
    probs, _ = score(what)
    curve = pd.DataFrame({x: grid, "cancellation probability": probs})
    st.line_chart(curve, x=x, y="cancellation probability",
                  alt=f"Cancellation probability as {x} changes, other fields fixed")
    st.caption("Associations learned from history, not causal effects: changing the price will not by itself "
               "make this guest arrive.")
