import streamlit as st

st.set_page_config(page_title="Hotel cancellation risk manager", page_icon=":material/hotel:", layout="wide")

with st.sidebar:
    st.subheader("Business costs")
    st.number_input("Cost of a missed cancellation (€)", 1.0, 5000.0, 100.0, step=10.0, key="cost_fn",
                    help="Revenue lost when a room cancels and we did nothing (empty room, last-minute discount).")
    st.number_input("Cost of an unnecessary action (€)", 1.0, 5000.0, 20.0, step=5.0, key="cost_fp",
                    help="Cost of contacting / offering an incentive to a guest who would have come anyway.")
    fn, fp = st.session_state.cost_fn, st.session_state.cost_fp
    st.caption(f"Act on bookings with risk ≥ **{fp / (fp + fn):.0%}**")

page = st.navigation([
    st.Page("app_pages/predict.py", title="Booking risk", icon=":material/person_search:"),
    st.Page("app_pages/batch.py", title="Batch scoring", icon=":material/upload_file:"),
    st.Page("app_pages/dashboard.py", title="Reservations dashboard", icon=":material/dashboard:"),
    st.Page("app_pages/model_card.py", title="Model card", icon=":material/fact_check:"),
])
page.run()
