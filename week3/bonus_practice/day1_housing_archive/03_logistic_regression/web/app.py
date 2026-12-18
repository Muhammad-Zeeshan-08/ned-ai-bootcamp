"""Run with python -m streamlit run web/app.py from Chapter 03."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budget import chance, load, report, train_model

st.set_page_config(page_title="BudgetCheck", page_icon="🏡")
st.caption("WEEK 3   /   CHAPTER 03   •   FICTIONAL KARACHI LISTINGS")
st.title("BudgetCheck")
st.write("The seller hasn’t shared a price yet. Should you call about this home?")
st.caption("Fixed budget · PKR 20 million (2 crore) · One clue, floor area")
homes = load()
model = train_model(homes)
locked = "locked_cutoff" in st.session_state
size = st.slider("Floor area in square feet", 600, 1800, 1100, 50)
threshold = st.slider("Shortlist if the chance is at least (%)", 10, 90, 50, 5,
                      disabled=locked, key="cutoff") / 100
p = chance(model, [size])[0]
left, right = st.columns(2)
left.metric("Estimated chance of fitting", f"{p:.1%}")
right.metric("Plan", "Call" if p >= threshold else "Skip")
st.progress(float(p))
st.caption("The bar shows the model’s estimate. Moving the cutoff changes the decision rule.")
with st.expander("Where did the estimate come from?"):
    st.write("Each training home at or below 20 million got a 1. Logistic regression learned from these 28 labels and sizes.")
    st.dataframe(homes[homes.split == "train"].groupby("sqft").within_budget.agg(["sum", "count", "mean"])
                 .rename(columns={"sum":"Within budget", "count":"Homes", "mean":"Share"}))
    steps = (size - 1200) / 200
    score = model.coef_[0, 0] * steps + model.intercept_[0]
    st.write(f"Size steps = ({size} − 1,200) ÷ 200 = {steps:g}. "
             f"Score ≈ {model.coef_[0, 0]:.3f} × {steps:g} = {score:.3f}. "
             f"The sigmoid converts this to {p:.1%}.")


def show_report(rows, name):
    cols = st.columns(3)
    cols[0].metric("Calls", int(rows.shortlist.sum()))
    cols[1].metric("False alarms", int((rows.result == "False alarm").sum()))
    cols[2].metric("Misses", int((rows.result == "Miss").sum()))
    st.write(f"{(rows.result == 'Correct').sum()} of 8 decisions correct.")
    st.dataframe(rows.assign(chance=rows.chance.map("{:.1%}".format)), hide_index=True)
    st.caption("price_m is millions of PKR. A 1 means within budget or shortlisted. A 0 means no.")
    export = rows.assign(threshold=threshold)
    st.download_button(f"Download {name} report", export.to_csv(index=False),
                       f"budgetcheck-{name}.csv", "text/csv")


st.subheader("Practise on eight validation homes")
st.write("A false alarm costs you a call. A miss means skipping a home you could afford. Try 30% and 80% before deciding.")
show_report(report(model, homes, "validation", threshold), "validation")


def lock():
    st.session_state.locked_cutoff = st.session_state.cutoff / 100


st.button("Lock cutoff and check eight unseen homes", disabled=locked, on_click=lock, type="primary")
if locked:
    chosen = st.session_state.locked_cutoff
    st.subheader(f"Final check at {chosen:.0%}")
    show_report(report(model, homes, "test", chosen), "test")
    st.info("This cutoff is fixed for the session. Use fresh examples for another independent test.")
st.caption("Classroom exercise only. Size leaves out location and condition. These small fictional samples cannot establish real market probabilities.")
