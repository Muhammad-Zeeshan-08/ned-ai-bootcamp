"""Run with streamlit run web/app.py from this chapter."""
from pathlib import Path
import sys
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detective import CLUES, DATA, audit, compare, leak_demo, mae

st.set_page_config(page_title="Leakage Detective", page_icon="🔎")
st.caption("WEEK 3   /   CHAPTER 01   •   PRACTICE DATA")
st.title("Leakage Detective")
st.write("A seller has left the price blank. Which clues can you use to estimate it?")
with st.form("audit"):
    features = st.multiselect("Select everything you would allow", list(CLUES), default=["Floor area"])
    check = st.form_submit_button("Check my clues", type="primary")
if check:
    if not features:
        st.session_state.pop("checked", None)
        st.warning("Pick at least one clue.")
    else:
        st.session_state.checked = features
if "checked" not in st.session_state:
    st.stop()
selected = st.session_state.checked
st.subheader("Your last audit")
for name in selected:
    safe, reason = CLUES[name]
    (st.success if safe else st.error)(f"{name} · {reason}")
if audit(selected):
    st.write("We’ll leave the leaking fields out of both usable rules.")
homes = pd.read_csv(DATA)
rows = compare(homes)
st.subheader("Would you trust a perfect score?")
st.write("Using four training examples, we learned a middle price and an average price per square foot. Check both on E and F. All prices are millions of PKR.")
if st.toggle("Reveal the cheating shortcut"):
    rows["shortcut"] = leak_demo(rows)
    st.warning("Price per sq ft × size reconstructs the recorded price. The shortcut has already seen the answer.")
st.dataframe(rows.round(3), hide_index=True)
st.caption("Mean absolute error (MAE) is the average size of the mistakes. Smaller is better.")
for col, name in zip(st.columns(len(rows.columns[3:])), rows.columns[3:]):
    col.metric(name.replace("_", " ").title() + " MAE", f"{mae(rows, name):.3f} M")
st.download_button("Download validation evidence", rows.to_csv(index=False), "audit.csv", "text/csv")
if st.button("Select the lower honest MAE and check the test set"):
    st.session_state.finished = True
if st.session_state.get("finished"):
    winner = min(["baseline", "size_rule"], key=lambda name: mae(rows, name))
    final = compare(homes, "test")
    st.info(f"Validation selected {winner.replace('_', ' ')}. Test MAE on G and H is PKR {mae(final, winner):.3f} million. Two homes are too few to judge a real market.")
    st.dataframe(final[["id", "price_m", winner]].round(3), hide_index=True)
