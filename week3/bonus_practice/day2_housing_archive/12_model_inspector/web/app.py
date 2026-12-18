"""Run python 01_prepare.py then python -m streamlit run web/app.py."""
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspector import AUDIT, FILE, REPEATS, by_area, card, fingerprint, importance, inspect_rows, monitor

st.set_page_config(page_title="Model Inspector", page_icon="🔎", layout="wide")
st.caption("WEEK 3   /   DAY 2   /   CHAPTER 12")
st.title("Model Inspector")
st.write("How far off is our price estimate, and who gets the largest misses?")
st.caption("36 fictional training homes · 12 separate audit homes · all amounts in millions of PKR")
if not FILE.exists():
    st.info("Run python 01_prepare.py from the Chapter 12 folder, then refresh this page.")
    st.stop()

# Use a fixed trusted local path. Visitors never upload executable artifacts.
bundle = joblib.load(FILE)
homes = pd.read_csv(AUDIT)
rows = inspect_rows(bundle["pipeline"], homes)
groups = by_area(rows)
mae = rows.miss_m.mean()
a, b, c = st.columns(3)
a.metric("Mean absolute error", f"{mae:.2f} M")
b.metric("Largest single miss", f"{rows.miss_m.max():.2f} M")
c.metric("Largest area average", groups.mae_m.idxmax())
st.caption("Subtract the estimate from the actual price, ignore the sign and average the misses. Smaller is better.")
with st.expander("See all twelve estimates and their errors"):
    st.dataframe(rows.sort_values("miss_m", ascending=False).round(3), hide_index=True)

st.subheader("1 · Can you repeat the feature shuffle?")
seed = st.slider("Shuffle seed", 0, 99, 7)
scores = importance(bundle["pipeline"], homes, seed)
st.write(f"Shuffle one column {REPEATS} times while keeping actual prices in place. "
         "A longer positive bar means the model missed by more when that clue was scrambled.")
a, b = st.columns(2)
a.bar_chart(scores.extra_mae_m, horizontal=True, color="#6442dc", height=210)
b.dataframe(scores.round(3))
b.caption("extra_mae_m is the average added error. shuffle_sd_m shows how much it varies across shuffles.")
st.info("Move the seed, then return to 7. Only the shuffle changes. Related clues like bedrooms and size "
        "can substitute for each other. Importance cannot establish cause.")

st.subheader("2 · Who gets the larger errors?")
a, b = st.columns(2)
a.bar_chart(groups.mae_m, color="#128477", height=200)
b.dataframe(groups.round(3))
b.write("Only four homes per area. A gap deserves investigation. Check whether size, price range "
        "or missing examples explain it before making a fairness claim.")
st.subheader("3 · What changed this month?")
st.caption("Simulation only · repeat each large listing twice more or change the actual prices. Predictions stay fixed.")
large = st.toggle("More large homes (at least 1,200 sq ft)")
shift = st.slider("Add to each actual price · million PKR", 0, 10, 0)
known = st.toggle("Actual prices have arrived", value=True)
report = monitor(rows, large, shift)
a, b = st.columns(2)
old, new = report.iloc[0], report.iloc[1]
a.metric("Large homes", f"{new.large_pct:.1f}%", f"{new.large_pct-old.large_pct:+.1f} percentage points", delta_color="off")
b.metric("Current MAE", f"{new.mae_m:.2f} M" if known else "Unknown",
         f"{new.mae_m-mae:+.2f} M" if known else None, delta_color="inverse")
if not known:
    report.loc["Simulation", "mae_m"] = float("nan")
st.dataframe(report.round(3))
st.write("The size mix changed." if large else "The size mix stayed the same.",
         ("Compare MAE to see whether the errors grew or shrank." if known else
          "Wait for actual prices before judging current performance."))
st.caption("Repeated rows change the mix without supplying independent evidence. This is a demonstration, not a drift test.")

st.subheader("4 · Explain the result")
st.write("The model card records the original audit, its limits and the seed. Simulated batches stay out of the report.")
report_md = card(bundle, rows, scores, seed, fingerprint(AUDIT))
with st.expander("Read the model card"):
    st.markdown(report_md)
st.download_button("Download model card", report_md, f"model-card-{seed}.md", "text/markdown")
st.download_button("Download audit rows", rows.to_csv(index=False), "audit-results.csv", "text/csv")
