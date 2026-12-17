"""Run with python -m streamlit run web/app.py from Chapter 09."""
from pathlib import Path
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tuner import load_pool, search, final_check

st.set_page_config(page_title="Model Tuner", page_icon="🏠", layout="wide")
st.caption("WEEK 3   /   DAY 2   /   CHAPTER 09")
st.title("Model Tuner")
st.write("Which homes should a nearest-neighbour model use to estimate an asking price?")
st.caption("Fictional listings · size, distance to the centre and building age · all errors in millions of PKR")
pool = load_pool()
locked = "final_result" in st.session_state
left, middle, right = st.columns(3)
folds = left.selectbox("Folds", [3, 4, 5], disabled=locked)
counts = middle.multiselect("Number of neighbours", [1, 2, 3, 5, 7, 9], [1, 3, 5], disabled=locked)
weights = right.multiselect("Weighting rules", ["uniform", "distance"], ["uniform", "distance"], disabled=locked)
if not counts or not weights:
    st.warning("Choose a neighbour count and a weighting rule.")
    st.stop()
st.write("Uniform gives each neighbour an equal say. Distance gives closer homes more say.")
total = len(counts) * len(weights)
sample = st.toggle("Try a random sample of settings", disabled=locked)
budget, seed = None, 12
if sample:
    budget = st.selectbox("Combinations to try", range(1, total + 1), index=min(1, total-1), disabled=locked)
    seed = st.selectbox("Search seed", [12, 7, 42], disabled=locked)
    st.caption("Changing the seed redraws the settings. Every candidate still sees the same folds.")
trials = budget or total
st.info(f"{trials} of {total} combinations × {folds} folds = {trials*folds} candidate fits, "
        "followed by one refit. The median baseline runs separately on the same folds.")


@st.cache_data(show_spinner=False)
def run_search(data, counts, weights, folds, budget, seed):
    return search(data, counts, weights, folds, budget, seed)


experiment, board, baseline, splits = run_search(pool, counts, weights, folds, budget, seed)
st.subheader("1 · Inspect a round")
number = st.radio("Validation fold", list(range(1, folds + 1)), horizontal=True)
training, checking = splits[number - 1]
st.write(f"Fit on {len(training)} homes. Check on {len(checking)}. Learn the scale from training only.")
with st.expander("See the home IDs for this round"):
    st.write("Training · " + ", ".join(pool.home.iloc[training]))
    st.write("Validation · " + ", ".join(pool.home.iloc[checking]))
st.subheader("2 · Compare settings on the same folds")
best = board.iloc[0]
a, b, c = st.columns(3)
a.metric("Median baseline MAE", f"{baseline:.3f}")
b.metric("Best mean validation MAE", f"{best['Mean MAE']:.3f}")
c.metric("Winning setting", f"{best.Neighbours} · {best.Weights}")
st.dataframe(board.round(4), hide_index=True)
st.caption("Mean MAE averages the validation folds. Lower wins. Spread is the standard deviation of the fold errors. Small differences in rank can be fragile.")
with st.expander("Is the model underfitting or overfitting?"):
    st.write("Training MAE measures practice mistakes. Mean MAE measures mistakes on the held-out folds. "
             "Compare these numbers with the baseline and with other settings.")
    st.write("Underfitting · Large misses in both columns can mean the rule is too simple. "
             "The median baseline ignores size, distance and age.")
    st.write("Overfitting · A very low training error alongside worse validation results than a simpler model "
             "can signal memorization. Compare one uniform neighbour with three uniform neighbours.")
    st.caption("A training home can find itself at distance zero. This can also give distance weighting zero training error. "
               "A gap alone does not prove overfitting. Compare validation scores.")
st.download_button("Download fold results", board.to_csv(index=False), "tuning.csv", "text/csv")
st.subheader("3 · Check the refitted model")
st.write(f"{type(experiment).__name__} fitted the winning pipeline again using all 60 development homes. Twelve other homes are reserved for the final check.")
if st.button("Lock settings and check 12 unseen homes", type="primary", disabled=locked):
    st.session_state.final_result = final_check(experiment)
    st.rerun()
if locked:
    error, report = st.session_state.final_result
    st.metric("Final test MAE", f"PKR {error:.3f} million")
    report = report.sort_values("absolute_error", ascending=False)
    st.dataframe(report.round(3), hide_index=True)
    st.download_button("Download final predictions", report.to_csv(index=False), "final.csv", "text/csv")
    st.caption("Biggest misses first. If you change the model after seeing these results, reserve fresh data for another independent check.")
