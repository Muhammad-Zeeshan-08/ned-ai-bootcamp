"""Inspect a small tree using fictional data only."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loanlens import FEATURES, accuracy, diagram, fit, load, trace

st.set_page_config(page_title="LoanLens", page_icon="🌳")
st.caption("WEEK 3   /   CHAPTER 04   •   MODEL EXPLAINER")
st.title("LoanLens")
st.write("How does a tree reproduce a fictional lender’s past Yes and No labels?")
st.info("Use invented cases only. A historical label says nothing about repayment or fairness. This exercise is unsuitable for lending decisions.")
cases = load()
locked = "final_depth" in st.session_state
depth = st.slider("Maximum questions on one path", 1, 4, 2, key="depth", disabled=locked)
model = fit(cases, depth)
left, right = st.columns(2)
for col, split in [(left, "train"), (right, "validation")]:
    n = (cases.split == split).sum()
    score = accuracy(model, cases, split)
    col.metric(f"{split.title()} accuracy · {n} cases", f"{score:.1%}")
st.caption("Compare depths before checking test results. Look for a tree that also gets new cases right.")
st.subheader("Trace a fictional case")
st.write("Both amounts are monthly. 20k means PKR 20,000.")
income = st.slider("Income · thousands of PKR", 40, 120, 90, 5)
debt = st.slider("Debt payments · thousands of PKR", 10, 40, 20, 5)
path, leaf, label = trace(model, income, debt)
st.metric("Predicted historical label", label)
for index, (_, question, answer) in enumerate(path, 1):
    st.write(f"{index}. {question} {'Yes' if answer else 'No'}")
st.graphviz_chart(diagram(model, path, leaf))
st.caption("Purple marks the path. The case counts come from training. Yes on an arrow means the comparison is true.")
train = cases[cases.split == "train"]
same = train[model.apply(train[FEATURES]) == leaf]
with st.expander("Which training cases led to this leaf?"):
    st.write(f"{same.recorded_yes.sum()} of {len(same)} labels were Yes. A tie goes to No.")
    st.dataframe(same.drop(columns="split"), hide_index=True)
    st.caption("A 1 represents a recorded Yes. Try changing one input. When does the path stay the same?")


def lock():
    st.session_state.final_depth = st.session_state.depth


st.button("Lock this depth and check eight test cases", disabled=locked, on_click=lock)
if locked:
    final = cases[cases.split == "test"].copy()
    final["predicted_yes"] = model.predict(final[FEATURES])
    final["correct"] = final.predicted_yes == final.recorded_yes
    final["depth"] = depth
    st.subheader(f"Final check · {final.correct.sum()} of 8 correct")
    st.dataframe(final, hide_index=True)
    st.download_button("Download test report", final.to_csv(index=False), "loanlens.csv", "text/csv")
    st.write("Discuss a mismatch. A new independent evaluation would require fresh cases.")
