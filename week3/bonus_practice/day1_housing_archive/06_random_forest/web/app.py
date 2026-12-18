"""Run with python -m streamlit run web/app.py from Chapter 06."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homevote import FEATURES, evaluate, load, train, votes

st.set_page_config(page_title="HomeVote", page_icon="🌳")
st.caption("WEEK 3   /   CHAPTER 06   •   FICTIONAL KARACHI LISTINGS")
st.title("HomeVote")
st.write("Would a forest and a single tree both call about this home?")
st.caption("Budget · PKR 20 million (2 crore). All examples are invented for class.")
homes = load()
locked = "locked_model" in st.session_state
count = st.select_slider("Number of trees in the forest", options=[3, 5, 9, 15],
                         value=5, disabled=locked)
single, forest = train(homes, count)
left, right = st.columns(2)
size = st.slider("Floor area in square feet", 600, 1800, 1050, 50)
distance = left.slider("Distance to centre in km", 1, 18, 6)
age = right.slider("Building age in years", 0, 25, 10)
home = pd.DataFrame([[size, distance, age]], columns=FEATURES)
details = votes(forest, home)
models = {"Single tree": single, "Random forest": forest}

for col, (name, model) in zip(st.columns(2), models.items()):
    share = model.predict_proba(home)[0, 1]
    decision = "Call" if model.predict(home)[0] else "Skip"
    col.metric(name, f"{decision} · {share:.1%}")
st.caption("The percentage is the model’s estimated Yes share. We call above 50%. Ties go to Skip.")
st.subheader("How the trees voted")
yes = (details.label == "Call").sum()
st.write(f"Counting labels gives {yes} Call and {count - yes} Skip. "
         f"The forest averages all {count} Yes shares to get {details.yes_share.mean():.1%}.")
st.dataframe(details.assign(yes_share=details.yes_share.map("{:.1%}".format)), hide_index=True)
st.download_button("Download tree votes", details.assign(sqft=size, distance_km=distance,
                   age_years=age).to_csv(index=False), "tree-votes.csv", "text/csv")

with st.expander("Trace one tree back to its training sample"):
    number = st.selectbox("Inspect tree", list(range(1, count + 1)))
    tree = forest.estimators_[number - 1]
    sample = forest.estimators_samples_[number - 1]
    training = homes[homes.split == "train"].iloc[sample]
    st.write(f"{len(sample)} draws · {len(set(sample))} distinct homes. Repeated draws count again.")
    st.write("First ten draws · " + ", ".join(training.home.head(10)))
    inputs = home.to_numpy()
    leaf = tree.apply(inputs)[0]
    for node in tree.decision_path(inputs).indices:
        if node == leaf:
            continue
        f = tree.tree_.feature[node]
        limit = tree.tree_.threshold[node]
        answer = "Yes" if inputs[0, f] <= limit else "No"
        st.write(f"{FEATURES[f]} · {inputs[0, f]} ≤ {limit:g}? {answer}")
    at_leaf = training[tree.apply(training[FEATURES].to_numpy()) == leaf]
    st.write(f"Of {len(at_leaf)} draws reaching this leaf, {at_leaf.fits.sum()} fit the budget.")
    st.dataframe(at_leaf.drop(columns="split"), hide_index=True)

st.subheader("Does the forest help?")
st.write("Both models train on the same pool of 72 homes. Compare them on 20 validation homes. "
         "The sliders above change your example, while the validation homes stay fixed.")
scores = {name: evaluate(model, homes, "validation")[0] for name, model in models.items()}
board = pd.DataFrame(scores)
st.dataframe(board.map(lambda p: f"{p:.1%}" if pd.notna(p) else "N/A"))
st.caption("Choose using validation F1. It balances finding affordable homes with making worthwhile calls.")
selected = st.radio("Model for the final check", list(models), index=1, disabled=locked)


def lock(name, trees):
    st.session_state.locked_model = (name, trees)


st.button("Lock choice and check 20 unseen homes", type="primary", disabled=locked,
          on_click=lock, args=(selected, count))
if locked:
    name, trees = st.session_state.locked_model
    measures, report = evaluate(models[name], homes, "test")
    st.subheader(f"Final check · {name}")
    for col, (metric, value) in zip(st.columns(4), measures.items()):
        col.metric(metric, f"{value:.1%}" if pd.notna(value) else "N/A")
    report = report.assign(model=name, trees=trees if name == "Random forest" else 1)
    report = report.sort_values("correct")
    st.write("Mistakes first. A 1 in fits means affordable. A 1 in call means shortlisted.")
    st.dataframe(report.round(3), hide_index=True)
    st.download_button("Download final report", report.to_csv(index=False), "homevote.csv", "text/csv")
    st.caption("Use new examples for another independent check. This small sample cannot establish market accuracy.")
