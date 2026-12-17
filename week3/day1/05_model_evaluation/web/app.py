"""Model Arena · run from the chapter with python -m streamlit run web/app.py."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arena import SCORES, evaluate, load, train

st.set_page_config(page_title="Model Arena", page_icon="🏠")
st.caption("WEEK 3   /   CHAPTER 05   •   FICTIONAL HOMES")
st.title("Model Arena")
st.write("Which homes should we call about with a PKR 20 million budget?")
st.caption("Both models see floor area only. Same 28 training homes, same 8 validation homes. Ten new homes are reserved for the final check.")
homes = load()
models = train(homes)
locked = "choice" in st.session_state


def percent(value):
    return "N/A" if value is None else f"{value:.1%}"


def inspect(scores, rows):
    st.write("Read actual outcomes down the left and predicted decisions across the top.")
    matrix = pd.DataFrame({
        "Actual": ["Fits", "Over budget"],
        "Call": [scores["TP"], scores["FP"]],
        "Skip": [scores["FN"], scores["TN"]],
    })
    st.dataframe(matrix, hide_index=True)
    st.caption("TP = good call · FN = missed home · FP = false alarm · TN = correct skip")
    st.write(f"{scores['TP']} good calls from {scores['TP'] + scores['FP']} calls. "
             f"{scores['FN']} of {scores['TP'] + scores['FN']} affordable homes missed.")
    st.dataframe(rows[["home", "sqft", "price_m", "fits", "chance", "call", "result"]]
                 .assign(chance=rows.chance.map(percent)), hide_index=True)
    st.caption("price_m is in millions of PKR. 1 means Yes. 0 means No.")


goals = {
    "precision": "Make each call count",
    "recall": "Find as many affordable homes as possible",
    "f1": "Balance precision and recall",
    "accuracy": "Count all correct decisions equally",
}
goal = st.selectbox("Choose your goal", list(goals), index=2, disabled=locked,
                    format_func=lambda k: f"{k.title()} · {goals[k]}")
cutoff = st.slider("Call at or above this chance (%)", 5, 95, 50, 5, disabled=locked) / 100
st.subheader("Validation round")
results = {name: evaluate(model, homes, "validation", cutoff) for name, model in models.items()}
board = pd.DataFrame({"Measure": [key.title() for key in SCORES] + ["False alarms", "Misses"]})
for name, (scores, rows) in results.items():
    board[name] = [percent(scores[k]) for k in SCORES] + [str(scores["FP"]), str(scores["FN"])]
st.dataframe(board, hide_index=True)
values = {name: result[0][goal] for name, result in results.items()}
best = max(values.values())
leaders = [name for name in values if values[name] == best]
st.info(f"{goal.title()} · {percent(best)} · " +
        ("Tie. Compare mistakes before choosing." if len(leaders) > 1 else f"{leaders[0]} leads at this cutoff."))
st.download_button("Download validation comparison", board.assign(cutoff=cutoff, goal=goal).to_csv(index=False),
                   "validation.csv", "text/csv")
name = st.radio("Inspect a model and choose it for the final check", list(models), disabled=locked)
inspect(*results[name])


def lock(model_name, threshold, measure):
    st.session_state.choice = (model_name, threshold, measure)


st.button("Lock this selection and reveal ten test homes", on_click=lock,
          args=(name, cutoff, goal), disabled=locked, type="primary")
if locked:
    chosen, threshold, measure = st.session_state.choice
    scores, rows = evaluate(models[chosen], homes, "test", threshold)
    st.subheader(f"Final check · {chosen} at {threshold:.0%}")
    st.write(f"Chosen goal · {measure.title()}")
    for col, key in zip(st.columns(4), SCORES):
        col.metric(key.title(), percent(scores[key]))
    inspect(scores, rows)
    export = rows.assign(model=chosen, cutoff=threshold, goal=measure)
    st.download_button("Download test predictions", export.to_csv(index=False), "test.csv", "text/csv")
    st.caption("These ten examples are now seen. A new independent check needs fresh homes.")
st.caption("Small fictional sample for classroom use. This comparison cannot establish real market performance.")
