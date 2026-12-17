"""Run python train.py, then python -m streamlit run web/app.py."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segments import segments
from service import FILE, ROOT, load, predict, read_batch
from train import DATA, split

st.set_page_config(page_title="ChurnGuard", page_icon="📶", layout="wide")
st.markdown("""<style>
.block-container {max-width:1200px;padding-top:2.4rem}
.banner {padding:24px 30px;border-radius:22px;color:white;background:linear-gradient(110deg,#142541,#244c65 65%,#14756d)}
.banner h1 {color:white;padding:.2rem 0;letter-spacing:-.05em}
.banner small {color:#9bf0d8;letter-spacing:.14em;font-weight:700}
[data-testid=stMetric]{border:1px solid #8595ad55;border-radius:16px;padding:12px 18px}
</style>
<div class="banner"><small>TELECOM &nbsp; / &nbsp; RETENTION LAB</small>
<h1>ChurnGuard</h1>Who might cancel in the next 30 days?</div>""", unsafe_allow_html=True)
st.caption("Synthetic data · 10,000 fictional accounts · for learning only")
if not FILE.exists():
    st.info("Run python train.py in the project folder, then refresh.")
    st.stop()

folder = FILE.parent
report = json.loads((folder / "results.json").read_text())
if (report["recipe"] != hashlib.sha256((ROOT / "workshop.py").read_bytes()).hexdigest()
        or report["digest"] != hashlib.sha256(DATA.read_bytes()).hexdigest()):
    st.warning("Inputs changed. Stop the app, run python train.py again and restart Streamlit.")
    st.stop()
bundle = load()
scores = pd.read_csv(folder / "validation.csv")
train, _, _ = split(pd.read_csv(DATA))
name, cut = bundle["name"], bundle["threshold"]
stage = "Final" if report["test"] else "Practice"
st.caption(f"{stage} run   ·   {name}   ·   Review threshold {cut:.0%}   ·   Seed 42")
page = st.radio("Workspace", ["Overview", "Compare", "Score one", "Batch", "Audit", "Segments"],
                horizontal=True, label_visibility="collapsed")


def matrix(row):
    st.dataframe(pd.DataFrame({"Actual": ["Cancelled", "Stayed"],
                              "Review": [int(row["tp"]), int(row["fp"])],
                              "No review": [int(row["fn"]), int(row["tn"])]}), hide_index=True)
    st.write(f"Found **{int(row['tp'])}** cancellations, missed **{int(row['fn'])}** "
             f"and raised **{int(row['fp'])}** false alarms.")


if page == "Overview":
    st.subheader("What does the support team see?")
    st.write("Churn means a customer cancels. Start with the training accounts. "
             "Would a rule that always predicts ‘stays’ look accurate?")
    a, b, c = st.columns(3)
    a.metric("Training accounts", f"{len(train):,}")
    b.metric("Cancelled", f"{train.churn.mean():.1%}")
    c.metric("Always stays · accuracy", f"{1-train.churn.mean():.1%}")
    st.info("That rule finds zero cancellations. Open Compare to see what a trained model adds.")
    a, b = st.columns(2)
    for column, label, field in [(a, "Contract", "contract"), (b, "Support tickets", "tickets")]:
        column.markdown(f"**{label} · cancelled (%)**")
        rates = train.groupby(field).churn.agg(["mean", "size"])
        column.bar_chart((rates["mean"]*100).rename("Cancelled %"), color="#14796f", height=220)
        column.caption("Group sizes · " + " / ".join(f"{i} ({n})" for i, n in rates["size"].items()))
    st.caption("Small groups can produce unstable rates. An association cannot explain a cancellation.")
    with st.expander("Inspect the snapshot and the leakage trap"):
        st.write("Closure reason appears after cancellation. Using it would give away the answer. "
                 "The pipeline also excludes account ID, region and churn.")
        st.dataframe(train.head(10), hide_index=True)

elif page == "Compare":
    st.subheader("How many customers would we review?")
    st.write("Explore 2,000 validation accounts. This slider changes the comparison only. "
             "The saved model and its test results stay fixed.")
    pct = st.slider("Review when risk reaches (%)", 10, 90, int(cut*100), 5)
    compare = scores[scores.threshold.round(2) == pct/100]
    st.dataframe(compare[["name", "accuracy", "precision", "recall", "f1", "flagged"]].round(3),
                 hide_index=True)
    chosen = st.selectbox("Inspect a model", compare.name.tolist(), index=compare.name.tolist().index(name))
    curve = scores[scores.name == chosen].set_index("threshold")
    a, b = st.columns(2)
    with a:
        st.markdown("**Threshold vs precision and recall**")
        st.line_chart(curve[["precision", "recall"]], color=["#167669", "#da6b28"], height=240)
    with b:
        st.markdown("**Confusion matrix · validation**")
        matrix(compare[compare.name == chosen].iloc[0])
    st.caption("Precision asks how many flagged people cancelled. Recall asks how many cancellations we found. "
               "F1 balances both. An empty review list gets precision 0 by convention.")
    st.write("Best training settings from three folds", report["settings"])
    st.download_button("Download validation sweep", (folder / "validation.csv").read_bytes(), "validation.csv")

elif page == "Score one":
    st.subheader("Try a customer scenario")
    st.caption("Change one input at a time. Scores estimate risk and cannot show what would persuade someone to stay.")
    a, b, c = st.columns(3)
    row = dict(tenure_months=a.slider("Months with us", 1, 72, 4),
               monthly_pkr=b.number_input("Monthly fee · PKR", 600, 4000, 3600),
               contract=c.selectbox("Contract", ["Monthly", "Annual", "Two-year"]),
               autopay=a.selectbox("Autopay", ["No", "Yes"]),
               tickets=b.slider("Tickets in 30 days", 0, 10, 5),
               previous_gb=c.slider("Previous 30 days · GB", 0, 150, 70),
               current_gb=c.slider("Latest 30 days · GB", 0, 150, 18))
    result = predict(bundle, pd.DataFrame([row])).iloc[0]
    a.metric("Model score", f"{result.risk:.1%}")
    b.metric("Suggested queue", "Review" if result.review else "No review")
    st.progress(float(result.risk))
    st.caption(f"Review at {cut:.0%} or higher. Use this for a simulated support check only.")

elif page == "Batch":
    st.subheader("Prepare a review list")
    st.write("Use fictional accounts only. Upload up to 1,000 rows without IDs, names or outcomes. "
             "Row numbers refer to the original order, starting at 1.")
    sample = ROOT / "data/new_accounts.csv"
    st.download_button("Download input template", sample.read_bytes(), "new_accounts.csv")
    upload = st.file_uploader("CSV batch · leave empty for three examples", type="csv")
    try:
        inputs = read_batch(upload if upload is not None else sample)
        results = predict(bundle, inputs)
    except (ValueError, UnicodeError) as exc:
        st.error(str(exc))
        st.stop()
    st.success(f"{len(results)} scored · {results.review.sum()} for review")
    st.dataframe(results.sort_values("risk", ascending=False), hide_index=True)
    st.download_button("Download scores", results.to_csv(index=False), "scores.csv", "text/csv")
    st.caption(f"Monthly contracts · batch {inputs.contract.eq('Monthly').mean():.1%} "
               f"vs training {report['monthly_share']:.1%}. A changed mix alone cannot tell us the new error rate.")

elif page == "Audit":
    st.subheader("Which clues influence the model?")
    st.bar_chart(pd.Series(report["importance"], name="F1 drop"), horizontal=True, color="#14796f", height=230)
    st.caption("Average validation F1 drop after five shuffles per raw input. Usage changes also affect "
               "the derived usage feature. Related clues can substitute for one another.")
    if not report["test"]:
        st.info("Test set closed. Document your choice, then run python train.py --final once and refresh.")
        st.stop()
    st.subheader("Locked test · 2,000 unseen accounts")
    t = report["test"]
    for col, key in zip(st.columns(4), ["accuracy", "precision", "recall", "f1"]):
        col.metric(key.upper(), f"{t[key]:.3f}")
    matrix(t)
    st.markdown("**Do we miss more cancellations in one region?**")
    groups = pd.DataFrame(report["groups"]).T
    groups["churners"] = groups.tp + groups.fn
    st.dataframe(groups[["count", "churners", "recall", "fp", "fn"]].round(3))
    st.caption("Compare sample sizes and investigate differences. This check cannot establish fairness.")
    with st.expander("Investigate mistakes"):
        st.write("Churn 0 with review means a false alarm. Churn 1 without review means a miss.")
        st.dataframe(pd.read_csv(folder / "errors.csv"), hide_index=True)
    card = (folder / "model-card.md").read_text()
    with st.expander("Read model card"):
        st.markdown(card)
    st.download_button("Download model card", card, "model-card.md", "text/markdown")

else:
    st.subheader("Can we find groups without churn labels?")
    k = st.slider("K · number of groups", 2, 6, 3)
    profile, silhouette = segments(train, k)
    st.metric("Sample silhouette", f"{silhouette:.3f}")
    st.dataframe(profile)
    st.write("K-Means compares scaled tenure, ticket counts and usage. Values above are group averages "
             "in original units. Compare nearby K values. Higher silhouette suggests better separation. "
             "Group IDs have no ranking and never enter the churn model.")
