"""Run with python -m streamlit run web/app.py in this chapter."""
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shopper import DATA, FEATURES, diagnostics, fit, max_groups, validate

st.set_page_config(page_title="ShopperIQ", page_icon="🛍️", layout="wide")
st.caption("WEEK 3   /   CHAPTER 08   •   CUSTOMER SEGMENTATION")
st.title("ShopperIQ")
st.write("Which shoppers bought in similar ways over the last 90 days?")
st.caption("Use the fictional sample or anonymous customer IDs. One row per shopper with at least one order.")
with st.expander("Use my own CSV"):
    st.write("shopper_id · anonymous code. days_since_order · 0 means today. orders · purchase count. spend_pkr · total rupees.")
    st.download_button("Download example CSV", DATA.read_bytes(), "shoppers.csv", "text/csv")
    upload = st.file_uploader("Choose a CSV with the same columns", type="csv")


@st.cache_data(show_spinner=False, max_entries=8)
def sweep(data, scaled):
    return diagnostics(data, scaled)


try:
    people = validate(pd.read_csv(upload if upload is not None else DATA, dtype={"shopper_id": str}))
    left, middle, right = st.columns([2, 1, 2])
    limit = max_groups(people)
    k = left.slider("Number of groups (K)", 2, limit, min(3, limit)) if limit > 2 else 2
    if limit == 2:
        left.caption("Only K = 2 is available for this sample.")
    scaled = middle.toggle("Standardize features", value=True)
    axes = {"Orders": "orders", "Days since last order": "days_since_order", "Spend (PKR)": "spend_pkr"}
    x_axis = right.selectbox("Horizontal axis", list(axes))
    y_axis = right.selectbox("Vertical axis", [item for item in reversed(axes) if item != x_axis])
    tagged, profiles, inertia, silhouette = fit(people, k, scaled)
    curve = sweep(people[FEATURES], scaled)
except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
    st.error(f"Check the shopper file. {exc}")
    st.stop()

st.caption("All three clues determine the groups. The chart displays two at a time in their original units. "
           "Try switching from orders to days. A chart change alone never retrains the model on fewer clues.")
left, middle, right = st.columns(3)
left.metric("Shoppers", len(people))
middle.metric("Inertia · squared distances", f"{inertia:,.2f}")
right.metric("Average silhouette", f"{silhouette:.3f}")
if len(people) > 1500:
    st.caption("Silhouette uses a repeatable sample of up to 1,500 shoppers.")

def plot(frame, shape, size):
    return alt.Chart(frame).mark_point(shape=shape, filled=True, size=size, opacity=.8).encode(
        x=alt.X(axes[x_axis] + ":Q", title=x_axis, scale=alt.Scale(zero=False)),
        y=alt.Y(axes[y_axis] + ":Q", title=y_axis, scale=alt.Scale(zero=False)),
        color=alt.Color("segment:N", title="Segment"),
        tooltip=[("shopper_id:N" if shape == "circle" else "shoppers:Q"), "segment:N", *FEATURES],
    )


dots = plot(tagged, "circle", 90)
centres = plot(profiles.reset_index(), "diamond", 350).mark_point(
    shape="diamond", filled=True, size=350, stroke="#172034", strokeWidth=2)
st.altair_chart((dots + centres).properties(height=330).interactive(), use_container_width=True)
st.caption("Circles are shoppers. Outlined diamonds are group means. Hover to inspect and scroll to zoom.")
st.subheader("How many groups are useful?")
left, right = st.columns(2)
left.write("Elbow · where does the improvement slow?")
right.write("Silhouette · higher suggests clearer separation")
for col, field in [(left, "inertia"), (right, "silhouette")]:
    source = curve.dropna(subset=[field])
    chart = alt.Chart(source).encode(
        x=alt.X("K:O", title="Number of groups"), y=alt.Y(field + ":Q", title=field.title()),
        tooltip=["K:O", alt.Tooltip(field + ":Q", format=",.3f")])
    line = chart.mark_line(point=True, color="#6445ec")
    point = chart.transform_filter(alt.datum.K == k).mark_circle(size=130, color="#e15125")
    col.altair_chart((line + point).properties(height=220), use_container_width=True)
st.caption("Orange marks your K. K = 1 has no other group for a silhouette comparison. Compare inertia only within one scaling setting.")
st.subheader("What makes a group different?")
st.dataframe(profiles.round(2))
st.caption("Group numbers follow average spend for readability. Membership can change when you change K or scaling. Numbers carry no quality ranking.")
selected = st.selectbox("Inspect members", list(profiles.index))
members = tagged[tagged.segment == selected]
st.dataframe(members, hide_index=True)
st.write("Give this group a descriptive name. Which idea would you test before contacting anyone?")
st.download_button("Download all assignments", tagged.assign(k=k, standardized=scaled).to_csv(index=False),
                   "shopperiq-groups.csv", "text/csv")
st.download_button("Download group profiles", profiles.reset_index().assign(k=k, standardized=scaled).to_csv(index=False),
                   "shopperiq-profiles.csv", "text/csv")
