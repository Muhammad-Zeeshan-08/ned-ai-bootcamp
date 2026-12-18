"""Run from Chapter 07 with python -m streamlit run web/app.py."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from featurelab import DATA, METHODS, compare, derive

st.set_page_config(page_title="FeatureLab", page_icon="🧪", layout="wide")
st.caption("WEEK 3   /   CHAPTER 07   •   FEATURE ENGINEERING")
st.title("FeatureLab")
st.write("Can we improve the same three-neighbour estimate by changing how the inputs are represented?")
upload = st.file_uploader("Use the 36 fictional homes below or upload a CSV with a numeric target", type="csv")
try:
    data = pd.read_csv(upload if upload is not None else DATA)
except (ValueError, UnicodeError, pd.errors.ParserError) as error:
    st.error(f"Could not read this CSV. {error}")
    st.stop()

numeric = data.select_dtypes(include="number").columns.tolist()
if not numeric:
    st.warning("Choose a dataset with a numeric answer, such as asking price.")
    st.stop()
st.subheader("1 · Inspect the columns")
with st.expander(f"{len(data)} rows · {len(data.columns)} columns · {data.isna().sum().sum()} missing cells", expanded=True):
    left, right = st.columns([3, 2])
    left.dataframe(data.head(10), hide_index=True)
    right.dataframe(pd.DataFrame({
        "Column": data.columns,
        "Type": ["Number" if c in numeric else "Category" for c in data],
        "Missing": data.isna().sum().values,
        "Distinct": data.nunique().values,
    }), hide_index=True)
target = st.selectbox("Numeric answer to predict", numeric,
                      index=numeric.index("price_m") if "price_m" in numeric else len(numeric) - 1)
available = [c for c in data if c != target]
inputs = st.multiselect("Clues known before prediction · exclude IDs and anything computed from the answer",
                       available, default=[c for c in available if c.lower() != "id"])
if not inputs:
    st.info("Select at least one input.")
    st.stop()
st.caption(f"Rows without an answer are excluded · {data[target].isna().sum()}. "
           "Check that every clue would be available for a new case.")
numbers = [key for key in inputs if key in numeric]
categories = [key for key in inputs if key not in numeric]
if categories:
    st.write("One-hot columns for " + ", ".join(categories) +
             ". Missing categories use the training mode. Unseen names map to all zeros.")
    if any(data[key].nunique() > 50 for key in categories):
        st.warning("Many categories can produce a very wide table. Check for ID or free-text columns.")
    if len(data) * (sum(data[key].nunique() for key in categories) + len(numbers) + 1) > 5000000:
        st.warning("This preview builds a dense numeric table. Select fewer categories or use a smaller sample.")
        st.stop()

st.subheader("2 · Build a feature")
derived = None
replace_sources = False
if len(numbers) >= 2 and st.toggle("Create a new column", value="listed_year" in numbers and "built_year" in numbers):
    first, operation, second = st.columns(3)
    a = first.selectbox("First number", numbers,
                        index=numbers.index("listed_year") if "listed_year" in numbers else 0)
    op = operation.selectbox("Operation", ["Difference", "Ratio"])
    others = [key for key in numbers if key != a]
    b = second.selectbox("Second number", others,
                         index=others.index("built_year") if "built_year" in others else 0)
    derived = (a, op, b)
    symbol = "−" if op == "Difference" else "÷"
    st.write(f"derived_value = {a} {symbol} {b}")
    replace_sources = st.checkbox("Replace the two source columns with this feature")
    st.caption("Keeping both source columns can make the same information count more than once.")
    preview = data[[a, b]].head().copy()
    preview["derived_value"] = derive(preview, *derived)
    st.dataframe(preview, hide_index=True)
    if op == "Ratio":
        st.caption("A zero divisor produces a missing value, filled using the training rows.")
elif len(numbers) < 2:
    st.caption("Select at least two numeric inputs to make a difference or ratio.")

left, right = st.columns(2)
fill = left.radio("Fill missing numeric values", ["median", "mean"], horizontal=True)
method = right.radio("Scale numeric features", METHODS, index=1, horizontal=True)
st.caption("Median = middle value. Mean = arithmetic average. Scaling, filling and category lookup learn from training only.")
try:
    scores, predictions, transformed, recipe = compare(data, target, inputs, method, fill, derived, replace_sources)
except (ValueError, TypeError) as error:
    st.warning(str(error))
    st.stop()

st.subheader("3 · Compare the same validation rows")
st.write(f"Training rows · {len(transformed)-len(predictions)}. Validation rows · {len(predictions)}. "
         "Each guess averages the answers of the three closest training examples.")
st.caption("Mean absolute error (MAE) measures the average size of a miss in target units. Lower is better. "
           "All versions fill gaps and one-hot encode categories. Only the selected recipe applies your scaling.")
for col, (name, score) in zip(st.columns(len(scores)), scores.items()):
    col.metric(name + " · MAE", f"{score:,.3f}")
diff = scores["Selected recipe"] - scores["Original inputs"]
if abs(diff) < 1e-9:
    st.info("No change in average error. Inspect individual predictions below.")
else:
    st.info(f"Compared with original inputs, average error went {'up' if diff > 0 else 'down'} "
            f"by {abs(diff):,.3f}. Try changing one setting at a time.")
st.dataframe(predictions.round(3), hide_index=True)
st.subheader("4 · Inspect the model-ready table")
st.caption("Use only columns starting with num__ or cat__ as inputs. Keep split and target separate. "
           "This is validation evidence. Reserve fresh examples before claiming final performance.")
st.dataframe(transformed.head(20).round(3), hide_index=True)
st.download_button("Download transformed CSV", transformed.to_csv(index=False),
                   "featurelab.csv", "text/csv")
st.download_button("Download validation predictions", predictions.to_csv(index=False),
                   "predictions.csv", "text/csv")
