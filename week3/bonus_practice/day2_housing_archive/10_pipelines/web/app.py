"""Start with python -m streamlit run web/app.py in Chapter 10."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import DATA, FEATURES, clean_inputs, fit_and_check, inspect

st.set_page_config(page_title="Pipeline Studio", page_icon="🏠", layout="wide")
st.caption("WEEK 3   /   DAY 2   /   CHAPTER 10")
st.title("Pipeline Studio")
st.write("Follow a home from raw fields to an estimated asking price. Then reuse the same steps for a batch.")
st.caption("36 fictional listings from FeatureLab · prices in millions of PKR · demonstration only")
homes = pd.read_csv(DATA / "homes.csv")


@st.cache_resource
def train(fill, scale, k):
    return fit_and_check(homes, fill, scale, k)


st.subheader("1 · Build the pipeline")
a, b, c = st.columns(3)
fill = a.radio("Fill numeric gaps", ["median", "mean"], horizontal=True)
scale = b.radio("Scale numbers", ["Min-Max", "Standard"], horizontal=True)
k = c.slider("Neighbours for the price estimate", 1, 7, 3)
model, folds = train(fill, scale, k)
prep = model["prepare"]
numbers = prep.named_transformers_["numbers"]
names = prep.named_transformers_["names"]
sizes = numbers["fill"].statistics_
areas = names["encode"].categories_[0].tolist()
a, b = st.columns(2)
with a.container(border=True):
    st.markdown("**Size and bedrooms → fill → scale**")
    st.write(f"Training {fill} · {sizes[0]:g} sq ft and {sizes[1]:g} bedrooms")
with b.container(border=True):
    st.markdown("**Area → fill → one-hot encode**")
    st.write(f"Blank → {names['fill'].statistics_[0]} · Categories → {', '.join(areas)}")
st.write(f"ColumnTransformer joins {len(prep.get_feature_names_out())} numbers → "
         f"Pipeline sends the row to the {k}-neighbour price model.")
with st.expander(f"Three-fold validation · average miss PKR {folds.mae_m.mean():.3f} million"):
    st.write("Each round fits a fresh pipeline on 24 homes and checks 12. Compare the size replacements. "
             "After validation, the working pipeline learns from all 36 homes.")
    st.dataframe(folds.round(3), hide_index=True)
    st.caption("sqft_fill is the size replacement learned in each fold. mae_m is the mean absolute error in millions. "
               "Use fresh test data for a final assessment after choosing settings.")

st.subheader("2 · Follow one new listing")
a, b, c = st.columns(3)
size = a.number_input("Size in square feet", min_value=1, value=1050, step=50)
rooms = b.number_input("Bedrooms", min_value=0, value=2)
area = c.selectbox("Area", areas + ["New Town", "Blank"])
blank_size = a.checkbox("Size missing")
blank_rooms = b.checkbox("Bedrooms missing")
row = pd.DataFrame([[None if blank_size else size, None if blank_rooms else rooms,
                     None if area == "Blank" else area]], columns=FEATURES)
if row.isna().all(axis=1).any():
    st.warning("Provide at least one clue to inspect this home.")
else:
    row = clean_inputs(row)
    filled, matrix, report = inspect(model, row)
    st.caption("After filling blanks")
    st.dataframe(filled, hide_index=True)
    st.caption("After scaling numbers and encoding the area · this is the exact input to the model")
    st.dataframe(matrix.round(4), hide_index=True)
    if report.unseen_area.iloc[0]:
        st.warning("New Town was absent from training. All area indicators are zero. Review this estimate.")
    if not blank_size and not homes.sqft.min() <= size <= homes.sqft.max():
        st.warning("Size is outside the training range. Nearby examples may be poor comparisons.")
    distances, positions = model["price"].kneighbors(matrix.to_numpy())
    near = homes.iloc[positions[0]].copy()
    near["distance"] = distances[0]
    st.metric("Estimated price", f"PKR {report.estimate_m.iloc[0]:.3f} million")
    with st.expander("Why this price?"):
        st.write("Average the prices below. Distances use the joined numeric rows. The table shows the original listings.")
        st.dataframe(near.round(4), hide_index=True)

st.subheader("3 · Predict a batch without fitting again")
st.write("Use the example or upload a CSV with sqft, bedrooms and area. Leave unknown values blank. Extra columns are ignored.")
st.download_button("Download input template", (DATA / "new_homes.csv").read_bytes(),
                   "new_homes.csv", "text/csv")
upload = st.file_uploader("New listings", type="csv")
try:
    batch = clean_inputs(pd.read_csv(upload if upload is not None else DATA / "new_homes.csv"))
    filled, matrix, report = inspect(model, batch)
except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
    st.error(f"Check your file. {exc}")
    st.stop()
st.write(f"{len(report)} estimates · {report.filled_fields.sum()} blank fields filled · "
         f"{report.unseen_area.sum()} unfamiliar areas to review")
st.dataframe(report.round(3), hide_index=True)
st.caption("estimate_m is in millions of PKR. Predictions and prepared features keep the original row order.")
st.download_button("Download estimates", report.to_csv(index=False), "estimates.csv", "text/csv")
st.download_button("Download model inputs", matrix.to_csv(index=False), "model_inputs.csv", "text/csv")
