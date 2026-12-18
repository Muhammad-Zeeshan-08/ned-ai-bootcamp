from pathlib import Path
import sys
import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plotprice import DATA, estimate, learn, report, metrics

st.set_page_config(page_title="PlotPrice", page_icon="🏠")
st.caption("WEEK 3   /   CHAPTER 02   •   KARACHI")
st.title("PlotPrice")
st.write("How much can size alone tell us about an asking price?")
st.caption("20 fictional listings · All prices in millions of PKR · Classroom estimates only")
homes = pd.read_csv(DATA)
train = homes[homes["split"] == "train"]
models, scores, winner = learn(homes)
size = st.slider("Home size in square feet", int(train.sqft.min()), int(train.sqft.max()), 1200, 50)
for col, (name, model) in zip(st.columns(2), models.items()):
    col.metric(name, f"PKR {estimate(model, homes, size):.2f} M")
line = models["Size line"]
st.write(f"The line adds {line.coef_[0] * 100:.2f} million per extra 100 sq ft. The middle price stays fixed. Try moving the slider.")
base = alt.Chart(train).encode(x=alt.X("sqft:Q", title="Square feet"))
dots = base.mark_circle(size=90,color="#008779").encode(y=alt.Y("price_m:Q", title="Million PKR"), tooltip=["area_name","sqft","price_m"])
curve = alt.Chart(report(line,train)).mark_line(color="#6445ee").encode(x="sqft:Q",y="prediction:Q")
point = alt.Chart(pd.DataFrame({"sqft":[size],"prediction":[estimate(line,homes,size)]})).mark_point(filled=True,color="#e45132",size=180).encode(x="sqft:Q",y="prediction:Q")
st.altair_chart((curve + dots + point).properties(height=290),use_container_width=True)
st.caption("Green dots show 10 training homes. Orange marks your estimate on the purple line.")
st.subheader("Which rule travels better?")
st.write("On five validation homes, average the size of each miss (MAE). Smaller wins.")
for name, score in scores.items():
    st.write(f"{name} · {score:.2f} million")
with st.expander("How do RMSE and R² compare on the same five homes?"):
    st.caption("MAE and RMSE use millions of PKR. MSE uses squared millions. Smaller errors are better.")
    for name, model in models.items():
        measures = metrics(report(model, homes[homes.split == "validation"]))
        st.write(f"**{name}** · " + " · ".join(f"{key} {value:.3f}" for key, value in measures.items()))
    st.write("Higher R² is better. Zero matches the squared error of the validation mean. "
             "The middle-price rule uses the training median, so its R² can be negative.")
st.success(f"Selected on validation · {winner}")
if st.button("Check the winner on five unseen homes", type="primary"):
    st.session_state.reveal = True
if st.session_state.get("reveal"):
    rows = report(models[winner], homes[homes.split == "test"])
    st.metric("Final test MAE", f"PKR {rows.absolute_error.mean():.2f} M")
    st.write("Biggest miss first. Which clues might size alone be missing?")
    st.dataframe(rows.round(2),hide_index=True)
    st.download_button("Download error report",rows.to_csv(index=False),"plotprice.csv","text/csv")
    st.caption("Five homes give a fragile result. Changing the rule after seeing these answers requires a fresh test set.")
