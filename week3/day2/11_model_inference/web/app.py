"""Run from Chapter 11 with python -m streamlit run web/app.py."""
import httpx2 as httpx
import streamlit as st

SERVER = "http://127.0.0.1:8000"
st.set_page_config(page_title="PricePoint", page_icon="🏠", layout="wide")
st.caption("WEEK 3   /   DAY 2   /   CHAPTER 11")
st.title("PricePoint")
st.write("What would this flat cost? Follow a listing from Streamlit to FastAPI and back.")
st.caption("36 fictional Karachi listings · classroom estimates only")
st.markdown(f"[API docs]({SERVER}/docs) · [Server health]({SERVER}/health)")


def preset(size):
    st.session_state.update(size=size, rooms=2, area="Clifton")


left, right = st.columns(2)
with left.container(border=True):
    st.subheader("1 · Describe a flat")
    size = st.number_input("Size in sq ft · 800–1,600", value=1050, step=50, key="size")
    rooms = st.number_input("Bedrooms · 2–4", value=2, step=1, key="rooms")
    area = st.selectbox("Area", ["Clifton", "Gulshan", "PECHS"], key="area")
    st.caption("Try a mistake. The server checks each value before the model sees it.")
    a, b = st.columns(2)
    a.button("Try −50 sq ft", on_click=preset, args=(-50,))
    b.button("Reset", on_click=preset, args=(1050,))

with right.container(border=True):
    st.subheader("2 · Send the listing")
    home = {"sqft": size, "bedrooms": rooms, "area": area}
    st.caption("Streamlit → POST /predict")
    st.json(home)
    send = st.button("Send request", type="primary")

st.subheader("3 · Read the response")
if not send:
    st.info("Send the current listing to see the estimate or the fields to fix.")
    st.stop()

# The server owns the fitted pipeline and the validation rules.
try:
    response = httpx.post(f"{SERVER}/predict", json=home, timeout=5)
except httpx.HTTPError:
    st.error("Cannot reach FastAPI. Start it in another terminal from the Chapter 11 folder.")
    st.code("python 03_train_api.py\npython -m uvicorn api:app --port 8000", language="bash")
    st.stop()

if response.status_code == 200:
    result = response.json()
    st.success(f"HTTP 200 · Estimate from {result['model_version']}")
    st.metric("Estimated price", f"PKR {result['estimate_million_pkr']} million")
elif response.status_code == 422:
    st.warning("HTTP 422 · The model skipped this listing.")
    for error in response.json()["detail"]:
        st.write(f"{error['loc'][-1]} · {error['msg']}")
else:
    st.error(f"HTTP {response.status_code} · Check the API terminal.")
    st.stop()
st.json(response.json())
