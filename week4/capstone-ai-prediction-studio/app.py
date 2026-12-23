"""
AI Prediction Studio · Student Starter
=======================================
Run after completing the TODOs and training both chapter models:
  streamlit run week4/capstone-ai-prediction-studio/app.py

The image classifier is the required transfer-learning demonstration.
Text autocomplete is the extension connecting the second day to a visible product.
"""
import html
import streamlit as st
from PIL import Image

from vision import load_vision_model, predict_image
from autocomplete import load_autocomplete_model, suggest_text

st.set_page_config(page_title="AI Prediction Studio", page_icon="🧪", layout="wide")
st.title("AI Prediction Studio")
st.caption("Two independent inference paths: image classification and text autocomplete.")

image_tab, text_tab, about_tab = st.tabs([
    "Image classifier · Required", "Autocomplete · Extension", "Model notes"
])

with image_tab:
    st.subheader("Classify an image")
    uploaded_image = st.file_uploader(
        "Upload a CIFAR-10-style image", type=["png", "jpg", "jpeg"], key="image-upload"
    )
    if uploaded_image is not None:
        try:
            # Verify the upload can be decoded before any model is called.
            image = Image.open(uploaded_image)
            image.verify()
            uploaded_image.seek(0)
            image = Image.open(uploaded_image).convert("RGB")
        except Exception as error:
            st.error("This upload is not a readable image. Choose a PNG or JPEG file.")
            st.caption(str(error))
            image = None

        if image is not None:
            st.image(image, width=280)
        try:
            if image is None:
                raise ValueError("Image validation failed before inference.")
            # TODO 4: Display the top class, confidence and top-three predictions.
            vision_model, image_transform, class_names = load_vision_model()
            predictions = predict_image(image, vision_model, image_transform, class_names)
            st.metric("Top prediction", predictions[0]["class_name"],
                      f"{predictions[0]['confidence']:.1%} confidence")
            st.dataframe(predictions, hide_index=True)
        except (FileNotFoundError, NotImplementedError, ValueError) as error:
            st.info("Complete TODOs in vision.py and train the Chapter 3 model first. "
                    f"Details: {error}")

with text_tab:
    st.subheader("Suggest a text continuation")
    prefix = st.text_input(
        "Start typing",
        placeholder="I am interested in machine",
        max_chars=200,
    )
    if st.button("Suggest continuation", disabled=not bool(prefix.strip())):
        try:
            # TODO 4: Generate a continuation but do not insert it into the input.
            text_model = load_autocomplete_model()
            st.session_state["pending_suggestion"] = suggest_text(prefix, text_model)
            st.session_state["suggestion_prefix"] = prefix
        except (FileNotFoundError, NotImplementedError) as error:
            st.info(
                "Complete autocomplete inference TODOs and train Chapter 4 first. "
                f"Details: {error}"
            )

    pending = st.session_state.get("pending_suggestion", "")
    pending_prefix = st.session_state.get("suggestion_prefix", "")
    if pending:
        st.markdown("**Ghost-text preview**")
        st.markdown(
            f'<div style="font:1.25rem monospace;padding:14px;border:1px solid #8885;'
            f'border-radius:8px;overflow-wrap:anywhere">'
            f'<span>{html.escape(pending_prefix)}</span>'
            f'<span style="color:#999">{html.escape(pending)}</span></div>',
            unsafe_allow_html=True,
        )
        accept_column, dismiss_column = st.columns(2)
        with accept_column:
            if st.button("Accept continuation"):
                st.session_state["accepted_text"] = pending_prefix + pending
                st.session_state["pending_suggestion"] = ""
        with dismiss_column:
            if st.button("Dismiss suggestion"):
                st.session_state["pending_suggestion"] = ""
    if st.session_state.get("accepted_text"):
        st.success("Accepted text: " + st.session_state["accepted_text"])

with about_tab:
    st.markdown("""
    **Required model:** a pretrained CNN adapted to the image dataset.

    **Extension:** a small next-character model or a pretrained Transformer used for inference.

    Record the dataset, split, baseline, validation metric, held-out test result,
    compute used and known failure cases in MODEL_CARD.md.
    """)
