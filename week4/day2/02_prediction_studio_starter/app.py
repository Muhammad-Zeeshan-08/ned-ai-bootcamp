"""
Class 5 · Deep Learning Prediction Demo
========================================
Run from the repository root after training the Chapter 3 CNN:

    streamlit run week4/day2/02_prediction_studio_starter/app.py

The app loads a saved image classifier, validates an uploaded image, applies
the model's preprocessing transform and displays its top predictions.
"""
import streamlit as st
from PIL import Image, UnidentifiedImageError

from vision import load_vision_model, predict_image

st.set_page_config(
    page_title="Deep Learning Prediction Demo",
    page_icon="🧠",
    layout="centered",
)

st.title("Deep Learning Prediction Demo")
st.write(
    "Upload an image to see how a trained neural network classifies it. "
    "This classroom example uses a ResNet18 adapted to the ten CIFAR-10 classes."
)

st.info(
    "The model was trained on small CIFAR-10 images. If you upload an unrelated "
    "photo, it will still choose one of those ten labels, so that prediction may not "
    "be meaningful."
)

# cache_resource keeps the trained PyTorch model in memory across Streamlit reruns
# so uploading a new image does not reload the checkpoint from disk every time.
@st.cache_resource
def get_model_bundle():
    """Load the checkpoint once and reuse the model across Streamlit reruns."""
    return load_vision_model()


# File uploader restricts uploads to standard image formats.
uploaded_file = st.file_uploader(
    "Choose a PNG or JPEG image",
    type=["png", "jpg", "jpeg"],
    help="Use a small, clear image. The model expects an RGB image after preprocessing.",
)

if uploaded_file is None:
    st.caption("No image selected yet. Choose a file above to begin.")
else:
    try:
        # Step 1: Verify the uploaded bytes are a real image, then rewind and convert to RGB (3 channels).
        with Image.open(uploaded_file) as opened_image:
            opened_image.verify()
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")

        # Step 2: Reject huge images before running model preprocessing.
        if image.width > 2048 or image.height > 2048:
            st.error("Please upload an image no larger than 2048 × 2048 pixels.")
            st.stop()

        st.image(image, caption=f"Uploaded image · {image.width} × {image.height}", width=320)

        try:
            # Step 3: Load the cached ResNet18 model, matching image transform, and 10 class names.
            with st.spinner("Loading the trained model and preparing the image..."):
                model, image_transform, class_names = get_model_bundle()

            # Step 4: Run inference and receive the top 3 predicted classes + probabilities.
            predictions = predict_image(image, model, image_transform, class_names)

            st.subheader("Prediction")
            top_prediction = predictions[0]
            st.metric(
                label="Most likely class",
                value=top_prediction["class_name"],
                delta=f"{top_prediction['confidence']:.1%} model score",
            )
            # TODO (Class 5 extension): add a low-confidence warning banner with
            # st.warning(...) when top_prediction["confidence"] < 0.50, and/or
            # measure and display inference latency in milliseconds.
            st.write("Top three model outputs")
            st.dataframe(predictions, hide_index=True, use_container_width=True)
            st.caption(
                "The confidence values are model probabilities over the ten CIFAR-10 "
                "classes. They are not a guarantee that the image belongs to one of them."
            )
        except FileNotFoundError as error:
            st.error("The trained checkpoint is missing.")
            st.code(str(error))
            st.write(
                "Train the Chapter 3 model first. See the Class 5 project README "
                "for the exact command."
            )
        except ValueError as error:
            st.error(f"Could not classify this image: {error}")

    except (UnidentifiedImageError, OSError, ValueError):
        st.error("This file could not be read as an image. Please choose a valid PNG or JPEG.")
