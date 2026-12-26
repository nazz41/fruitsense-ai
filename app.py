
import streamlit as st
import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from PIL import Image, ImageOps

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="FruitSense AI",
    page_icon="🍎",
    layout="centered"
)

# =====================================
# 2. FILE PATHS
# =====================================

# Keep the model and class file in the same folder as app.py
APP_DIR = Path(__file__).parent

MODEL_PATH = APP_DIR / "fruit_mobilenet.keras"

CLASS_PATH = APP_DIR / "class_names.json"

# =====================================
# 3. LOAD CNN MODEL
# =====================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH
    )

# =====================================
# 4. LOAD CLASS NAMES
# =====================================

@st.cache_data
def load_class_names():

    with open(CLASS_PATH, "r") as file:

        return json.load(file)

model = load_model()

class_names = load_class_names()

# =====================================
# 5. APPLICATION HEADER
# =====================================

st.title("🍎 FruitSense AI")

st.subheader(
    "Fruit Ripeness and Type Identification"
)

st.write(
    "Upload a fruit image and let our "
    "CNN model identify its type and ripeness."
)

st.divider()

# =====================================
# 6. IMAGE UPLOADER
# =====================================

uploaded_file = st.file_uploader(

    "Upload Your Fruit Image",

    type=["jpg", "jpeg", "png"]

)

# =====================================
# 7. IMAGE PROCESSING
# =====================================

if uploaded_file is not None:

    # exif_transpose keeps phone photos the right way up
    image = ImageOps.exif_transpose(
        Image.open(uploaded_file)
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Fruit Image",
        width="stretch"
    )

    if st.button(
        "Identify Fruit",
        type="primary",
        width="stretch"
    ):

        with st.spinner("Analysing fruit image..."):

            # Same size as training. Do not divide by 255:
            # the model rescales the pixels itself.
            resized_image = image.resize(
                (128, 128),
                Image.BILINEAR
            )

            image_array = np.array(
                resized_image,
                dtype="float32"
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = int(
                np.argmax(predictions[0])
            )

            predicted_class = class_names[
                predicted_index
            ]

            confidence = float(
                predictions[0][predicted_index]
            )

        # =================================
        # 8. DISPLAY PREDICTION
        # =================================

        if "_" not in predicted_class:

            st.error(
                "Class label must use the format "
                "'ripeness_fruit'."
            )

        else:

            ripeness, fruit_type = (
                predicted_class.split("_", 1)
            )

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Fruit Type",
                    fruit_type.capitalize()
                )

            with col2:

                st.metric(
                    "Ripeness",
                    ripeness.capitalize()
                )

            st.success(
                f"Prediction: {predicted_class.replace('_', ' ').title()}"
            )

            st.metric(
                "Confidence Score",
                f"{confidence * 100:.2f}%"
            )

            # =============================
            # 9. CLASS PROBABILITIES
            # =============================

            st.divider()

            st.subheader("Class Probabilities")

            for i, name in enumerate(class_names):

                probability = float(
                    predictions[0][i]
                )

                st.write(
                    f"{name.replace('_', ' ').title()}"
                )

                st.progress(probability)

                st.caption(
                    f"{probability * 100:.2f}%"
                )

            st.caption(
                "Prediction is based on the "
                "six classes learned during CNN training."
            )

else:

    st.info(
        "Please upload a fruit image to begin."
    )

# =====================================
# 10. FOOTER
# =====================================

st.divider()

st.caption(
    "FruitSense AI | CNN-Based Fruit Classification"
)
