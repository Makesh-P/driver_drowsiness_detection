import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    layout="wide"
)

EYE_MODEL_PATH = "models/eye_mobilenetv2_finetuned.keras"
MOUTH_MODEL_PATH = "models/mouth_resnet50v2_finetuned.keras"

IMG_SIZE = (224, 224)
THRESHOLD = 0.5

@st.cache_resource
def load_models():
    eye_model = tf.keras.models.load_model(EYE_MODEL_PATH, compile=False)
    mouth_model = tf.keras.models.load_model(MOUTH_MODEL_PATH, compile=False)
    return eye_model, mouth_model

def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    resized_image = image.resize(IMG_SIZE)
    image_array = np.asarray(resized_image, dtype=np.float32)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image, image_array


def predict_eye(model, image_array):
    probability_open = float(model.predict(image_array, verbose=0)[0][0])

    if probability_open >= THRESHOLD:
        label = "Open"
        confidence = probability_open
    else:
        label = "Closed"
        confidence = 1.0 - probability_open

    return label, confidence


def predict_mouth(model, image_array):
    probability_yawn = float(model.predict(image_array, verbose=0)[0][0])

    if probability_yawn >= THRESHOLD:
        label = "Yawn"
        confidence = probability_yawn
    else:
        label = "No Yawn"
        confidence = 1.0 - probability_yawn

    return label, confidence

def assess_fatigue(eye_status, mouth_status):

    if eye_status == "Closed":
        return (
            "Severe Fatigue",
            "Closed eyes detected. This is a strong visual warning sign.",
            "img/severe_fatigue.png"
        )

    elif mouth_status == "Yawn":
        return (
            "Mild Fatigue",
            "Yawning detected. This may indicate signs of fatigue.",
            "img/mild_fatigue.png"
        )

    else:
        return (
            "Alert",
            "No closed-eye or yawning signs were detected in these images.",
            "img/alert.png"
        )


st.title("Driver Drowsiness Detection System")

st.divider()
eye_col, mouth_col = st.columns(2)

with eye_col:
    st.markdown("### Eye Image")
    eye_file = st.file_uploader(
        "MobileNetV2 — Fine-tuned",
        type=["jpg", "jpeg", "png"],
        key="eye_upload"
    )
    if eye_file is not None:
        eye_preview = Image.open(eye_file).convert("RGB")
        st.image(eye_preview, caption="Uploaded eye image", use_container_width=True)

with mouth_col:
    st.markdown("### Mouth Image")
    mouth_file = st.file_uploader(
        "ResNet50V2 — Fine-tuned",
        type=["jpg", "jpeg", "png"],
        key="mouth_upload"
    )
    if mouth_file is not None:
        mouth_preview = Image.open(mouth_file).convert("RGB")
        st.image(mouth_preview, caption="Uploaded mouth image", use_container_width=True)

analyze_col, _ = st.columns([1, 3])

with analyze_col:
    analyze_button = st.button(
        "🔍 Analyze Fatigue",
        type="primary",
    )

if analyze_button:
    if eye_file is None or mouth_file is None:
        st.warning("Please upload both an eye image and a mouth image.")
    else:
        try:
            with st.spinner("Loading models and analyzing images..."):
                eye_model, mouth_model = load_models()
                _, eye_array = preprocess_image(eye_file)
                _, mouth_array = preprocess_image(mouth_file)

                eye_status, eye_confidence = predict_eye(eye_model, eye_array)
                mouth_status, mouth_confidence = predict_mouth(
                    mouth_model, mouth_array
                )

                fatigue_level, explanation, image_path = assess_fatigue(
                eye_status, mouth_status
                )

            st.divider()
            st.subheader("Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric("Eye Status", eye_status)
                st.progress(int(round(float(np.clip(eye_confidence, 0.0, 1.0)) * 100)))
                st.caption(f"Confidence: {eye_confidence * 100:.1f}%")

            with result_col2:
                st.metric("Mouth Status", mouth_status)
                st.progress(int(round(float(np.clip(mouth_confidence, 0.0, 1.0)) * 100)))
                st.caption(f"Confidence: {mouth_confidence * 100:.1f}%")

            st.divider()

            st.subheader("Driver Fatigue Status")

            left, right = st.columns([1, 1], gap="large")

            with left:
                st.image(image_path, width=500)
                st.markdown(f"### {fatigue_level}")

                st.write(explanation)

            with right:
                with st.expander("How was this result determined?"):
                    st.markdown("""
                    - **Alert:** Eye = Open and Mouth = No Yawn
                    - **Mild Fatigue:** Mouth = Yawn, unless Closed eyes are also detected
                    - **Severe Fatigue:** Eye = Closed
                    """)

        except FileNotFoundError as error:
            st.error(
                "A model file could not be found. Check that both model files "
                "are inside the 'models' folder and that the filenames match "
                "the paths configured at the top of app.py."
            )
            st.code(str(error))

        except Exception as error:
            st.error("Something went wrong while processing the images.")
            st.exception(error)