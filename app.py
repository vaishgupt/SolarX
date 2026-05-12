import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Solar Defect Detection", layout="centered")

st.title("⚡ Solar Panel Defect Detection")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model(model_name):
    if model_name == "CNN":
        return tf.keras.models.load_model("models/cnn_model.h5")
    elif model_name == "MobileNet":
        return tf.keras.models.load_model("models/mobilenet_model.h5")
    else:
        return tf.keras.models.load_model("models/efficientnet_model.h5")

# ---------------- CLASS LABELS ----------------
class_names = [
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-damage",
    "Physical-Damage",
    "Snow-Covered"
]

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Settings")

model_option = st.sidebar.selectbox(
    "Choose Model",
    ["CNN", "MobileNet", "EfficientNet"]
)

model = load_model(model_option)

# ---------------- IMAGE UPLOAD ----------------
uploaded_file = st.file_uploader("📤 Upload Solar Panel Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # preprocess
    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # prediction
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    # ---------------- RESULT ----------------
    st.subheader("🔍 Prediction Result")
    st.success(f"🧠 Defect: {predicted_class}")
    st.info(f"📊 Confidence: {confidence:.2f}")