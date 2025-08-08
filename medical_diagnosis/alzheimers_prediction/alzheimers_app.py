import streamlit as st
import pydicom
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import os
# Load the model
model = tf.keras.models.load_model(r"D:\medical_diagnosis\medical_diagnosis\alzheimers_prediction\alzheimers_cnn_model.h5")


# Label encoder mapping
label_map = {0: "AD", 1: "MCI", 2: "NC"}

# Preprocessing function (same as used in training)
def preprocess_dicom(file):
    dicom = pydicom.dcmread(file)
    pixel_array = dicom.pixel_array

    # Normalize to 0-255 and convert to uint8
    normalized = (pixel_array - np.min(pixel_array)) / (np.max(pixel_array) - np.min(pixel_array))
    image = (normalized * 255).astype(np.uint8)

    # Resize and reshape to match model input
    image_resized = Image.fromarray(image).resize((128, 128))
    image_array = np.array(image_resized).reshape(1, 128, 128, 1) / 255.0
    return image_resized, image_array

# Streamlit UI
st.set_page_config(page_title="Alzheimer's MRI Classifier", layout="centered")
st.title("🧠 Alzheimer's Disease Detection from MRI")
st.markdown("Upload a **DICOM (.dcm)** MRI image to predict the disease stage.")

# Upload file
dicom_file = st.file_uploader("📤 Upload DICOM File", type=["dcm"])

if dicom_file:
    try:
        # Preprocess image
        image_display, processed_image = preprocess_dicom(dicom_file)

        # Display original image
        st.image(image_display, caption="MRI Image", width=300)

        # Predict
        prediction = model.predict(processed_image)
        predicted_class = label_map[np.argmax(prediction)]

        st.success(f"🧬 **Prediction:** {predicted_class}")
        st.info(f"🔢 Model confidence: {np.max(prediction) * 100:.2f}%")

    except Exception as e:
        st.error(f"❌ Error reading or processing the DICOM file.\nDetails: {e}") 