import streamlit as st
import tensorflow as tf
import numpy as np
import os
from utils.preprocess import preprocess_image
from PIL import Image

# Load model and label map
MODEL_PATH = 'model/face_recognition_model.h5'
LABEL_MAP_PATH = 'model/label_map.npy'

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource
def load_label_map():
    return np.load(LABEL_MAP_PATH, allow_pickle=True).item()

model = load_model()
label_map = load_label_map()

st.set_page_config(page_title="Face Recognition App", layout="centered")
st.title("Face Recognition App")
st.write("Upload a face image, and the model will predict who it is.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Save temporary image
    temp_path = "temp.jpg"
    image.save(temp_path)
    
    # Preprocess image
    img_array = preprocess_image(temp_path, target_size=(160,160))
    
    # Predict
    pred = model.predict(img_array)
    predicted_class_idx = np.argmax(pred, axis=1)[0]
    predicted_name = label_map[predicted_class_idx]
    
    st.success(f"**Prediction:** {predicted_name}")

