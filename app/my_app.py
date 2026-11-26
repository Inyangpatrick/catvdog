import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("../model/my_model.h5")

model = load_model()

class_names = {0: "Cat", 1: "Dog"}

st.title("Cat and Dog Image Classifier")
st.write("Upload an image and let the model predict the class!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width =True)

    img = img.resize((150, 150))  # same size as your model input
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    st.write("### Prediction Result:")
    st.write(f"Raw Probability: **{prediction:.4f}**")

    pred_class = 1 if prediction >= 0.5 else 0
    st.write(f"Predicted Class: **{class_names[pred_class]}**")
