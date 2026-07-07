import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained model
model = tf.keras.models.load_model("ann_model.h5")

st.title("🧠 MNIST Digit Classifier")

uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    image = image.resize((28, 28))

    st.image(image, caption="Uploaded Image", width=150)

    img_array = np.array(image).astype("float32") / 255.0

    # Invert colors if needed (MNIST uses white digits on black background)
    img_array = 1 - img_array

    img_array = img_array.reshape(1, 784)

    prediction = model.predict(img_array)
    predicted_digit = np.argmax(prediction)

    st.success(f"Predicted Digit: {predicted_digit}")
