import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the trained model
model = load_model('cat_dog_mobilenet_final.keras')

st.title("Cats vs Dogs Classifier 🐱🐶")
st.write("Upload an image and the model will predict whether it's a cat or a dog.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(150,150))
    st.image(img, caption='Uploaded Image', use_column_width=True)
    st.write("")
    st.write("Classifying...")

    # Preprocess and predict
    x = image.img_to_array(img)/255.0
    x = np.expand_dims(x, 0)
    pred = model.predict(x)[0][0]

    label = "Dog 🐶" if pred > 0.5 else "Cat 🐱"
    st.write(f"Prediction: **{label}** ({pred:.3f})")
    

