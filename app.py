
import streamlit as st
import joblib
import numpy as np
from PIL import Image, ImageOps

# Page configuration
st.set_page_config(
    page_title="DigitAI | Handwritten Digit Recognition",
    page_icon="✍️",
    layout="centered"
)

# Dark professional styling
st.markdown("""
<style>
/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #24344d;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #60a5fa;
}

[data-testid="stFileUploader"] section {
    background-color: #24344d !important;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small {
    color: white !important;
}

/* Browse files button */
[data-testid="stFileUploader"] button {
    background-color: #2563eb !important;
    color: white !important;
    border: none !important;
}

/* General buttons */
.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
}

/* Input text */
.stTextInput input {
    background-color: #24344d;
    color: white;
}
.stApp {
    background: linear-gradient(135deg, #101827, #17243a);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #60a5fa;
}
.subtitle {
    text-align: center;
    color: #cbd5e1 !important;
    font-size: 16px;
}
.result-card {
    background: #24344d;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #3b82f6;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("digit_model.pkl")

# Heading
st.markdown(
    '<div class="main-title">✍️ DigitAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Handwritten Digit Recognition Using Machine Learning</p>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("""
<div style="
    background-color: #24344d;
    color: #ffffff;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #60a5fa;
    margin-bottom: 20px;
">
    Upload a handwritten digit image and let AI recognize it.
</div>
""", unsafe_allow_html=True)

# Upload image
uploaded_file = st.file_uploader(
    "📤 Upload Your Digit Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    st.subheader("Your Uploaded Image")
    st.image(image, width=220)

    # Preprocessing
    image = ImageOps.grayscale(image)
    image_array = np.array(image)

    border = np.concatenate([
        image_array[0, :],
        image_array[-1, :],
        image_array[:, 0],
        image_array[:, -1]
    ])

    if np.median(border) > 127:
        image_array = 255 - image_array

    mask = image_array > 25

    if np.any(mask):

        rows, cols = np.where(mask)

        cropped = image_array[
            rows.min():rows.max() + 1,
            cols.min():cols.max() + 1
        ]

        digit = Image.fromarray(cropped)
        digit.thumbnail((20, 20))

        canvas = Image.new("L", (28, 28), 0)

        x = (28 - digit.width) // 2
        y = (28 - digit.height) // 2

        canvas.paste(digit, (x, y))

        st.subheader("Processed Image")
        st.image(canvas, width=180)

        image_array = np.array(canvas).reshape(1, 784)

        if st.button("🔍 Recognize Digit", use_container_width=True):

            prediction = model.predict(image_array)[0]

            probabilities = model.predict_proba(image_array)[0]
            confidence = np.max(probabilities) * 100

            st.divider()

            st.markdown(
                f"""
                <div class="result-card">
                    <h3>Predicted Digit</h3>
                    <h1 style="font-size:65px;color:#60a5fa;">
                        {prediction}
                    </h1>
                    <p>Prediction probability: {confidence:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                "Probability is an estimate, not a guarantee "
                "of prediction correctness."
            )

    else:
        st.warning("No digit detected. Please upload another image.")

st.divider()

st.markdown(
    "<p style='text-align:center;color:#94a3b8;'>"
    "Built with Python | Machine Learning | Streamlit"
    "</p>",
    unsafe_allow_html=True
)
