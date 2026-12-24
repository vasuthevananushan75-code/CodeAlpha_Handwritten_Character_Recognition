import tensorflow as tf
import streamlit as st
import numpy as np
import string
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/best_cnn_model.keras"
    )

model = load_model()

def preprocess_image(image):

    image = ImageOps.grayscale(image)

    image_array = np.array(image)

    # Detect dark handwriting on white paper
    mask = image_array < 150

    if np.any(mask):
        ys, xs = np.where(mask)

        x1, x2 = xs.min(), xs.max() + 1
        y1, y2 = ys.min(), ys.max() + 1

        cropped = image_array[y1:y2, x1:x2]

        # Convert dark strokes to white
        cropped = 255 - cropped

        # Create square image with padding
        h, w = cropped.shape
        size = max(h, w) + 10

        canvas = np.zeros((size, size), dtype=np.uint8)

        y_offset = (size - h) // 2
        x_offset = (size - w) // 2

        canvas[
            y_offset:y_offset+h,
            x_offset:x_offset+w
        ] = cropped

        processed = Image.fromarray(canvas)

        processed = processed.resize(
            (28, 28),
            Image.Resampling.LANCZOS
        )

        return np.array(processed).astype("float32") / 255.0

    return np.zeros((28, 28), dtype="float32")


st.title("✍️ Handwritten Character Recognition")

st.write("Upload a handwritten English letter (A-Z).")

uploaded_file = st.file_uploader(
    "Upload handwritten letter",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file:

    original = Image.open(uploaded_file).convert("RGB")

    st.image(original, caption="Original Image", width=250)

    if st.button("Recognize Letter"):

        processed = preprocess_image(original)

        st.image(
            processed,
            caption="Processed Model Input",
            width=200
        )

        prediction = model.predict(
            processed.reshape(1, 28, 28, 1),
            verbose=0
        )[0]

        index = np.argmax(prediction)

        letter = string.ascii_uppercase[index]

        st.success(f"Predicted Letter: {letter}")

        st.metric(
            "Model Confidence",
            f"{prediction[index] * 100:.2f}%"
        )

        st.subheader("Top 5 Predictions")

        for i in np.argsort(prediction)[-5:][::-1]:

            name = string.ascii_uppercase[i]

            st.write(
                f"{name}: {prediction[i] * 100:.2f}%"
            )

            st.progress(float(prediction[i]))

st.divider()

st.caption("CodeAlpha | CNN Handwritten Character Recognition")

