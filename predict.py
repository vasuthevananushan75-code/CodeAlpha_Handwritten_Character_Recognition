import tensorflow as tf
import numpy as np
import string
from PIL import Image

print("===== HANDWRITTEN LETTER RECOGNITION =====")

model = tf.keras.models.load_model(
    "models/best_cnn_model.keras"
)

file_path = input("\nEnter image path: ").strip().strip('"')

try:
    image = Image.open(file_path).convert("L")

    # Resize without changing orientation or polarity
    image = image.resize((28, 28), Image.Resampling.LANCZOS)

    image_array = np.array(image).astype("float32") / 255.0

    image_array = image_array.reshape(1, 28, 28, 1)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_class = np.argmax(predictions)
    confidence = predictions[predicted_class] * 100

    letter = string.ascii_uppercase[predicted_class]

    print("\n===== PREDICTION RESULT =====")
    print("Predicted Letter:", letter)
    print(f"Confidence: {confidence:.2f}%")

    print("\nTop 5 Predictions:")

    for index in np.argsort(predictions)[-5:][::-1]:
        print(
            f"{string.ascii_uppercase[index]}: "
            f"{predictions[index] * 100:.2f}%"
        )

except Exception as error:
    print("Error:", error)

