import numpy as np
from PIL import Image

data = np.load("dataset/processed/emnist_letters.npz")

X = data["X_test"]
y = data["y_test"]

image = X[0].squeeze()
label = chr(y[0] + 65)

Image.fromarray(
    (image * 255).astype(np.uint8)
).save("outputs/sample_letter.png")

print("Sample image created!")
print("Actual Letter:", label)
