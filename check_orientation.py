import numpy as np
import matplotlib.pyplot as plt
import string

data = np.load("dataset/processed/emnist_letters.npz")

X = data["X_train"]
y = data["y_train"]

letters = string.ascii_uppercase

plt.figure(figsize=(12, 8))

for i in range(12):

    image = X[i].squeeze()
    label = letters[y[i]]

    # Original image
    plt.subplot(3, 8, i * 2 + 1)
    plt.imshow(image, cmap="gray")
    plt.title(f"Original: {label}")
    plt.axis("off")

    # Transposed image
    plt.subplot(3, 8, i * 2 + 2)
    plt.imshow(image.T, cmap="gray")
    plt.title(f"Transpose: {label}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/orientation_check.png", dpi=150)
plt.show()

print("Orientation comparison saved!")
