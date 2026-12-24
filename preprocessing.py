import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import os

print("Loading EMNIST dataset...")

(train_ds, test_ds), info = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True,
    with_info=True,
    data_dir="dataset/tensorflow_datasets",
    download=False
)

def convert_dataset(dataset):

    images = []
    labels = []

    for image, label in dataset:

        images.append(image.numpy())
        labels.append(label.numpy())

    return np.array(images), np.array(labels)

print("\nProcessing training images...")
X_train, y_train = convert_dataset(train_ds)

print("Processing testing images...")
X_test, y_test = convert_dataset(test_ds)

# Normalize images
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

print("\n===== PREPROCESSING RESULTS =====")

print("Training Images:", X_train.shape)
print("Testing Images:", X_test.shape)

print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

print("Pixel Minimum:", X_train.min())
print("Pixel Maximum:", X_train.max())

print("\nUnique Training Labels:")
print(np.unique(y_train, return_counts=True))

print("\nUnique Testing Labels:")
print(np.unique(y_test, return_counts=True))

# Display sample images
os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(12, 6))

for i in range(12):

    plt.subplot(3, 4, i + 1)

    plt.imshow(
        X_train[i].squeeze(),
        cmap="gray"
    )

    plt.title(f"Raw Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/preprocessed_samples.png",
    dpi=150
)

plt.close()

print("\nSample images saved!")
print("Saved: outputs/preprocessed_samples.png")

