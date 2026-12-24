import tensorflow_datasets as tfds
import numpy as np
from sklearn.model_selection import train_test_split
import os

print("Loading EMNIST training data...")

dataset = tfds.load(
    "emnist/letters",
    split="train",
    as_supervised=True,
    data_dir="dataset/tensorflow_datasets",
    download=False
)

images = []
labels = []

for image, label in dataset:
    images.append(image.numpy())
    labels.append(label.numpy())

X = np.array(images, dtype=np.uint8)
y = np.array(labels, dtype=np.int64)

# Convert labels 1-26 into 0-25
y = y - 1

# Stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Normalize images
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

os.makedirs("dataset/processed", exist_ok=True)

np.savez_compressed(
    "dataset/processed/emnist_letters.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

print("\n===== FINAL DATASET PREPARATION =====")

print("Training:", X_train.shape)
print("Testing:", X_test.shape)

print("Training Classes:", np.unique(y_train))
print("Testing Classes:", np.unique(y_test))

print("\nTraining Distribution:")
print(np.bincount(y_train))

print("\nTesting Distribution:")
print(np.bincount(y_test))

print("\nSaved: dataset/processed/emnist_letters.npz")

