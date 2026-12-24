import tensorflow_datasets as tfds
import os

print("Downloading EMNIST Letters Dataset...")

dataset, info = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True,
    with_info=True,
    data_dir="dataset/tensorflow_datasets"
)

print("\n===== DATASET DOWNLOAD COMPLETED =====")

print("Training Samples:", info.splits["train"].num_examples)
print("Testing Samples:", info.splits["test"].num_examples)
print("Image Shape:", info.features["image"].shape)
print("Number of Classes:", info.features["label"].num_classes)

