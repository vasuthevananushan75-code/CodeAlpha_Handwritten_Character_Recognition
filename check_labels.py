import tensorflow_datasets as tfds
import numpy as np

(train_ds, test_ds), info = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True,
    with_info=True,
    data_dir="dataset/tensorflow_datasets",
    download=False
)

print("\n===== LABEL DIAGNOSTICS =====")

train_labels = np.array([
    int(label.numpy()) for image, label in train_ds
])

test_labels = np.array([
    int(label.numpy()) for image, label in test_ds
])

print("\nTraining labels:")
print(np.unique(train_labels, return_counts=True))

print("\nTesting labels:")
print(np.unique(test_labels, return_counts=True))

print("\nMissing test labels:")
print(sorted(set(range(1, 27)) - set(test_labels)))

print("\nTraining total:", len(train_labels))
print("Testing total:", len(test_labels))

