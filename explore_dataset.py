import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import numpy as np

print("Loading EMNIST Dataset...")

(train_ds, test_ds), info = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True,
    with_info=True,
    data_dir="dataset/tensorflow_datasets",
    download=False
)

print("\n===== DATASET INFORMATION =====")

print("Training Samples:", info.splits["train"].num_examples)
print("Testing Samples:", info.splits["test"].num_examples)
print("Image Shape:", info.features["image"].shape)
print("Number of Classes:", info.features["label"].num_classes)

# Display sample images
plt.figure(figsize=(12, 6))

for i, (image, label) in enumerate(
    train_ds.take(12)
):
    plt.subplot(3, 4, i + 1)

    plt.imshow(
        np.squeeze(image.numpy()),
        cmap="gray"
    )

    plt.title(f"Label: {label.numpy()}")
    plt.axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/dataset_samples.png",
    dpi=150
)

plt.show()

print("\nSample images saved successfully!")
