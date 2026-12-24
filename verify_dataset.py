import tensorflow_datasets as tfds

builder = tfds.builder(
    "emnist/letters",
    data_dir="dataset/tensorflow_datasets"
)

print("Dataset:", builder.name)
print("Version:", builder.version)
print("Label names:")
print(builder.info.features["label"].names)

print("\nAvailable splits:")
print(builder.info.splits)

