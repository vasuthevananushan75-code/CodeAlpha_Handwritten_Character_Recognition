import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import string
import os

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

print("Loading CNN model...")

model = tf.keras.models.load_model(
    "models/best_cnn_model.keras"
)

data = np.load("dataset/processed/emnist_letters.npz")

X_test = data["X_test"]
y_test = data["y_test"]

letters = list(string.ascii_uppercase)

print("\nEvaluating model...")

predictions = model.predict(
    X_test,
    batch_size=128,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_test, y_pred)

print("\n===== CNN EVALUATION RESULTS =====")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=list(range(26)),
    target_names=letters,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(26))
)

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(16, 14))

sns.heatmap(
    cm,
    cmap="Blues",
    annot=True,
    fmt="d",
    xticklabels=letters,
    yticklabels=letters
)

plt.title("EMNIST CNN Confusion Matrix")
plt.xlabel("Predicted Letter")
plt.ylabel("Actual Letter")
plt.tight_layout()

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=200
)

plt.close()

# Save classification report
report = classification_report(
    y_test,
    y_pred,
    labels=list(range(26)),
    target_names=letters,
    zero_division=0,
    output_dict=True
)

import pandas as pd

pd.DataFrame(report).transpose().to_csv(
    "outputs/classification_report.csv"
)

# Save evaluation summary
with open("outputs/evaluation_summary.txt", "w") as file:
    file.write("HANDWRITTEN CHARACTER RECOGNITION\n")
    file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n")
    file.write("Classes: A-Z\n")
    file.write("Test Samples: " + str(len(y_test)) + "\n")

print("\n===== EVALUATION COMPLETED =====")
print("Confusion Matrix: outputs/confusion_matrix.png")
print("Classification Report: outputs/classification_report.csv")
print("Summary: outputs/evaluation_summary.txt")

