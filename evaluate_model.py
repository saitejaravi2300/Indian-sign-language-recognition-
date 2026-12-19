import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split

# Alphabet labels
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

print("Loading dataset...")

X = np.load("X_train.npy")
y = np.load("y_train.npy")

# Convert one-hot labels into class indices
y = np.argmax(y, axis=1)

# Ensure image data has the expected shape
if X.ndim == 3:
    X = np.expand_dims(X, axis=-1)

X = X.astype("float32")

# Split dataset into training and testing subsets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Loading trained CNN model...")

model = tf.keras.models.load_model(
    "model.h5",
    compile=False
)

print("Evaluating model...")

predictions = model.predict(X_test, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print(f"Test Samples: {len(X_test)}")
print(f"Accuracy: {accuracy * 100:.2f}%")

# Precision, Recall and F1-score
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(26)),
        target_names=labels,
        zero_division=0
    )
)

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(26))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

fig, ax = plt.subplots(figsize=(16, 16))
disp.plot(ax=ax, cmap="Blues", xticks_rotation="vertical")
plt.title("ISL CNN Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("\nConfusion matrix saved as confusion_matrix.png")
print("Evaluation completed!")