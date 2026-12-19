import numpy as np
import tensorflow as tf

from sklearn.model_selection import KFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# Load dataset
X = np.load("X_train.npy")
y = np.load("y_train.npy")

# Convert labels to class indices
y = np.argmax(y, axis=1)

# Match the training preprocessing
if X.ndim == 3:
    X = np.expand_dims(X, axis=-1)

X = X.astype("float32")

# Recreate the same five-fold split
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

folds = list(kfold.split(X))

# Obtain fifth fold
train_idx, val_idx = folds[4]

X_val = X[val_idx]
y_val = y[val_idx]

print("Fifth fold validation samples:", len(X_val))

# Load saved model
model = tf.keras.models.load_model(
    "model.h5",
    compile=False
)

# Predict validation samples
predictions = model.predict(X_val, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Calculate accuracy
accuracy = accuracy_score(y_val, y_pred)

print("\n===== FIFTH FOLD VALIDATION RESULTS =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

# Classification report
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        y_pred,
        labels=list(range(26)),
        target_names=labels,
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(
    y_val,
    y_pred,
    labels=list(range(26))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

fig, ax = plt.subplots(figsize=(16, 16))
disp.plot(ax=ax, cmap="Blues", xticks_rotation="vertical")

plt.title("ISL CNN - Fifth Fold Validation")
plt.tight_layout()
plt.savefig("fifth_fold_confusion_matrix.png", dpi=300)
plt.show()

print("\nSaved: fifth_fold_confusion_matrix.png")
