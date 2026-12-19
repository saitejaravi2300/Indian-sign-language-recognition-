import numpy as np
import tensorflow as tf

from sklearn.metrics import classification_report

X = np.load("X_train.npy")
y = np.load("y_train.npy")

y = np.argmax(y, axis=1)

model = tf.keras.models.load_model(
    "model.h5",
    compile=False
)

# Select 100 samples from each alphabet
indices = []

for class_id in range(26):
    class_indices = np.where(y == class_id)[0]
    indices.extend(class_indices[:100])

X_test = X[indices].astype("float32")
y_test = y[indices]

# Predict
predictions = model.predict(X_test, verbose=1)
y_pred = np.argmax(predictions, axis=1)

print("\n========== ALL ALPHABET RESULTS ==========")

print(classification_report(
    y_test,
    y_pred,
    labels=list(range(26)),
    target_names=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
))

accuracy = np.mean(y_test == y_pred)

print("Overall Accuracy:", round(accuracy * 100, 2), "%")
print("Total Samples:", len(y_test))