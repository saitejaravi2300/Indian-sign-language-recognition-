import numpy as np
import tensorflow as tf
from collections import Counter

# Load dataset and model
X = np.load("X_train.npy")
y = np.load("y_train.npy")

model = tf.keras.models.load_model(
    "model.h5",
    compile=False
)

# Select samples from different alphabet classes
indices = [100, 1300, 2500, 3700, 4900, 6100,
           7300, 8500, 9700, 10900]

X_sample = X[indices].astype("float32")

# Actual labels
actual = np.argmax(y[indices], axis=1)

# Predictions with original 0-1 values
pred_original = np.argmax(
    model.predict(X_sample, verbose=0),
    axis=1
)

# Predictions with values divided by 255
pred_scaled = np.argmax(
    model.predict(X_sample / 255.0, verbose=0),
    axis=1
)

print("\nActual labels:")
print(actual)

print("\nPredictions with original values:")
print(pred_original)

print("\nPredictions after division by 255:")
print(pred_scaled)

print("\nOriginal prediction distribution:")
print(Counter(pred_original))

print("\nScaled prediction distribution:")
print(Counter(pred_scaled))