import numpy as np
import tensorflow as tf

from collections import Counter

# Load dataset
X = np.load("X_train.npy")
y = np.load("y_train.npy")

print("========== DATASET CHECK ==========")

print("Dataset shape:", X.shape)
print("Minimum pixel value:", X.min())
print("Maximum pixel value:", X.max())
print("Mean pixel value:", X.mean())

# Load model
model = tf.keras.models.load_model(
    "model.h5",
    compile=False
)

print("\n========== MODEL CHECK ==========")

print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# Prepare sample images without additional normalization
if X.ndim == 3:
    X = np.expand_dims(X, axis=-1)

X = X.astype("float32")

predictions = model.predict(X[:100], verbose=0)
predicted_classes = np.argmax(predictions, axis=1)

print("\n========== PREDICTION CHECK ==========")

print("Predicted class distribution:")
print(Counter(predicted_classes))

print("Unique predicted classes:", np.unique(predicted_classes))

print("\nCheck completed.")