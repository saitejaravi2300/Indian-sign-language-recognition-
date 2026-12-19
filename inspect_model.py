import numpy as np
import tensorflow as tf

X = np.load("X_train.npy")
y = np.load("y_train.npy")

model = tf.keras.models.load_model(
    "model.h5",
    compile=False
)

# Use original dataset values (0–1)
X_sample = X[:100].astype("float32")

predictions = model.predict(X_sample, verbose=0)

actual = np.argmax(y[:100], axis=1)
predicted = np.argmax(predictions, axis=1)
confidence = np.max(predictions, axis=1)

print("Actual labels:", actual[:20])
print("Predicted labels:", predicted[:20])
print("Prediction confidence:", confidence[:20])

print("\nCorrect predictions:",
      np.sum(actual == predicted), "/ 100")

print("Average confidence:",
      np.mean(confidence) * 100, "%")