import os
import cv2
import numpy as np

# Load existing dataset
X = np.load("X_train.npy", mmap_mode="r")
y = np.load("y_train.npy", mmap_mode="r")

letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Convert one-hot labels to class indices
labels = np.argmax(y, axis=1)

# Create data folders and save one representative image per letter
for class_index, letter in enumerate(letters):

    folder = os.path.join("data", letter)
    os.makedirs(folder, exist_ok=True)

    # Find images belonging to this letter
    indices = np.where(labels == class_index)[0]

    if len(indices) == 0:
        print(f"No images found for {letter}")
        continue

    # Select a representative sample
    image_index = indices[len(indices) // 2]

    image = np.array(X[image_index]).squeeze()

    # Convert normalized pixel values to 8-bit grayscale
    image = np.clip(image * 255, 0, 255).astype(np.uint8)

    # Save image
    output_path = os.path.join(folder, "sign.png")
    cv2.imwrite(output_path, image)

    print(f"Created: {letter}/sign.png")

print("\nISL alphabet image folders created successfully!")