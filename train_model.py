import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

# -------------------
# Load Dataset
# -------------------

data = []
labels = []

dataset_path = "dataset"

for category in ["yes", "no"]:

    path = os.path.join(dataset_path, category)

    label = 1 if category == "yes" else 0

    for img_name in os.listdir(path):

        try:
            img_path = os.path.join(path, img_name)

            image = cv2.imread(img_path)

            image = cv2.resize(image, (128, 128))

            data.append(image)
            labels.append(label)

        except:
            pass

data = np.array(data, dtype="float32") / 255.0
labels = np.array(labels)

print("Total Images:", len(data))

# -------------------
# Split Dataset
# -------------------

X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# -------------------
# CNN Model
# -------------------

model = Sequential()

model.add(
    Conv2D(
        32,
        (3,3),
        activation="relu",
        input_shape=(128,128,3)
    )
)

model.add(MaxPooling2D(pool_size=(2,2)))

model.add(
    Conv2D(
        64,
        (3,3),
        activation="relu"
    )
)

model.add(MaxPooling2D(pool_size=(2,2)))

model.add(
    Conv2D(
        128,
        (3,3),
        activation="relu"
    )
)

model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Flatten())

model.add(Dense(128, activation="relu"))

model.add(Dropout(0.5))

model.add(Dense(1, activation="sigmoid"))

# -------------------
# Compile
# -------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -------------------
# Train
# -------------------

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=16
)

# -------------------
# Evaluate
# -------------------

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print(f"\nTest Accuracy: {accuracy:.4f}")

# -------------------
# Save Model
# -------------------

os.makedirs("model", exist_ok=True)

model.save(
    "model/brain_tumor_model.h5"
)

print("Model Saved Successfully!")

# -------------------
# Accuracy Graph
# -------------------

plt.figure(figsize=(8,5))

plt.plot(
    history.history["accuracy"],
    label="Train Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Accuracy Graph")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("accuracy_graph.png")

plt.show()