import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model/brain_tumor_model.h5")

image_path = "dataset/yes/Y1.jpg"   # Change if needed

img = cv2.imread(image_path)

img = cv2.resize(img, (128,128))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)

score = prediction[0][0]

print("Prediction Score:", score)

if score > 0.5:
    print("Tumor Detected")
else:
    print("No Tumor Detected")