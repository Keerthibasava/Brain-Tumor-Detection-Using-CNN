from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

app = Flask(__name__)

# Load trained model
model = load_model("model/brain_tumor_model.h5")

# Upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Check if file is uploaded
    if "file" not in request.files:
        return render_template(
            "index.html",
            prediction="No file uploaded"
        )

    file = request.files["file"]

    # Check if user selected a file
    if file.filename == "":
        return render_template(
            "index.html",
            prediction="No image selected"
        )

    # Save uploaded file
    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(filepath)

    # Read image
    img = cv2.imread(filepath)

    if img is None:
        return render_template(
            "index.html",
            prediction="Unable to read image"
        )

    # Preprocess image
    img = cv2.resize(img, (128, 128))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediction
    prediction = model.predict(img)

    score = float(prediction[0][0])

    # Debug output in terminal
    print("\n==========================")
    print("Uploaded File:", file.filename)
    print("Prediction Score:", score)
    print("==========================\n")

    # Classification
    if score > 0.5:
        result = "Tumor Detected"
        confidence = round(score * 100, 2)
    else:
        result = "No Tumor Detected"
        confidence = round((1 - score) * 100, 2)

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        score=round(score, 6),
        image=file.filename
    )


if __name__ == "__main__":
    app.run(debug=True)