# Brain Tumor Detection Using CNN

## Overview

This project is an AI-powered Brain Tumor Detection System that classifies MRI brain scans as Tumor or No Tumor using a Convolutional Neural Network (CNN).

The model is trained using Brain MRI images and deployed through a Flask web application where users can upload MRI scans and receive instant predictions.

## Features

* MRI Image Classification
* Tumor / No Tumor Prediction
* CNN-based Deep Learning Model
* Flask Web Application
* Image Upload Functionality
* Confidence Score Display

## Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Flask
* HTML
* CSS

## Project Structure

Brain_Tumor_Detection/
├── app.py
├── train_model.py
├── predict.py
├── model/
├── templates/
├── static/
├── screenshots/
└── requirements.txt

## Dataset

Brain MRI Images for Brain Tumor Detection Dataset

## How to Run

1. Clone the repository

2. Create virtual environment

   venv\Scripts\activate

3. Install dependencies

   pip install -r requirements.txt

4. Run application

   python app.py

5. Open

   http://127.0.0.1:5000

## Results

The CNN model successfully classifies MRI images into:

* Tumor Detected
* No Tumor Detected

with approximately 88% test accuracy.

## Future Enhancements

* Transfer Learning using MobileNetV2
* Multi-class Tumor Classification
* Cloud Deployment
* Medical Report Generation

## Author

Keerthi Basava
