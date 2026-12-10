# Deepfake Image and Video Detection Using Deep Learning

## Project Overview
This project uses a Convolutional Neural Network (CNN) to classify images as REAL or FAKE. It also provides a basic video analysis feature using selected video frames.

## Objectives
- Detect real and AI-generated synthetic images.
- Provide basic video frame analysis.
- Display prediction results through a Streamlit web application.

## Technologies Used
- Python
- Deep Learning
- CNN
- PyTorch
- OpenCV
- Streamlit
- NumPy
- Scikit-learn

## Features
- Image classification
- Basic video frame analysis
- REAL or FAKE prediction
- User-friendly web interface

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 90% |
| Weighted Precision | 91% |
| Weighted Recall | 90% |
| Weighted F1-Score | 90% |

## Dataset
The project uses the CIFAKE dataset containing REAL and AI-generated FAKE images.

The dataset is not included in this repository.

## Limitations
- The model is trained on CIFAKE, not a dedicated face-swap deepfake dataset.
- Video analysis uses selected frames.
- Predictions are not guaranteed proof of authenticity.

## How to Run

1. Install Python.
2. Install required libraries:

```bash
pip install -r requirements.txt
