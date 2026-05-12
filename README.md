# Solar Panel Defect Detection

A lightweight computer vision application built with Streamlit and TensorFlow to classify defects on solar panels.

## ✅ Project Overview

This repository demonstrates a practical machine learning solution for solar panel inspection. The app allows users to upload an image of a solar panel and classifies it into one of six categories:

- `Bird-drop`
- `Clean`
- `Dusty`
- `Electrical-damage`
- `Physical-Damage`
- `Snow-Covered`

The user can choose between three trained models:

- `CNN`
- `MobileNet`
- `EfficientNet`

## 📁 Repository Structure

- `app.py` - Streamlit application entrypoint for image upload and defect prediction.
- `Data/` - Organized dataset folders for each defect class.
- `models/` - Saved TensorFlow/Keras models used for inference.
- `venv/` - Python virtual environment for project dependencies.

## 🧠 How It Works

1. The Streamlit UI loads and displays a model selection sidebar.
2. The user uploads a solar panel image (`jpg`, `png`, or `jpeg`).
3. The selected model processes the image and predicts the defect class.
4. The app displays the predicted defect and confidence score.

## 🚀 Run the Application

1. Activate the virtual environment:

```powershell
& .\venv\Scripts\Activate.ps1
```

2. Install dependencies if required:

```powershell
pip install streamlit tensorflow pillow numpy
```

3. Start the Streamlit app:

```powershell
streamlit run app.py
```

4. Open the provided local URL in your browser.

## 🛠️ Technical Stack

- Python
- Streamlit
- TensorFlow / Keras
- NumPy
- Pillow

## 💡 What Recruiters Should Know

- This project is a complete end-to-end demo: data, trained models, and user-facing UI.
- It highlights skills in image classification, model deployment, and practical application design.
- The app is easy to extend with new defect categories or improved models.

## 📌 Notes

- The model weights are stored in `models/` and loaded dynamically based on the selected model.
- Input images are resized to `224x224` before inference.
- The classification output is displayed with both label and confidence.

---
