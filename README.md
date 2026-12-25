# ✍️ Handwritten Digit Recognition System

## 📌 Project Overview
This project uses Machine Learning to recognize handwritten digits (0–9) from uploaded images.

It uses the MNIST dataset and a Random Forest Classifier to predict handwritten numbers.

## 🚀 Features
- Upload handwritten digit images.
- Automatic image preprocessing.
- Image cropping and centering.
- Machine Learning-based digit prediction.
- Prediction probability display.
- Interactive Streamlit web application.

## 🛠️ Technologies Used
- Python
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Pillow
- Joblib

## 🧠 Machine Learning Model
- Dataset: MNIST
- Algorithm: Random Forest Classifier
- Training images: 60,000
- Testing images: 10,000
- Classes: Digits 0–9

## 📂 Project Structure
```text
Handwritten-Digit-Recognition/
│
├── app.py
├── train_model.py
├── test_model.py
├── digit_model.pkl
├── requirements.txt
└── README.md
```

## ▶️ How to Run Locally

1. Clone the repository:
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

## 👩‍💻 Author
Created as an AI/ML learning project.

## 🎯 Project Goal
To understand image preprocessing, machine learning classification, model training, and deployment using Streamlit.
