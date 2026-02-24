# 🧠 AI Sentiment Analysis App

An end-to-end **Natural Language Processing (NLP)** project that analyzes the sentiment of user-provided text using Machine Learning and deploys predictions through an interactive web interface built with Streamlit.

This project demonstrates a complete ML pipeline from data processing to deployment.

---

## 🚀 Project Overview

The system classifies text into **Positive** or **Negative** sentiment using traditional NLP techniques and a trained machine learning model.

Key stages covered:

* Data preprocessing and cleaning
* Feature engineering using TF-IDF
* Model training and evaluation
* Model persistence
* Inference pipeline
* Interactive web deployment

---

## ✨ Features

✅ Text cleaning and preprocessing pipeline
✅ Stopword removal using NLTK
✅ TF-IDF vectorization
✅ Logistic Regression classifier
✅ Model evaluation utilities
✅ Real-time sentiment prediction
✅ Interactive Streamlit web interface
✅ Modular and scalable code structure

---

## 🖥️ Application Demo

### 🟢 Positive Sentiment Prediction

![Positive Output](output1.png)

---

### 🔴 Negative Sentiment Prediction

![Negative Output](output2.png)

---

## 🧩 Tech Stack

* Python
* Scikit-learn
* NLTK
* Pandas & NumPy
* Streamlit
* TF-IDF Vectorization
* Joblib

---

## 📊 Dataset

IMDB Movie Reviews Dataset
50,000 labeled reviews for binary sentiment classification.

---

## 📂 Project Structure

```id="hfb6mh"
Sentiment-Analysis-App/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── sentiment_analysis.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── inference.py
│
├── models/
│   └── sentiment_model.pkl
│
├── app/
│   └── streamlit_app.py
│
├── requirements.txt
└── README.md
```

---
## 📊 Dataset

IMDB Movie Reviews Dataset (50K labeled reviews)

Download from:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
## ⚙️ Installation

Clone the repository:

```id="s1ffy1"
git clone https://github.com/hilaljanas20/ai-sentiment-analysis-app
cd ai-sentiment-analysis-app
```

Install dependencies:

```id="ihbsy9"
pip install -r requirements.txt
```

---

## 🧠 Train the Model

```id="cvb7z8"
python src/train_model.py
```

This will train the model and save it in the `models/` directory.

---

## 📈 Evaluate the Model

```id="g3zkp8"
python src/evaluate.py
```

Displays accuracy and classification metrics.

---

## 🔎 Run Inference (Command Line)

```id="pbn1du"
python src/inference.py
```

Allows real-time sentiment prediction from terminal input.

---

## 🌐 Run the Web Application

Launch the Streamlit app:

```
python -m streamlit run app/streamlit_app.py
```

After running the command, Streamlit will start a local web server and display URLs in the terminal, for example:

```
You can now view your Streamlit app in your browser.

Local URL: http://localhost:8501
Network URL: http://192.xxx.x.x:8501
```

### 🔹 Access the Application

* Open the **Local URL** in your browser if running on the same machine:

  http://localhost:8501

* Use the **Network URL** to access the app from another device on the same network.

If the browser does not open automatically, copy and paste the Local URL into your browser manually.

---

## 🎯 How It Works

1. User enters text
2. Text is cleaned and preprocessed
3. TF-IDF converts text into numerical features
4. Trained model predicts sentiment
5. Result displayed instantly

---

## 👨‍💻 Author

Developed as an end-to-end NLP project demonstrating machine learning deployment capabilities.

---

## ⭐ Future Improvements

* Neutral sentiment classification
* Multilingual sentiment analysis
* Deep learning / Transformer models
* Confidence score visualization
* Batch sentiment analysis for files
* API deployment

---

⭐ If you found this project useful, consider giving it a star!
