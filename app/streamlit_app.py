import streamlit as st
import joblib
import sys
import os

# ===== FIX IMPORT PATH =====
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, "..", "src")
sys.path.append(src_path)

from data_preprocessing import clean_text

# ===== LOAD MODEL =====
model = joblib.load(os.path.join(current_dir, "..", "models", "sentiment_model.pkl"))
vectorizer = joblib.load(os.path.join(current_dir, "..", "models", "vectorizer.pkl"))

# ===== UI =====
st.set_page_config(page_title="Sentiment Analysis App")

st.title("AI Sentiment Analysis App")
st.write("Analyze sentiment of any text using NLP")

text = st.text_area("Enter your text here")

if st.button("Analyze"):

    clean = clean_text(text)
    vec = vectorizer.transform([clean])

    prediction = model.predict(vec)[0]

    if prediction == "positive":
        st.success("Positive Sentiment 😊")
    else:
        st.error("Negative Sentiment 😡")