import joblib
from data_preprocessing import clean_text

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

def predict_sentiment(text):

    text = clean_text(text)
    text_vec = vectorizer.transform([text])

    prediction = model.predict(text_vec)[0]

    return prediction


if __name__ == "__main__":
    while True:
        text = input("Enter text (or type exit): ")
        if text.lower() == "exit":
            break

        result = predict_sentiment(text)
        print("Sentiment:", result)