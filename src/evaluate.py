import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, classification_report

from data_preprocessing import clean_text

def evaluate():

    df = pd.read_csv("data/raw/imdb.csv")

    model = joblib.load("models/sentiment_model.pkl")
    vectorizer = joblib.load("models/vectorizer.pkl")

    df['clean_review'] = df['review'].apply(clean_text)

    X = vectorizer.transform(df['clean_review'])
    y = df['sentiment']

    y_pred = model.predict(X)

    print("Accuracy:", accuracy_score(y, y_pred))
    print(classification_report(y, y_pred))

if __name__ == "__main__":
    evaluate()