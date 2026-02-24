import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from data_preprocessing import clean_text
from feature_engineering import create_vectorizer, fit_transform


def train():

    # ===== Get current file directory =====
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # ===== Build dataset path =====
    data_path = os.path.join(
        current_dir,
        "..",
        "data",
        "raw",
        "archive",
        "IMDB Dataset.csv"
    )

    # ===== Load dataset =====
    df = pd.read_csv(data_path)

    # ===== Clean text =====
    df['clean_review'] = df['review'].apply(clean_text)

    # ===== Feature Engineering =====
    vectorizer = create_vectorizer()
    X = fit_transform(vectorizer, df['clean_review'])
    y = df['sentiment']

    # ===== Train-test split =====
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ===== Train model =====
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # ===== Save paths =====
    model_path = os.path.join(current_dir, "..", "models", "sentiment_model.pkl")
    vec_path = os.path.join(current_dir, "..", "models", "vectorizer.pkl")

    # ===== Save model =====
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)

    print("Model training completed and saved.")


if __name__ == "__main__":
    train()