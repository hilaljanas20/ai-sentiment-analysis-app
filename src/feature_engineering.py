from sklearn.feature_extraction.text import TfidfVectorizer

def create_vectorizer():
    return TfidfVectorizer(max_features=5000)

def fit_transform(vectorizer, texts):
    return vectorizer.fit_transform(texts)

def transform(vectorizer, texts):
    return vectorizer.transform(texts)