import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer


def create_features():

    # Load cleaned dataset
    df = pd.read_csv(
        "data/processed/cleaned_data.csv"
    )

    print("Loaded cleaned dataset")

    # Initialize TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=5000
    )

    # Convert text → numerical features
    X = vectorizer.fit_transform(
        df["cleaned_text"]
    )

    y = df["sentiment"]

    # Save vectorizer
    joblib.dump(
        vectorizer,
        "models/tfidf_vectorizer.pkl"
    )

    print("TF-IDF Vectorizer saved!")

    return X, y


if __name__ == "__main__":
    create_features()