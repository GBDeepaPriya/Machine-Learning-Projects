import joblib
import pandas as pd

# Load model
model = joblib.load(
    "models/sentiment_model.pkl"
)

vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)


def predict_single(text):
    """
    Predict sentiment of single text
    """

    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)[0]

    return prediction


def predict_batch(df):
    """
    Predict sentiment for dataframe
    """

    df["Predicted_Sentiment"] = model.predict(
        vectorizer.transform(df["text"])
    )

    return df