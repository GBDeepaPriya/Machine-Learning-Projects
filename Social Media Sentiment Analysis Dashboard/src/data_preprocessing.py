import pandas as pd
from src.text_cleaning import clean_text


def preprocess_dataset():

    # Load dataset
    df = pd.read_csv(
        "data/raw/social_media_data.csv"
    )

    print("Original Data:")
    print(df.head())

    # Clean text
    df["cleaned_text"] = df["text"].apply(
        clean_text
    )

    # Save cleaned dataset
    df.to_csv(
        "data/processed/cleaned_data.csv",
        index=False
    )

    print("\nCleaned Data Saved!")


if __name__ == "__main__":
    preprocess_dataset()