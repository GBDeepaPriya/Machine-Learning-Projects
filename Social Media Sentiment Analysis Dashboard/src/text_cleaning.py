import re
import string
import nltk

from nltk.corpus import stopwords

# Automatically download stopwords if missing
try:
    stop_words = set(stopwords.words("english"))

except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))


def clean_text(text):
    """
    Clean social media text.
    """

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+",
        "",
        text
    )

    # Remove numbers
    text = re.sub(
        r"\d+",
        "",
        text
    )

    # Remove punctuation
    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation
        )
    )

    # Remove stopwords
    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    cleaned_text = " ".join(words)

    return cleaned_text