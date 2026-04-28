import pandas as pd
import random

# Sample sentence templates

positive_sentences = [
    "I love this product",
    "Amazing experience",
    "Fantastic service",
    "Very satisfied with delivery",
    "Great quality",
    "Highly recommend this",
    "Super fast shipping",
    "Excellent customer support",
    "Really happy with purchase",
    "Best product ever"
]

negative_sentences = [
    "I hate this product",
    "Terrible experience",
    "Worst service",
    "Very disappointed",
    "Poor quality",
    "Not satisfied at all",
    "Slow delivery",
    "Bad customer support",
    "Waste of money",
    "Very frustrating"
]

neutral_sentences = [
    "Product is okay",
    "Average experience",
    "Nothing special",
    "It works fine",
    "Quality is normal",
    "Delivery was standard",
    "Not bad not good",
    "Decent performance",
    "Acceptable product",
    "It is usable"
]


def generate_dataset(num_samples=600):
    data = []

    for _ in range(num_samples):

        sentiment = random.choice(
            ["positive", "negative", "neutral"]
        )

        if sentiment == "positive":
            text = random.choice(
                positive_sentences
            )

        elif sentiment == "negative":
            text = random.choice(
                negative_sentences
            )

        else:
            text = random.choice(
                neutral_sentences
            )

        data.append([text, sentiment])

    df = pd.DataFrame(
        data,
        columns=["text", "sentiment"]
    )

    df.to_csv(
        "data/raw/social_media_data.csv",
        index=False
    )

    print("Dataset created successfully!")


if __name__ == "__main__":
    generate_dataset()