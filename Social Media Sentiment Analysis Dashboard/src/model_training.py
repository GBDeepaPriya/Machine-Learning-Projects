import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.feature_engineering import create_features


def train_model():

    # Create features
    X, y = create_features()

    print("Features created")

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Data split into train and test")

    # Initialize model
    model = LogisticRegression(
        max_iter=200
    )

    # Train model
    model.fit(
        X_train,
        y_train
    )

    print("Model training completed")

    # Predictions
    y_pred = model.predict(
        X_test
    )

    # Accuracy
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    print("\nModel Accuracy:", accuracy)

    # Classification Report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred
        )
    )

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        y_pred
    )

    # Plot confusion matrix
    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Neutral", "Positive"],
        yticklabels=["Negative", "Neutral", "Positive"]
    )

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    # Save confusion matrix
    plt.savefig(
        "outputs/confusion_matrix.png"
    )

    print("Confusion matrix saved!")

    # Save model
    joblib.dump(
        model,
        "models/sentiment_model.pkl"
    )

    print("Model saved successfully!")


if __name__ == "__main__":
    train_model()