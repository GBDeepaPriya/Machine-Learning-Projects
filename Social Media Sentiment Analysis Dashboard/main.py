"""
Main Execution File
Runs the full Social Media Sentiment Analysis pipeline.
"""

import os

# Correct imports
from src.generate_dataset import generate_dataset
from src.data_preprocessing import preprocess_dataset
from src.model_training import train_model


def create_required_folders():
    """
    Create required folders if missing
    """

    folders = [
        "data/raw",
        "data/processed",
        "models",
        "outputs",
        "images"
    ]

    for folder in folders:

        if not os.path.exists(folder):

            os.makedirs(folder)

            print(f"Created folder: {folder}")


def run_pipeline():

    print("\n==============================")
    print(" SOCIAL MEDIA SENTIMENT PIPELINE ")
    print("==============================")

    # Step 0 — Create folders
    create_required_folders()

    # Step 1 — Generate dataset
    print("\nStep 1 — Generating Dataset...")

    generate_dataset(num_samples=600)

    print("Dataset generated!")

    # Step 2 — Preprocess data
    print("\nStep 2 — Preprocessing Data...")

    preprocess_dataset()

    print("Data preprocessed!")

    # Step 3 — Train model
    print("\nStep 3 — Training Model...")

    train_model()

    print("Model trained successfully!")

    print("\nPipeline completed!")

    print("\nNext run dashboard using:")
    print("streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    run_pipeline()