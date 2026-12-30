
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "data" / "reviews.csv"

OUTPUT_FILE = BASE_DIR / "data" / "cleaned_reviews.csv"


def load_dataset():

    print("\nLoading dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "reviews.csv not found inside dataset folder"
        )

    df = pd.read_csv(INPUT_FILE)

    print("Dataset loaded successfully!")

    return df


def inspect_dataset(df):

    print("\n========== DATASET INFORMATION ==========")

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn information:")
    print(df.info())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())


def clean_dataset(df):

    print("\n========== DATA CLEANING ==========")

    # 1. Keep required columns
    df = df[["review", "sentiment"]].copy()

    # 2. Remove missing values
    df = df.dropna(subset=["review", "sentiment"])

    # 3. Remove empty reviews
    df["review"] = df["review"].astype(str).str.strip()

    # 4. Normalize sentiment labels
    df["sentiment"] = (
        df["sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df = df[df["review"] != ""]

    # 5. Keep only valid sentiment classes
    valid_labels = ["positive", "negative", "neutral"]

    df = df[df["sentiment"].isin(valid_labels)]

    # 6. Find conflicting labels
    label_counts = df.groupby("review")["sentiment"].nunique()

    conflicting_reviews = label_counts[label_counts > 1].index

    print(
        "\nConflicting review texts:",
        len(conflicting_reviews)
    )

    # Exclude conflicting examples for now
    df = df[~df["review"].isin(conflicting_reviews)]

    # 7. Remove duplicate reviews
    duplicate_count = df.duplicated(
        subset=["review"]
    ).sum()

    print("Duplicate reviews:", duplicate_count)

    df = df.drop_duplicates(
        subset=["review"],
        keep="first"
    )

    # 8. Reset index
    df = df.reset_index(drop=True)

    print("\nCleaning completed!")

    print("\nFinal dataset shape:")
    print(df.shape)

    print("\nFinal sentiment distribution:")
    print(df["sentiment"].value_counts())

    return df


def save_dataset(df):

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nCleaned dataset saved successfully!")
    print("Location:", OUTPUT_FILE)


def main():

    df = load_dataset()

    inspect_dataset(df)

    cleaned_df = clean_dataset(df)

    save_dataset(cleaned_df)


if __name__ == "__main__":
    main()
