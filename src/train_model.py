
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "cleaned_reviews.csv"

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)

REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_data():

    print("\nLoading cleaned dataset...")

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            "cleaned_reviews.csv not found. "
            "Run data_cleaning.py first."
        )

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(
        subset=["review", "sentiment"]
    )

    print("Dataset loaded successfully!")

    print("\nDataset shape:", df.shape)

    print("\nSentiment distribution:")

    print(df["sentiment"].value_counts())

    return df


# ==========================================
# 3. SPLIT DATASET
# ==========================================

def split_data(df):

    X = df["review"].astype(str)

    y = df["sentiment"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )

    print("\nTraining samples:", len(X_train))

    print("Testing samples:", len(X_test))

    return X_train, X_test, y_train, y_test


# ==========================================
# 4. CREATE MACHINE LEARNING MODELS
# ==========================================

def create_models():

    models = {

        "Naive Bayes": MultinomialNB(),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced"
        )

    }

    return models


# ==========================================
# 5. TRAIN AND EVALUATE MODELS
# ==========================================

def train_models(X_train, X_test, y_train, y_test):

    models = create_models()

    results = []

    best_model = None

    best_model_name = None

    best_f1 = -1

    for name, classifier in models.items():

        print("\n================================")

        print("Training:", name)

        print("================================")

        # TF-IDF + ML algorithm
        pipeline = Pipeline([

            (
                "tfidf",

                TfidfVectorizer(

                    ngram_range=(1, 2),

                    max_features=30000,

                    sublinear_tf=True

                )

            ),

            (
                "classifier",

                classifier

            )

        ])

        # Train model
        pipeline.fit(
            X_train,
            y_train
        )

        # Predictions
        predictions = pipeline.predict(X_test)

        # Metrics
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        print("\nAccuracy:", round(accuracy, 4))

        print("Precision:", round(precision, 4))

        print("Recall:", round(recall, 4))

        print("F1 Score:", round(f1, 4))

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        results.append({

            "Model": name,

            "Accuracy": accuracy,

            "Precision": precision,

            "Recall": recall,

            "F1 Score": f1

        })

        # Select best model using macro F1
        if f1 > best_f1:

            best_f1 = f1

            best_model = pipeline

            best_model_name = name

    return results, best_model, best_model_name


# ==========================================
# 6. SAVE RESULTS AND BEST MODEL
# ==========================================

def save_results(results, best_model, best_model_name):

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    print("\n========== MODEL COMPARISON ==========")

    print(results_df.to_string(index=False))

    # Save comparison report
    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    # Save complete pipeline
    joblib.dump(
        best_model,
        MODEL_DIR / "sentiment_pipeline.joblib"
    )

    # Save best model name
    (MODEL_DIR / "best_model_name.txt").write_text(
        best_model_name,
        encoding="utf-8"
    )

    print("\nBest model:", best_model_name)

    print("\nModel saved successfully!")


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    results, best_model, best_model_name = train_models(

        X_train,
        X_test,
        y_train,
        y_test

    )

    save_results(
        results,
        best_model,
        best_model_name
    )


if __name__ == "__main__":

    main()
