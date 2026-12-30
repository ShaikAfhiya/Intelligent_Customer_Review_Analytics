
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------
# 1. Define project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "cleaned_reviews.csv"
MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.joblib"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------
# 2. Load dataset and model
# --------------------------------

def load_data():

    print("\nLoading cleaned dataset...")

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["review", "sentiment"])

    X = df["review"].astype(str)
    y = df["sentiment"].astype(str)

    print("Dataset loaded successfully!")
    print("Total records:", len(df))

    return X, y


def load_model():

    print("\nLoading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    return model


# --------------------------------
# 3. Create test dataset
# --------------------------------

def get_test_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTest records:", len(X_test))

    return X_test, y_test


# --------------------------------
# 4. Evaluate model
# --------------------------------

def evaluate_model(model, X_test, y_test):

    print("\nGenerating predictions...")

    y_pred = model.predict(X_test)

    print("\n========== MODEL PERFORMANCE ==========")

    print("Accuracy:",
          round(accuracy_score(y_test, y_pred), 4))

    print("Macro Precision:",
          round(precision_score(
              y_test, y_pred, average="macro", zero_division=0
          ), 4))

    print("Macro Recall:",
          round(recall_score(
              y_test, y_pred, average="macro", zero_division=0
          ), 4))

    print("Macro F1 Score:",
          round(f1_score(
              y_test, y_pred, average="macro", zero_division=0
          ), 4))

    print("\n========== CLASSIFICATION REPORT ==========")

    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    return y_pred


# --------------------------------
# 5. Generate confusion matrix
# --------------------------------

def create_confusion_matrix(y_test, y_pred):

    labels = ["negative", "neutral", "positive"]

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    print("\n========== CONFUSION MATRIX ==========")
    print(cm)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")
    plt.title("Customer Review Sentiment Confusion Matrix")

    plt.tight_layout()

    output_path = REPORTS_DIR / "confusion_matrix.png"

    plt.savefig(output_path, dpi=300)

    plt.show()

    print("\nConfusion matrix saved at:", output_path)


# --------------------------------
# 6. Find incorrect predictions
# --------------------------------

def analyze_errors(X_test, y_test, y_pred):

    results = pd.DataFrame({
        "review": X_test.values,
        "actual_sentiment": y_test.values,
        "predicted_sentiment": y_pred
    })

    errors = results[
        results["actual_sentiment"] !=
        results["predicted_sentiment"]
    ]

    print("\n========== INCORRECT PREDICTIONS ==========")

    print("Total incorrect predictions:", len(errors))

    print("\nSample incorrect predictions:")

    print(errors.head(10).to_string(index=False))

    error_path = REPORTS_DIR / "incorrect_predictions.csv"

    errors.to_csv(error_path, index=False)

    print("\nError analysis saved at:", error_path)


# --------------------------------
# 7. Main function
# --------------------------------

def main():

    X, y = load_data()

    model = load_model()

    X_test, y_test = get_test_data(X, y)

    y_pred = evaluate_model(
        model,
        X_test,
        y_test
    )

    create_confusion_matrix(
        y_test,
        y_pred
    )

    analyze_errors(
        X_test,
        y_test,
        y_pred
    )


if __name__ == "__main__":
    main()
