
from pathlib import Path
import joblib


# --------------------------------
# 1. Define model path
# --------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.joblib"

# --------------------------------
# 2. Load trained model
# --------------------------------

def load_model():

    print("Loading sentiment model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    return model


# --------------------------------
# 3. Predict sentiment
# --------------------------------

def predict_sentiment(model, review):

    prediction = model.predict([review])[0]

    return prediction


# --------------------------------
# 4. Display prediction
# --------------------------------

def display_result(review, prediction):

    print("\n========== PREDICTION RESULT ==========")

    print("Customer Review:", review)

    print("Predicted Sentiment:", prediction.upper())

    print("=======================================")


# --------------------------------
# 5. Main function
# --------------------------------

def main():

    model = load_model()

    print("\nCUSTOMER REVIEW SENTIMENT ANALYSIS")
    print("Enter 'exit' to stop the program.")

    while True:

        review = input("\nEnter customer review: ").strip()

        if review.lower() == "exit":
            print("\nThank you for using the system!")
            break

        if not review:
            print("Please enter a valid review.")
            continue

        prediction = predict_sentiment(model, review)

        display_result(review, prediction)


if __name__ == "__main__":
    main()
