
import re


# --------------------------------
# 1. Define aspect keywords
# --------------------------------

ASPECT_KEYWORDS = {

    "quality": [
        "quality", "material", "durable", "build"
    ],

    "price": [
        "price", "cost", "expensive", "cheap", "value"
    ],

    "delivery": [
        "delivery", "shipping", "arrived", "package"
    ],

    "battery": [
        "battery", "charging", "backup", "power"
    ],

    "camera": [
        "camera", "photo", "picture", "image"
    ],

    "customer_service": [
        "customer service", "support", "staff", "service"
    ],

    "performance": [
        "performance", "speed", "slow", "fast", "working"
    ],

    "screen": [
        "screen", "display", "brightness"
    ],

    "sound": [
        "speaker", "audio", "sound"
    ],

    "design": [
        "design", "appearance", "look", "style"
    ]
}


# --------------------------------
# 2. Define sentiment keywords
# --------------------------------

POSITIVE_WORDS = [
    "good",
    "great",
    "excellent",
    "amazing",
    "best",
    "perfect",
    "fast",
    "durable",
    "satisfied",
    "love",
    "wonderful",
    "beautiful",
    "awesome"
]

NEGATIVE_WORDS = [
    "bad",
    "poor",
    "worst",
    "terrible",
    "slow",
    "broken",
    "damaged",
    "expensive",
    "disappointed",
    "hate",
    "defective",
    "useless"
]


# --------------------------------
# 3. Split review into clauses
# --------------------------------

def split_review(review):

    clauses = re.split(
        r"\b(?:but|however|although|whereas)\b",
        review.lower()
    )

    return clauses


# --------------------------------
# 4. Detect aspects in review
# --------------------------------

def detect_aspects(clause):

    detected_aspects = []

    for aspect, keywords in ASPECT_KEYWORDS.items():

        if any(
            re.search(
                r"\b" + re.escape(keyword) + r"\b",
                clause
            )
            for keyword in keywords
        ):

            detected_aspects.append(aspect)

    return detected_aspects


# --------------------------------
# 5. Analyze sentiment
# --------------------------------

def get_sentiment(clause):

    positive_count = sum(
        bool(re.search(r"\b" + re.escape(word) + r"\b", clause))
        for word in POSITIVE_WORDS
    )

    negative_count = sum(
        bool(re.search(r"\b" + re.escape(word) + r"\b", clause))
        for word in NEGATIVE_WORDS
    )

    if positive_count > negative_count:
        return "positive"

    elif negative_count > positive_count:
        return "negative"

    else:
        return "neutral"


# --------------------------------
# 6. Analyze aspects
# --------------------------------

def analyze_aspects(review):

    results = {}

    clauses = split_review(review)

    for clause in clauses:

        aspects = detect_aspects(clause)

        if not aspects:
            continue

        sentiment = get_sentiment(clause)

        for aspect in aspects:

            results[aspect] = sentiment

    return results


# --------------------------------
# 7. Find unknown aspects
# --------------------------------

def find_unrecognized_aspects(review, results):

    known_keywords = []

    for keywords in ASPECT_KEYWORDS.values():
        known_keywords.extend(keywords)

    words = re.findall(r"\b[a-z]+\b", review.lower())

    unknown_words = []

    for word in words:

        if word not in known_keywords:
            continue

    if not results:
        return True

    return False


# --------------------------------
# 8. Display results
# --------------------------------

def display_results(review):

    results = analyze_aspects(review)

    print("\n========== ASPECT ANALYSIS ==========")

    print("\nCustomer Review:", review)

    if not results:

        print("\nNo known aspects found.")

    else:

        for aspect, sentiment in results.items():

            print(
                aspect.replace("_", " ").title(),
                ":",
                sentiment.upper()
            )

    print("\nNote: Only predefined aspects are analyzed.")

    return results


# --------------------------------
# 9. Main function
# --------------------------------

def main():

    print("CUSTOMER REVIEW ASPECT ANALYSIS")

    print("Enter 'exit' to stop the program.")

    while True:

        review = input("\nEnter customer review: ").strip()

        if review.lower() == "exit":
            print("Thank you!")
            break

        if not review:
            print("Please enter a valid review.")
            continue

        display_results(review)


if __name__ == "__main__":
    main()
