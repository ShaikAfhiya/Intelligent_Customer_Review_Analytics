
import pandas as pd

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

# Sample customer reviews
reviews = [
    "product quality is good",
    "product quality is excellent",
    "product quality is bad",
    "delivery is very fast"
]


# =================================
# 1. COUNT VECTORIZER
# =================================

print("\n========== COUNT VECTORIZER ==========")

count_vectorizer = CountVectorizer()

count_matrix = count_vectorizer.fit_transform(reviews)

count_df = pd.DataFrame(
    count_matrix.toarray(),
    columns=count_vectorizer.get_feature_names_out()
)

print(count_df)


# =================================
# 2. TF-IDF VECTORIZER
# =================================

print("\n========== TF-IDF VECTORIZER ==========")

tfidf_vectorizer = TfidfVectorizer()

tfidf_matrix = tfidf_vectorizer.fit_transform(reviews)

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf_vectorizer.get_feature_names_out()
)

print(tfidf_df.round(3))


# =================================
# 3. COMPARE BOTH METHODS
# =================================

print("\n========== COMPARISON ==========")

print("\nCount Vectorizer Shape:")
print(count_matrix.shape)

print("\nTF-IDF Vectorizer Shape:")
print(tfidf_matrix.shape)


# =================================
# 4. DISPLAY VOCABULARY
# =================================

print("\nVocabulary:")

print(tfidf_vectorizer.vocabulary_)


if __name__ == "__main__":
    pass
