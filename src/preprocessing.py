
import re
import html
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download required NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# Initialize NLP tools
stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()

lemmatizer = WordNetLemmatizer()


# 1. Remove HTML tags
def remove_html(text):

    text = html.unescape(str(text))

    clean = re.sub(r"<.*?>", " ", text)

    return clean


# 2. Remove URLs
def remove_urls(text):

    clean = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    return clean


# 3. Convert text to lowercase
def lowercase_text(text):

    return text.lower()


# 4. Remove unnecessary special characters
def remove_special_characters(text):

    clean = re.sub(
        r"[^a-zA-Z0-9\s']",
        " ",
        text
    )

    return clean


# 5. Tokenization
def tokenize_text(text):

    return word_tokenize(text)


# 6. Remove stopwords
def remove_stopwords(tokens):

    # Keep negation words because they change sentiment
    important_words = {
        "not", "no", "nor", "never",
        "don't", "doesn't", "didn't",
        "isn't", "wasn't", "aren't",
        "weren't", "can't", "couldn't",
        "won't", "wouldn't", "shouldn't"
    }

    return [
        word for word in tokens
        if word not in stop_words
        or word in important_words
    ]


# 7. Stemming
def apply_stemming(tokens):

    return [
        stemmer.stem(word)
        for word in tokens
    ]


# 8. Lemmatization
def apply_lemmatization(tokens):

    return [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]


# Complete preprocessing pipeline
def preprocess_text(text):

    text = remove_html(text)

    text = remove_urls(text)

    text = lowercase_text(text)

    text = remove_special_characters(text)

    tokens = tokenize_text(text)

    tokens = remove_stopwords(tokens)

    tokens = apply_lemmatization(tokens)

    return " ".join(tokens)


# Test the complete pipeline
if __name__ == "__main__":

    sample = """
    <p>The Product is AMAZING!
    Delivery was very fast.
    Visit https://example.com</p>
  This product is not good and never works properly
     """

    print("Original Text:")
    print(sample)

    print("\nProcessed Text:")
    print(preprocess_text(sample))
