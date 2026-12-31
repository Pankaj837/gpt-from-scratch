import re

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)  # word_tokenize needs this on NLTK >= 3.8.2
nltk.download("stopwords", quiet=True)

# Text preprocessing
text = "Natural Language Processing is AMAZING! It helps computers understand text."
clean_text = re.sub(r"[^\w\s]", "", text.lower())
print("Cleaned:", clean_text)

# Tokenization
tokens = word_tokenize(clean_text)
stop_words = set(stopwords.words("english"))
filtered_tokens = [w for w in tokens if w not in stop_words]
print("Tokens:", filtered_tokens)

# TF-IDF
documents = [
    "machine learning is powerful",
    "natural language processing helps computers",
    "text analysis requires preprocessing",
]
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)
print("Features:", vectorizer.get_feature_names_out())

# Basic sentiment analysis. The sentences must share words: a test sentence with only unseen words becomes an all-zero
# vector, and the classifier can then only guess.
sentiment_data = [
    ("I love this product", "positive"),
    ("Great quality and great service", "positive"),
    ("Good value for money", "positive"),
    ("I love the quality", "positive"),
    ("Good product and fast delivery", "positive"),
    ("Great value, I love it", "positive"),
    ("Terrible quality", "negative"),
    ("Poor service and slow delivery", "negative"),
    ("Bad product, waste of money", "negative"),
    ("Terrible service, very bad", "negative"),
    ("Poor quality, bad value", "negative"),
    ("The delivery was slow and terrible", "negative"),
]

texts, labels = zip(*sentiment_data)
# stratify: both classes in each part; random_state: same split every run
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=4, stratify=labels, random_state=42)

tfidf = TfidfVectorizer()
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

classifier = MultinomialNB()
classifier.fit(X_train_vec, y_train)
predictions = classifier.predict(X_test_vec)
for sentence, actual, predicted in zip(X_test, y_test, predictions):
    print(f"actual={actual} predicted={predicted}  {sentence!r}")
# Four test sentences show how the steps fit together; they are too few to measure accuracy.
print("Correct:", sum(predictions == y_test), "of", len(y_test))
