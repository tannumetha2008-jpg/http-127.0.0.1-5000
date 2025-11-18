# train_model.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from joblib import dump
import numpy as np

# Tiny demo dataset (replace with a larger, real dataset for production)
texts = [
    "Breaking: Government announces tax cuts after economic boom",  # real-like
    "Study shows exercise improves mental health",                 # real-like
    "Celeb claims cure for diabetes discovered in kitchen",        # fake-like
    "Shocking: politician admits to alien deal",                   # fake-like
    "Local hospital wins award for patient care",                  # real-like
    "This miracle herb removes all cancer in weeks",               # fake-like
    "City council approves new park downtown",                     # real-like
    "Photos show ancient smartphone from 1000 BC",                 # fake-like
    "Scientists discover new species in Amazon rainforest",        # real-like
    "You won't believe what this actor said about elections",      # fake-like
    "University publishes peer-reviewed climate study",            # real-like
    "Home remedy that will make you lose 30 kg in 5 days"         # fake-like
]

labels = [
    1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0
]  # 1 = REAL, 0 = FAKE

# Create pipeline
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
clf = MultinomialNB()
pipeline = make_pipeline(vectorizer, clf)

pipeline.fit(texts, labels)

# Save pipeline parts for flexibility
from joblib import dump
dump(pipeline, "model.joblib")
print("Saved model.joblib")