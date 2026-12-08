"""
SDS 2402 Capstone - Starter pipeline
=====================================
Fill in every TODO. Keep the function names so your code is easy to mark.
Run:  python starter_pipeline.py
Install: pip install pandas numpy scikit-learn matplotlib vaderSentiment
"""
import re
import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent / "data"
LEX = Path(__file__).parent / "lexicons" / "election_lexicon.csv"


def load_data():
    train = pd.read_csv(DATA / "tweets_train.csv", parse_dates=["created_at"])
    test = pd.read_csv(DATA / "tweets_test.csv", parse_dates=["created_at"])
    return train, test


# ---------------- Task 1: Explore and extract information ----------------
def extract_info(df):
    """Add columns: hashtags, mentions, has_url, is_retweet, candidate (who the tweet mentions)."""
    df = df.copy()
    df["hashtags"] = df["text"].str.findall(r"#\w+")
    # TODO: mentions, has_url, is_retweet, candidate (Simiyu / Wairimu / Rotich / none)
    # TODO: VADER compound sentiment per tweet
    return df


# ---------------- Task 2: Preprocess ----------------
def clean_text(text):
    """TODO: lowercase, replace URLs and mentions with tokens, handle hashtags, emojis,
    elongations and the 'RT' prefix. Do NOT delete negations or Swahili words."""
    text = text.lower()
    return text


# ---------------- Task 3: Features ----------------
def build_features(train_text, test_text):
    """TODO: return (X_train, X_test, vectorizer) using BoW and/or TF-IDF with n-grams.
    Fit the vectoriser on TRAINING text only."""
    raise NotImplementedError


def lexicon_features(texts):
    """TODO: count hate_cue, misinfo_cue, debunk_cue and counter_cue terms from the lexicon file."""
    raise NotImplementedError


# ---------------- Task 4-5: Model and evaluate ----------------
def train_and_evaluate(train):
    """TODO: split train into train/validation (stratified), train MultinomialNB,
    tune alpha with cross-validation, compare with one other model,
    and print a classification report and confusion matrix."""
    raise NotImplementedError


# ---------------- Task 6: Predict ----------------
def write_predictions(test, predictions, path="predictions.csv"):
    pd.DataFrame({"tweet_id": test["tweet_id"], "label": predictions}).to_csv(path, index=False)
    print(f"Saved {len(test)} predictions to {path}")


if __name__ == "__main__":
    train, test = load_data()
    print(train.shape, test.shape)
    print(train["label"].value_counts())
    train = extract_info(train)
    print(train[["text", "hashtags"]].head())
    # TODO: continue the pipeline
