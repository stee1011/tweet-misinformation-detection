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
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b\w+(?:[.!]{1,2})(?:co|ly|com|me)\b/?\S*)")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"^\s*rt\b[:\s]*")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]")
INVISIBLE_RE = re.compile("[\ufe0f\u200d]")
ELONG_RE = re.compile(r"(.)\1{2,}")
APOS_RE = re.compile("(?<=\\w)['\u2019](?=\\w)")
QUOTES_RE = re.compile("[\"\u201c\u201d\u2018\u2019`]")


def clean_text(text):
    """Lowercase; drop RT; URLs -> 'url'; mentions -> 'user'; keep hashtag words;
    emojis -> emo_<code> tokens; quote marks -> 'quotemark'; collapse elongations;
    strip punctuation; join contractions (don't -> dont). Negations and Swahili/Sheng words are kept."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = RT_RE.sub("", t)
    t = URL_RE.sub(" url ", t)
    t = MENTION_RE.sub(" user ", t)
    t = t.replace("#", " ")
    t = INVISIBLE_RE.sub("", t)
    t = EMOJI_RE.sub(lambda m: f" emo_{ord(m.group()):x} ", t)
    t = APOS_RE.sub("", t)  # don't -> dont, so negations survive
    t = QUOTES_RE.sub(" quotemark ", t)  # quoting signals fact-checks
    t = ELONG_RE.sub(r"\1\1", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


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

    # Role 2 check: compare original and cleaned text
    train["clean"] = train["text"].map(clean_text)
    pd.set_option("display.max_colwidth", 90)
    print(train[["text", "clean"]].head(20).to_string())