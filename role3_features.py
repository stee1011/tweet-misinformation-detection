"""
SDS 2402 Capstone - ROLE 3: Feature Builder (Task 3)
====================================================
Builds three feature sets and compares them:
    (a) Bag-of-Words (BoW)
    (b) TF-IDF with unigrams + bigrams
    (c) TF-IDF + lexicon features (hate, misinfo, debunk, counter cues)
Every vectoriser is fitted on TRAINING text only (no leakage).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from starter_pipeline_ROLE2 import clean_text, load_data  # Role 2's cleaning, reused as-is

SEED = 42
LEX = Path(__file__).parent / "lexicons" / "election_lexicon.csv"
LEX_CATEGORIES = ["hate_cue", "misinfo_cue", "debunk_cue", "counter_cue"]


# ---------------- Lexicon features ----------------
def lexicon_features(texts):
    """For each text, sum the lexicon WEIGHTS of the cue terms it contains, per category.
    Returns an array of shape (n_texts, 4), columns in the order of LEX_CATEGORIES.

    Matching rules:
      * works on raw lowercased text (see module docstring);
      * a term must stand alone as a word/phrase (so 'rats' does not fire inside 'pirates');
        hashtag terms are matched as written because '#' is not a word character;
      * repeated cues count repeatedly (a tweet with 'thieves ... thieves' scores 2 x weight).
    """
    lex = pd.read_csv(LEX)
    compiled = []
    for term, category, weight in lex.itertuples(index=False):
        term = term.lower()
        if term.startswith("#"):
            pattern = re.escape(term)
        else:
            pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        compiled.append((re.compile(pattern), LEX_CATEGORIES.index(category), weight))

    features = np.zeros((len(texts), len(LEX_CATEGORIES)))
    for i, text in enumerate(texts):
        text = str(text).lower()
        for regex, col, weight in compiled:
            features[i, col] += weight * len(regex.findall(text))
    return features


class LexiconTransformer(BaseEstimator, TransformerMixin):
    """Wraps lexicon_features so it can be one branch of a FeatureUnion inside a Pipeline.
    It learns nothing from the data (fit does nothing), so it cannot leak information."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return csr_matrix(lexicon_features(list(X)))  # sparse, so it can be stacked with TF-IDF

    def get_feature_names_out(self, input_features=None):
        return np.array(["LEX_" + c for c in LEX_CATEGORIES])


# ---------------- Vectorisers ----------------
def make_vectorizer(kind):
    """kind = 'bow' | 'tfidf' | 'tfidf_lex'.

    token_pattern=r'\\S+' : Role 2's output is already space-separated, so split on whitespace.
        This keeps one-letter tokens and tokens like 'emo_1f624' that the default pattern could drop.
    min_df=2            : ignore n-grams seen in only one tweet; mostly typos, they only add noise.
    sublinear_tf=True   : use 1 + log(tf) so a word repeated many times does not dominate.
    ngram_range=(1, 2)  : bigrams capture short phrases such as 'not true' and 'share widely'.
    """
    if kind == "bow":
        return CountVectorizer(preprocessor=clean_text, token_pattern=r"\S+", ngram_range=(1, 1))
    tfidf = TfidfVectorizer(preprocessor=clean_text, token_pattern=r"\S+",
                            ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if kind == "tfidf":
        return tfidf
    if kind == "tfidf_lex":
        # FeatureUnion runs both branches on the same raw text and places the results side by side:
        # the TF-IDF branch cleans the text itself (preprocessor), the lexicon branch reads the raw text.
        return FeatureUnion([("tfidf", tfidf), ("lex", LexiconTransformer())])
    raise ValueError(f"unknown kind: {kind}")


def build_features(train_text, test_text, kind="tfidf"):
    """Return (X_train, X_test, vectorizer).
    The vectoriser learns its vocabulary and IDF weights from TRAINING text only (fit_transform);
    the test text is only transformed with what was learned from training."""
    vectorizer = make_vectorizer(kind)
    X_train = vectorizer.fit_transform(train_text)
    X_test = vectorizer.transform(test_text)
    return X_train, X_test, vectorizer


# ---------------- Role 3 checks and comparison ----------------
def compare_feature_sets(train):
    """Cross-validated macro-F1 of the three feature sets, all with the SAME fixed classifier
    (Multinomial NB, alpha=0.1), so differences come from the features, not the model.
    The vectoriser sits inside the Pipeline, so each CV fold refits it on that fold's training part only.
    (Tuning alpha and comparing models properly is Role 4's job.)"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("\nFeature-set comparison (MultinomialNB alpha=0.1, 5-fold stratified CV, macro-F1):")
    for kind in ["bow", "tfidf", "tfidf_lex"]:
        pipe = Pipeline([("vec", make_vectorizer(kind)), ("clf", MultinomialNB(alpha=0.1))])
        scores = cross_val_score(pipe, train["text"], train["label"], cv=cv, scoring="f1_macro")
        print(f"  {kind:10s} mean={scores.mean():.3f}  sd={scores.std():.3f}")


if __name__ == "__main__":
    train, test = load_data()

    for kind in ["bow", "tfidf", "tfidf_lex"]:
        X_tr, X_te, vec = build_features(train["text"], test["text"], kind)
        print(f"{kind:10s} X_train {X_tr.shape}  X_test {X_te.shape}")

    # Leakage check: the vocabulary must come from training tweets only.
    _, _, vec = build_features(train["text"], test["text"], "tfidf")
    print("Vectoriser fitted on", vec.idf_.shape[0], "features from", len(train), "training tweets only.")

    # Do the lexicon features separate the classes? Mean weighted score per label.
    lex_df = pd.DataFrame(lexicon_features(train["text"]), columns=LEX_CATEGORIES)
    print("\nMean lexicon score per label:\n", lex_df.groupby(train["label"]).mean().round(2))

    compare_feature_sets(train)
