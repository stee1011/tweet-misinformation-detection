"""
SDS 2402 Capstone - ROLE 4: Naive Bayes modeller (Task 4)
=========================================================
What this script does
  1. Makes ONE stratified 80/20 train/validation split (duplicates kept together)
     and saves it, so Role 5 and Role 6 use exactly the same rows.
  2. For each feature set (bow, tfidf, tfidf_lex) tunes Multinomial NB's alpha with
     5-fold stratified cross-validation on the 80% TRAINING part only (scoring = macro-F1).
  3. Scores each tuned model once on the held-out 20% validation part.
  4. Saves the best pipeline, the alpha-vs-score chart and the results table.

Needs in the same folder:
  starter_pipeline_ROLE2.py   (clean_text MUST replace quotes with ' quotemark ')
  capstone_role3_features.py  (make_vectorizer)
  data/tweets_train.csv, lexicons/election_lexicon.csv
Run:  python role4_naive_bayes.py
"""
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                      # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from starter_pipeline_ROLE2 import load_data          # Role 2 / starter
from capstone_role3_features import make_vectorizer    # Role 3: vectoriser incl. cleaning

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path(__file__).parent
KINDS = ["bow", "tfidf", "tfidf_lex"]
# Wide log-spaced grid. TF-IDF values are small fractions, so the best alpha is small; the first
# run put the best value on the lower edge (0.001), so the grid was extended downwards.
ALPHAS = [0.00001, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
LABELS = ["normal", "misinformation", "hate_speech"]


# ---------------- 1. The shared 80/20 split ----------------
def make_split(train):
    """Stratified 80/20 split. Identical tweets are forced onto the SAME side, because a
    duplicate in both train and validation lets the model 'remember' the answer and
    inflates the score. StratifiedGroupKFold(5) gives 5 stratified, group-safe folds of
    ~20%; we take the first fold as validation."""
    groups = pd.factorize(train["text"].str.lower().str.strip())[0]
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgk.split(train["text"], train["label"], groups))
    return train_idx, val_idx


# ---------------- 2. Tune alpha ----------------
def tune_alpha(kind, X_tr, y_tr):
    """5-fold stratified CV over ALPHAS. The vectoriser is INSIDE the pipeline, so every fold
    refits its vocabulary/IDF on that fold's training part only (no leakage)."""
    pipe = Pipeline([("vec", make_vectorizer(kind)), ("clf", MultinomialNB())])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(pipe, {"clf__alpha": ALPHAS}, cv=cv, scoring="f1_macro",
                      refit=True, n_jobs=-1, return_train_score=False)
    gs.fit(X_tr, y_tr)
    return gs


# ---------------- 3. Main ----------------
def main():
    train, _ = load_data()
    tr_idx, va_idx = make_split(train)
    pd.DataFrame({"tweet_id": train.loc[va_idx, "tweet_id"]}).to_csv(OUT / "validation_ids.csv", index=False)
    X_tr, y_tr = train.loc[tr_idx, "text"], train.loc[tr_idx, "label"]
    X_va, y_va = train.loc[va_idx, "text"], train.loc[va_idx, "label"]
    print(f"Train part: {len(X_tr)} tweets | Validation part: {len(X_va)} tweets")
    print("Class share  train:", y_tr.value_counts(normalize=True).round(3).to_dict())
    print("Class share  valid:", y_va.value_counts(normalize=True).round(3).to_dict())

    results, searches = [], {}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for kind in KINDS:
        gs = tune_alpha(kind, X_tr, y_tr)
        searches[kind] = gs
        cvres = pd.DataFrame(gs.cv_results_)
        print(f"\n[{kind}] alpha vs 5-fold CV macro-F1 (mean +/- sd)")
        for a, m, s in zip(cvres["param_clf__alpha"], cvres["mean_test_score"], cvres["std_test_score"]):
            print(f"   alpha={a:<6} {m:.3f} +/- {s:.3f}")
        ax.plot(ALPHAS, cvres["mean_test_score"], marker="o", label=kind)

        pred = gs.predict(X_va)
        results.append({
            "feature_set": kind,
            "best_alpha": gs.best_params_["clf__alpha"],
            "cv_macro_f1": round(gs.best_score_, 3),
            "val_macro_f1": round(f1_score(y_va, pred, average="macro"), 3),
            "n_features": len(gs.best_estimator_.named_steps["vec"].get_feature_names_out())
                          if hasattr(gs.best_estimator_.named_steps["vec"], "get_feature_names_out") else None,
        })
    ax.set_xscale("log")
    ax.set_xlabel("alpha (smoothing, log scale)")
    ax.set_ylabel("5-fold CV macro-F1")
    ax.set_title("Naive Bayes: effect of alpha by feature set")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "role4_alpha_curve.png", dpi=200)

    table = pd.DataFrame(results)
    print("\n=== Results table (alpha chosen by CV on the 80% part; validation = held-out 20%) ===")
    print(table.to_string(index=False))
    table.to_csv(OUT / "role4_results.csv", index=False)

    # Best = highest CV macro-F1 (chosen WITHOUT looking at the validation score).
    best_kind = table.sort_values("cv_macro_f1", ascending=False).iloc[0]["feature_set"]
    best = searches[best_kind].best_estimator_
    print(f"\nBest feature set by CV: {best_kind}  (alpha={searches[best_kind].best_params_['clf__alpha']})")
    pred = best.predict(X_va)
    print("\nValidation report for the best model:")
    print(classification_report(y_va, pred, labels=LABELS, digits=3))
    print("Confusion matrix (rows = true, columns = predicted), order:", LABELS)
    print(confusion_matrix(y_va, pred, labels=LABELS))

    joblib.dump(best, OUT / "best_nb_pipeline.joblib")
    print("\nSaved: best_nb_pipeline.joblib, validation_ids.csv, role4_results.csv, role4_alpha_curve.png")


if __name__ == "__main__":
    main()
