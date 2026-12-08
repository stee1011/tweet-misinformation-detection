"""
SDS 2402 Capstone - Role 6: Error analysis and predictions
"""
from pathlib import Path
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline


PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
SEED = 42


def classify_error(text, actual, predicted):
    text = str(text).lower()
    if actual == "misinformation" and predicted == "normal":
        return "Under-represented misinformation wording"
    if actual == "normal" and predicted == "misinformation":
        return "Normal text contains misinformation-like wording"
    if actual == "hate_speech" and predicted == "normal":
        return "Implicit or contextual hate speech"
    if actual == "normal" and predicted == "hate_speech":
        return "Hate cues used in a non-hate or quoted context"
    if len(text.split()) < 5:
        return "Very short tweet"
    if any(marker in text for marker in ("mi", "si ", "sasa", "vipi", "nini", "bure")):
        return "Swahili/Sheng or mixed-language expression"
    if actual != predicted:
        return "Ambiguous or context-dependent wording"
    return "Unknown"


def make_baseline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=str.lower,
            token_pattern=r"\S+",
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )),
        ("nb", MultinomialNB()),
    ])


def make_char_ngram_improvement():
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
    )
    return Pipeline([
        ("features", FeatureUnion([("word", word), ("char", char)])),
        ("nb", MultinomialNB()),
    ])


def main():
    train = pd.read_csv(DATA / "tweets_train_cleaned.csv")
    test = pd.read_csv(DATA / "tweets_test_cleaned.csv")

    X_train_full = train["cleaned_text"].fillna("")
    y_train_full = train["label"]
    X_test = test["cleaned_text"].fillna("")

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        stratify=y_train_full,
        random_state=SEED,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    baseline_grid = GridSearchCV(
        make_baseline(),
        {"nb__alpha": [0.1, 0.25, 0.5, 0.75, 1.0]},
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
    )
    baseline_grid.fit(X_fit, y_fit)
    baseline_predictions = baseline_grid.predict(X_val)

    improvement_grid = GridSearchCV(
        make_char_ngram_improvement(),
        {"nb__alpha": [0.1, 0.25, 0.5, 0.75, 1.0]},
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
    )
    improvement_grid.fit(X_fit, y_fit)
    improvement_predictions = improvement_grid.predict(X_val)

    baseline_f1 = f1_score(y_val, baseline_predictions, average="macro")
    improvement_f1 = f1_score(y_val, improvement_predictions, average="macro")

    errors = pd.DataFrame({
        "text": X_val,
        "actual_label": y_val,
        "predicted_label": improvement_predictions,
    }).reset_index(drop=True)
    misclassified = errors[
        errors["actual_label"] != errors["predicted_label"]
    ].copy()
    misclassified["error_category"] = [
        classify_error(text, actual, predicted)
        for text, actual, predicted in zip(
            misclassified["text"],
            misclassified["actual_label"],
            misclassified["predicted_label"],
        )
    ]
    misclassified["possible_explanation"] = misclassified["error_category"]
    misclassified = misclassified.head(20)

    misclassified.to_csv(PROJECT / "misclassified_tweets.csv", index=False)
    category_counts = misclassified["error_category"].value_counts()

    # Refit the selected improvement on every training row, with no holdout rows withheld.
    final_model = make_char_ngram_improvement().set_params(
        nb__alpha=improvement_grid.best_params_.get("nb__alpha", 0.1)
    )
    final_model.fit(X_train_full, y_train_full)
    test_predictions = final_model.predict(X_test)

    predictions = pd.DataFrame({
        "tweet_id": test["tweet_id"],
        "label": test_predictions,
    })
    predictions.to_csv(PROJECT / "predictions.csv", index=False)

    print("Baseline alpha:", baseline_grid.best_params_)
    print("Baseline validation macro-F1:", round(baseline_f1, 4))
    print("Improvement alpha:", improvement_grid.best_params_)
    print("Improvement validation macro-F1:", round(improvement_f1, 4))
    print("\nImprovement validation report:")
    print(classification_report(y_val, improvement_predictions))
    print("\nMisclassification counts:")
    print(category_counts.to_string())
    print("\nSaved", len(predictions), "predictions to", PROJECT / "predictions.csv")

    summary = {
        "baseline_alpha": float(baseline_grid.best_params_["nb__alpha"]),
        "baseline_validation_macro_f1": float(baseline_f1),
        "improvement_alpha": float(improvement_grid.best_params_["nb__alpha"]),
        "improvement_validation_macro_f1": float(improvement_f1),
        "misclassified_count_in_validation": int(len(misclassified)),
        "error_category_counts": category_counts.astype(int).to_dict(),
        "test_prediction_counts": predictions["label"].value_counts().astype(int).to_dict(),
    }
    (PROJECT / "role6_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
