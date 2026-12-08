"""
SDS 2402 Capstone - Role 6: Error analysis and predictions
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline


PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
IMAGES = PROJECT / "images"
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


def save_visuals(labels, y_true, y_pred, scores, error_counts, predictions):
    IMAGES.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(
        ["TF-IDF baseline", "Word + character n-grams"],
        [scores["baseline"], scores["word_char"]],
        color=["#4C78A8", "#F58518"],
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Role 6: Validation Model Comparison")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    fig.tight_layout()
    fig.savefig(IMAGES / "role6_model_comparison.png", dpi=160)
    plt.close(fig)

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="Actual label",
        title="Role 6: Validation Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(IMAGES / "role6_confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    if error_counts.empty:
        ax.text(0.5, 0.5, "No validation errors", ha="center", va="center")
        ax.set_axis_off()
    else:
        error_counts.sort_values().plot.barh(ax=ax, color="#E45756")
        ax.set_xlabel("Misclassified tweets")
        ax.set_ylabel("Possible error cause")
        ax.set_title("Role 6: Validation Errors by Cause")
    fig.tight_layout()
    fig.savefig(IMAGES / "role6_error_categories.png", dpi=160)
    plt.close(fig)

    prediction_counts = predictions["label"].value_counts().reindex(labels, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(prediction_counts.index, prediction_counts.values, color="#72B7B2")
    ax.set_ylabel("Test tweets")
    ax.set_title("Role 6: Final Test Prediction Counts")
    ax.bar_label(bars, padding=3)
    fig.tight_layout()
    fig.savefig(IMAGES / "role6_prediction_counts.png", dpi=160)
    plt.close(fig)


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
    if improvement_f1 > baseline_f1:
        selected_name = "word_char"
        selected_predictions = improvement_predictions
        selected_alpha = improvement_grid.best_params_["nb__alpha"]
        selected_model = make_char_ngram_improvement()
    else:
        selected_name = "baseline"
        selected_predictions = baseline_predictions
        selected_alpha = baseline_grid.best_params_["nb__alpha"]
        selected_model = make_baseline()

    errors = pd.DataFrame({
        "text": X_val,
        "actual_label": y_val,
        "predicted_label": selected_predictions,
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

    final_model = selected_model.set_params(nb__alpha=selected_alpha)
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
    print("Word + character validation macro-F1:", round(improvement_f1, 4))
    print("Selected model:", selected_name)
    print("\nSelected model validation report:")
    print(classification_report(y_val, selected_predictions))
    print("\nMisclassification counts:")
    print(category_counts.to_string())
    print("\nSaved", len(predictions), "predictions to", PROJECT / "predictions.csv")

    labels = sorted(y_train_full.unique())
    save_visuals(
        labels,
        y_val,
        selected_predictions,
        {"baseline": baseline_f1, "word_char": improvement_f1},
        category_counts,
        predictions,
    )

    summary = {
        "baseline_alpha": float(baseline_grid.best_params_["nb__alpha"]),
        "baseline_validation_macro_f1": float(baseline_f1),
        "improvement_alpha": float(improvement_grid.best_params_["nb__alpha"]),
        "improvement_validation_macro_f1": float(improvement_f1),
        "selected_model": selected_name,
        "selected_validation_macro_f1": float(max(baseline_f1, improvement_f1)),
        "selected_alpha": float(selected_alpha),
        "misclassified_count_in_validation": int(len(misclassified)),
        "error_category_counts": category_counts.astype(int).to_dict(),
        "test_prediction_counts": predictions["label"].value_counts().astype(int).to_dict(),
        "visualizations": [
            "images/role6_model_comparison.png",
            "images/role6_confusion_matrix.png",
            "images/role6_error_categories.png",
            "images/role6_prediction_counts.png",
        ],
    }
    (PROJECT / "role6_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
