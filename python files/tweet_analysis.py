"""
Tweet dataset analysis
Run: python tweet_analysis.py
Inputs: tweets_train.csv and tweets_test.csv in the same directory.
Dependencies: pandas, matplotlib, nltk
VADER lexicon: nltk.download("vader_lexicon") is attempted if missing.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TRAIN_FILE = "tweets_train.csv"
TEST_FILE = "tweets_test.csv"
OUTPUT_DIR = Path("tweet_analysis_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

CANDIDATE_PATTERNS = {
    "Baraka Simiyu": r"\b(?:Baraka\s+Simiyu|Simiyu)\b",
    "Juma Rotich": r"\b(?:Juma\s+Rotich|Rotich)\b",
    "Neema Wairimu": r"\b(?:Neema\s+Wairimu|Wairimu)\b",
}

def extract_info(df, text_col="text"):
    """Add mentions, URL, retweet, candidate, hashtag and VADER features."""
    result = df.copy()
    text = result[text_col].fillna("").astype(str)

    result["mentions"] = text.apply(
        lambda s: re.findall(r"(?<!\w)@([A-Za-z0-9_]+)", s)
    )
    result["has_url"] = text.str.contains(
        r"(?:https?://|www\.|t\.co/)", case=False, regex=True
    )
    # RT can be followed by text or a username in these data.
    result["is_retweet"] = text.str.contains(r"^\s*RT\b", case=False, regex=True)
    result["hashtags"] = text.apply(
        lambda s: [h.lower() for h in re.findall(r"(?<!\w)#([A-Za-z0-9_]+)", s)]
    )

    def find_candidates(tweet):
        return [
            name for name, pattern in CANDIDATE_PATTERNS.items()
            if re.search(pattern, tweet, flags=re.IGNORECASE)
        ]

    result["candidate"] = text.apply(find_candidates)

    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
        try:
            analyzer = SentimentIntensityAnalyzer()
        except LookupError:
            import nltk
            nltk.download("vader_lexicon", quiet=True)
            analyzer = SentimentIntensityAnalyzer()

        vader_scores = text.apply(analyzer.polarity_scores)
        result["vader_neg"] = vader_scores.apply(lambda x: x["neg"])
        result["vader_neu"] = vader_scores.apply(lambda x: x["neu"])
        result["vader_pos"] = vader_scores.apply(lambda x: x["pos"])
        result["vader_compound"] = vader_scores.apply(lambda x: x["compound"])
    except Exception as error:
        raise RuntimeError(
            "VADER is unavailable. Install nltk and download vader_lexicon, "
            "then rerun. Do not interpret missing scores as neutral."
        ) from error

    return result

def main():
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    train = extract_info(train)
    test = extract_info(test)

    # Label counts
    train["label"].value_counts().rename_axis("label").reset_index(
        name="tweets"
    ).to_csv(OUTPUT_DIR / "label_counts.csv", index=False)

    # Duplicates: report ID duplicates and repeated text separately.
    pd.DataFrame([
        ["Duplicate tweet_id rows", int(train["tweet_id"].duplicated().sum())],
        ["Duplicate tweet text rows", int(train["text"].fillna("").duplicated().sum())],
        ["Retweets (RT prefix)", int(train["is_retweet"].sum())],
        ["Tweets containing URL", int(train["has_url"].sum())],
    ], columns=["measure", "count"]).to_csv(
        OUTPUT_DIR / "duplicates_retweets.csv", index=False
    )

    # Top 10 hashtags
    hashtag_counts = Counter(tag for tags in train["hashtags"] for tag in tags)
    pd.DataFrame(
        hashtag_counts.most_common(10), columns=["hashtag", "count"]
    ).to_csv(OUTPUT_DIR / "top_10_hashtags.csv", index=False)

    # Top accounts by number of tweets labelled misinformation.
    (train.loc[train["label"].eq("misinformation"), "username"]
     .value_counts().head(5).rename_axis("username")
     .reset_index(name="misinformation_tweets")
     .to_csv(OUTPUT_DIR / "top_5_misinformation_accounts.csv", index=False))

    # Average retweet count by ground-truth label.
    (train.groupby("label")["retweets"].mean().round(2)
     .rename("average_retweets").reset_index()
     .to_csv(OUTPUT_DIR / "average_retweets_per_label.csv", index=False))

    # Multi-candidate tweets contribute to each candidate they mention.
    candidate_rows = train[
        ["candidate", "vader_neg", "vader_neu", "vader_pos", "vader_compound"]
    ].explode("candidate")
    candidate_rows = candidate_rows[
        candidate_rows["candidate"].notna() & candidate_rows["candidate"].ne("")
    ]
    (candidate_rows.groupby("candidate")[
        ["vader_neg", "vader_neu", "vader_pos", "vader_compound"]
    ].mean().round(3).reset_index()
     .to_csv(OUTPUT_DIR / "vader_sentiment_per_candidate.csv", index=False))

    # Weekly counts; W-SUN gives Monday-Sunday weeks.
    train["created_at"] = pd.to_datetime(train["created_at"], errors="coerce")
    weekly = (train.dropna(subset=["created_at"]).set_index("created_at")
              .groupby([pd.Grouper(freq="W-SUN"), "label"])
              .size().unstack(fill_value=0))
    weekly.index = weekly.index.to_period("W").astype(str)
    weekly.to_csv(OUTPUT_DIR / "weekly_counts_by_label.csv")

    ax = weekly.plot(kind="line", marker="o", figsize=(11, 6))
    ax.set_title("Weekly Tweet Counts by Label")
    ax.set_xlabel("Week")
    ax.set_ylabel("Number of tweets")
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "weekly_tweets_by_label.png", dpi=180)
    plt.close()

    # Keep extracted train and test data. Test labels are not invented.
    train.to_csv(OUTPUT_DIR / "train_with_extracted_features.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test_with_extracted_features.csv", index=False)
    print(f"Completed. Outputs saved in: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
