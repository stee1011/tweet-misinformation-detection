# tweet-misinformation-detection

## Project

This project explores, cleans, represents, and classifies election-related tweets as `normal`, `misinformation`, or `hate_speech`. It is a collaborative SDS 2402 capstone project. Role 6 contains the held-out error analysis, a tested word-plus-character n-gram improvement, and final test predictions.

## Repository structure

- `data/`: training and test datasets, including cleaned versions
- `lexicons/`: election hate, misinformation, debunk, and counter lexicon
- `notebooks/`: data exploration, preprocessing, and Role 6 error-analysis work
- `python files/`: supporting Python scripts for the project roles
- `reports/`: submitted report sections
- `predictions.csv`: final test predictions
- `misclassified_tweets.csv`: validation misclassification sample
- `role6_summary.json`: validation and output summary

## Setup

Install Python 3.12 or later and run:

```powershell
py -m pip install pandas numpy scipy scikit-learn matplotlib seaborn
```

## Role 6 execution

Run from the project root:

```powershell
py "python files/role6_error_analysis.py"
```

The script:

1. Creates an 80/20 stratified train-validation split.
2. Tunes Multinomial Naive Bayes smoothing from the training fold.
3. Compares a baseline TF-IDF model with a word-and-character n-gram model.
4. Reports macro-F1 and a validation classification report.
5. Saves validation errors grouped by a possible cause.
6. Retrains the selected improvement on all training tweets.
7. Writes `predictions.csv` with exactly `tweet_id,label`.

All label output values are taken from the training labels: `normal`, `misinformation`, and `hate_speech`.
