# Tweet Misinformation Detection

## Project overview

This repository contains the SDS 2402 capstone project on classifying election-related tweets. The project workflow covers data exploration and cleaning, text feature engineering, model training and evaluation, error analysis, and predictions for an unlabeled test set.

The three target labels used by the supplied training data are:

- `normal`
- `misinformation`
- `hate_speech`

The repository is collaborative. The detailed results below document the completed Role 6 workflow; they should not be read as a summary of results from every project role.

## Repository contents

| Path | Purpose |
| --- | --- |
| `data/tweets_train.csv` | Original labeled training data |
| `data/tweets_train_cleaned.csv` | Training data with cleaned tweet text |
| `data/tweets_test.csv` | Original unlabeled test data |
| `data/tweets_test_cleaned.csv` | Test data with cleaned tweet text |
| `lexicons/election_lexicon.csv` | Election-related hate, misinformation, debunk, and counter cues |
| `notebooks/` | Exploration, preprocessing, and Role 6 notebooks |
| `python files/` | Role scripts, including the executable Role 6 pipeline |
| `reports/` | Report sections supplied with the project |
| `images/` | Generated Role 6 plots embedded below |
| `misclassified_tweets.csv` | Up to 20 validation errors with predicted/actual labels and possible cause |
| `predictions.csv` | Final predictions for the test rows |
| `role6_summary.json` | Machine-readable validation scores and prediction counts |

## Environment and execution

Use Python 3.12 or later. From the project root, install the packages used by the Role 6 analysis and then run the pipeline:

```powershell
py -m pip install pandas numpy scipy scikit-learn matplotlib seaborn
py "python files/role6_error_analysis.py"
```

The Role 6 script reads the cleaned data and writes or refreshes `predictions.csv`, `misclassified_tweets.csv`, `role6_summary.json`, and the four plots in `images/`. Open `notebooks/task_6_error_analysis.ipynb` and run its cells to execute the pipeline and display those plots inline.


# Role 5: Model Comparison and Evaluation

Compares Multinomial Naive Bayes against logistic regression and a linear SVM for classifying election-related tweets as **hate_speech**, **misinformation** or **normal**.

## Setup

- **Input features:** TF-IDF (unigrams + bigrams) plus weighted lexicon counts, fitted on training data only.
- **Models:** Multinomial Naive Bayes (`alpha` tuned with 5-fold stratified CV), logistic regression and linear SVM (`C` tuned the same way).
- **Evaluation:** stratified 80/20 validation split (320 tweets: 51 hate_speech, 80 misinformation, 189 normal), scored by macro-F1.

## Results (validation set)

| Model | Best hyperparameter | 5-fold CV macro-F1 | Val accuracy | Val macro-F1 |
|---|---|---|---|---|
| Linear SVM | C = 1 | 0.965 | 0.962 | **0.956** |
| Logistic regression | C = 10 | 0.957 | 0.953 | 0.947 |
| Naive Bayes (TF-IDF + lexicon) | alpha = 0.01 | 0.908 | 0.916 | 0.912 |

### Per-class precision / recall / F1

| Class | Naive Bayes | Logistic regression | Linear SVM |
|---|---|---|---|
| hate_speech | 0.93 / 0.96 / 0.94 | 0.96 / 0.94 / 0.95 | 0.98 / 0.94 / 0.96 |
| misinformation | 0.83 / 0.90 / 0.86 | 0.95 / 0.90 / 0.92 | 0.97 / 0.90 / 0.94 |
| normal | 0.96 / 0.91 / 0.93 | 0.95 / 0.98 / 0.97 | 0.95 / 0.99 / 0.97 |

### Confusion matrices

![Confusion matrices](confusion_matrices.png)

Rows are true labels and columns are predictions, in the order hate_speech, misinformation, normal.

| Naive Bayes | hate | misinfo | normal |
|---|---|---|---|
| **hate** | 49 | 1 | 1 |
| **misinfo** | 1 | 72 | 7 |
| **normal** | 3 | 14 | 172 |

| Logistic regression | hate | misinfo | normal |
|---|---|---|---|
| **hate** | 48 | 1 | 2 |
| **misinfo** | 1 | 72 | 7 |
| **normal** | 1 | 3 | 185 |

| Linear SVM | hate | misinfo | normal |
|---|---|---|---|
| **hate** | 48 | 1 | 2 |
| **misinfo** | 1 | 72 | 7 |
| **normal** | 0 | 1 | 188 |

## Top 10 Naive Bayes features per class

| Class | Features |
|---|---|
| hate_speech | LEX_hate, LEX_debunk, wa, watu wa, watu, LEX_counter, they, elections, to, are |
| misinformation | LEX_misinfo, LEX_debunk, in, to, your, the, vote, for, it, a |
| normal | LEX_debunk, LEX_hate, LEX_counter, LEX_misinfo, qt, the, is, in, on, this |

`LEX_*` are lexicon-count features, not words. Ranking by raw log-probability favours frequent function words (*the*, *in*, *to*), so a log-ratio ranking would give more distinctive terms.

## Key findings

- **Linear SVM performed best** (macro-F1 0.956), followed by logistic regression (0.947) and Naive Bayes (0.912).
- **Naive Bayes over-flags misinformation:** 14 normal tweets were labelled misinformation, versus 3 for logistic regression and 1 for the SVM, which lowers its misinformation precision to 0.83.
- **Misinformation is the hardest class for every model.** All three predict the same 7 of 80 misinformation tweets as normal (recall 0.90).
- **Hate speech is the easiest class** (F1 0.94 to 0.96). Swahili markers such as *wa* and *watu wa* are among its top Naive Bayes features.
- **Lexicon features carry a lot of weight:** they appear among the top Naive Bayes features for every class. The `qt` (quotation) token is a top feature for normal tweets.
- Scores are on the validation split, not the hidden test set.

## Files

| File | Purpose |
|---|---|
| `role5_evaluator.py` | Trains the three models and writes all evaluation outputs |
| `role5_results_table.csv` | Results table above |
| `confusion_naive.csv`, `confusion_logistic.csv`, `confusion_linear.csv` | Confusion matrices |
| `confusion_matrices.png` | Side-by-side confusion matrices |
| `role5_top_nb_features.csv` | Top 10 Naive Bayes features per class |

## Role 6: Error analysis and prediction

### Objective

Role 6 evaluates where the classifier confuses labels, groups a sample of errors by likely cause, tests one feature improvement, and generates a prediction for every test tweet. Error groups are heuristic explanations for review, not confirmed causes.

### Data and validation design

The cleaned training data has 1,600 labeled tweets: 944 `normal`, 398 `misinformation`, and 258 `hate_speech`. The test set contains 400 tweets without labels. A fixed-seed, stratified 80/20 split of the training data produced 1,280 fitting rows and 320 validation rows. The validation set was kept separate from vocabulary fitting and parameter tuning.

Both candidate models use Multinomial Naive Bayes. The baseline represents text with word TF-IDF unigrams and bigrams. The tested improvement combines word unigrams/bigrams with character-boundary n-grams (3–5 characters). Each model's `alpha` was selected from `0.1`, `0.25`, `0.5`, `0.75`, and `1.0` by 5-fold stratified cross-validation on the fitting portion only. The validation macro-F1 was then used to compare the two tuned models.

### Validation results

The baseline TF-IDF model achieved the higher validation macro-F1 and was therefore selected for final fitting. Adding character n-grams did not improve the validation score in this split.

| Model | Selected alpha | Validation macro-F1 |
| --- | ---: | ---: |
| Word TF-IDF, 1–2 grams (baseline) | 0.1 | 0.8000 |
| Word TF-IDF + character n-grams (tested improvement) | 1.0 | 0.7822 |

Per-class results on the 320-row validation set:

| Model | Label | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Baseline | `hate_speech` | 0.80 | 0.96 | 0.88 |
| Baseline | `misinformation` | 0.60 | 0.90 | 0.72 |
| Baseline | `normal` | 0.95 | 0.70 | 0.80 |
| Baseline | Macro average | 0.78 | 0.85 | 0.80 |
| Word + character | `hate_speech` | 0.75 | 0.96 | 0.84 |
| Word + character | `misinformation` | 0.61 | 0.84 | 0.71 |
| Word + character | `normal` | 0.92 | 0.70 | 0.80 |
| Word + character | Macro average | 0.76 | 0.83 | 0.78 |

The baseline confusion matrix (rows are actual labels; columns are predicted labels):

| Actual \ Predicted | `hate_speech` | `misinformation` | `normal` |
| --- | ---: | ---: | ---: |
| `hate_speech` | 49 | 2 | 0 |
| `misinformation` | 1 | 72 | 7 |
| `normal` | 11 | 46 | 132 |

The most frequent confusion in this validation split was `normal` predicted as `misinformation` (46 tweets). This is consistent with the challenge of distinguishing a factual report, question, quote, or debunk from a claim that asserts misinformation. The baseline also confused 11 `normal` tweets with `hate_speech`, while it identified most hate-speech examples (49 of 51).

### Error review

The script saves up to 20 misclassified validation examples in `misclassified_tweets.csv`. For the current run, the selected baseline's error sample was grouped as follows:

| Possible error category | Examples in saved sample |
| --- | ---: |
| Normal text contains misinformation-like wording | 11 |
| Hate cues used in a non-hate or quoted context | 5 |
| Under-represented misinformation wording | 3 |
| Ambiguous or context-dependent wording | 1 |

The categories are produced by simple label-pair and text-pattern rules, so they are intended to organize manual review. They do not establish the true linguistic cause of an individual error. The saved file contains a sample capped at 20 rows, rather than a count of every validation error.

### Improvement test and final predictions

Character n-grams were tested as a way to capture spelling variation and partial word forms. They lowered macro-F1 from 0.8000 to 0.7822 on this validation split, so the baseline was retained rather than promoting a weaker model. The selected baseline was then refit on all 1,600 labeled training tweets before predicting the 400 test tweets.

The output file has exactly two columns, `tweet_id` and `label`. Its label strings match the training labels. The current prediction counts are 191 `normal`, 131 `misinformation`, and 78 `hate_speech`; these counts are model outputs, not known test-set accuracy.

## Role 6 visual results

### Validation model comparison

![Validation macro-F1 comparison](images/role6_model_comparison.png)

### Validation confusion matrix

![Baseline confusion matrix](images/role6_confusion_matrix.png)

### Validation error categories

![Possible causes in the saved error sample](images/role6_error_categories.png)

### Final test prediction counts

![Predicted label counts for the unlabeled test set](images/role6_prediction_counts.png)

## Reproducibility and limitations

The split and cross-validation folds use random seed `42`, making the reported validation results reproducible for the same data and dependency behavior. Because the dataset is small and the validation portion has only 320 rows, scores can vary with a different split; they should be treated as an estimate rather than a guarantee of test performance. Class imbalance is present, and the reported macro-F1 gives each label equal weight. No test labels are available for measuring final test accuracy.
