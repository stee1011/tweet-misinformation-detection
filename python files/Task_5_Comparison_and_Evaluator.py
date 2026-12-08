"""
Role 5 - Comparison and Evaluator (Task 5)
Run in the same folder as starter_pipeline.py and the CSVs:   python role5_evaluator.py
Produces: role5_results_table.csv / .md, role5_per_class.csv, role5_top_nb_features.csv,
          confusion_<model>.csv and confusion_matrices.png
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, f1_score, accuracy_score
import starter_pipeline as sp

train, _ = sp.load_data()
train["clean"] = train["text"].apply(sp.clean_text)
tr, va = train_test_split(train, test_size=0.2, stratify=train["label"], random_state=sp.SEED)
labels = sorted(train["label"].unique())
cv = StratifiedKFold(5, shuffle=True, random_state=sp.SEED)

# shared features: TF-IDF (1,2) fitted on TRAIN part only, + lexicon features
X_tr, X_va, vec = sp.build_features(tr["clean"], va["clean"], "tfidf_bigram")
NB_tr, NB_va = sp.with_lexicon(X_tr, tr["text"]), sp.with_lexicon(X_va, va["text"])
LIN_tr, LIN_va = sp.with_lexicon(X_tr, tr["text"], 0.3), sp.with_lexicon(X_va, va["text"], 0.3)

models = {}
nb, alpha, nb_cv = sp.tune_nb(NB_tr, tr["label"])
models["Naive Bayes (TF-IDF+lex)"] = (nb.predict(NB_va), f"alpha={alpha}", nb_cv)
lr = GridSearchCV(LogisticRegression(max_iter=2000, class_weight="balanced"),
                  {"C": [0.3, 1, 3, 10]}, scoring="f1_macro", cv=cv).fit(LIN_tr, tr["label"])
models["Logistic regression"] = (lr.predict(LIN_va), f"C={lr.best_params_['C']}", lr.best_score_)
svm = GridSearchCV(LinearSVC(class_weight="balanced"), {"C": [0.1, 0.3, 1, 3]},
                   scoring="f1_macro", cv=cv).fit(LIN_tr, tr["label"])
models["Linear SVM"] = (svm.predict(LIN_va), f"C={svm.best_params_['C']}", svm.best_score_)

summary, per_class = [], []
fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.5))
for ax, (name, (pred, hp, cvs)) in zip(np.atleast_1d(axes), models.items()):
    p, r, f, s = precision_recall_fscore_support(va["label"], pred, labels=labels, zero_division=0)
    for l, a, b, c, n in zip(labels, p, r, f, s):
        per_class.append(dict(model=name, label=l, precision=a, recall=b, f1=c, support=n))
    summary.append({"Model": name, "Best hyperparameter": hp, "5-fold CV macro-F1": cvs,
                    "Val accuracy": accuracy_score(va["label"], pred),
                    "Val macro-F1": f1_score(va["label"], pred, average="macro")})
    cm = confusion_matrix(va["label"], pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(f"confusion_{name.split()[0].lower()}.csv")
    print(f"\n=== {name} ({hp}) ===\n", pd.DataFrame(cm, index=labels, columns=labels))
    ax.imshow(cm, cmap="Blues"); ax.set_title(name, fontsize=9)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig("confusion_matrices.png", dpi=150)

res = pd.DataFrame(summary).round(3).sort_values("Val macro-F1", ascending=False)
pc = pd.DataFrame(per_class).round(3)
res.to_csv("role5_results_table.csv", index=False); pc.to_csv("role5_per_class.csv", index=False)
try:
    md = res.to_markdown(index=False)      # needs: pip install tabulate
except ImportError:
    md = res.to_string(index=False)
open("role5_results_table.md", "w").write(md)
print("\n=== Results table ===\n", res.to_string(index=False))
print("\n=== Per-class metrics ===\n", pc.to_string(index=False))

# top 10 NB features per class (word features only; excludes the 4 lexicon columns)
names = np.array(list(vec.get_feature_names_out()) + ["LEX_hate", "LEX_misinfo", "LEX_debunk", "LEX_counter"])
top = {c: ", ".join(names[np.argsort(nb.feature_log_prob_[i])[::-1][:10]]) for i, c in enumerate(nb.classes_)}
pd.Series(top, name="top_10_features").to_csv("role5_top_nb_features.csv")
print("\n=== Top 10 NB features per class ===")
for c, t in top.items(): print(f"{c:>12}: {t}")
