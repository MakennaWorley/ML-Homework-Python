import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report,
    roc_curve, auc,
    precision_recall_curve, average_precision_score
)

# -----------------------------
# Config
# -----------------------------
DATA_FILE   = "SMSSpamCollection"  # TSV: label \t message
TEST_SIZE   = 0.20
RANDOM_SEED = 42
MIN_DF      = 3
MAX_DF      = 0.90
ALPHA       = 1.0

# -----------------------------
# Load data
# -----------------------------
def load_sms(path):
    y, X = [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                continue
            label = 1 if row[0].strip().lower() == "spam" else 0
            text  = row[1]
            y.append(label)
            X.append(text)
    return np.array(y, dtype=int), X

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError("Download the SMS Spam Collection file and place it beside this script.")

y_all, X_all = load_sms(DATA_FILE)
print(f"Total: {len(X_all)} | spam={np.sum(y_all==1)} | ham={np.sum(y_all==0)}")

# -----------------------------
# Train/test split
# -----------------------------
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_all
)

# -----------------------------
# Vectorize with CountVectorizer
# -----------------------------
vectorizer = CountVectorizer(stop_words="english", min_df=MIN_DF, max_df=MAX_DF)
X_train = vectorizer.fit_transform(X_train_text)
X_test  = vectorizer.transform(X_test_text)

print("Vocab size:", len(vectorizer.get_feature_names_out()))

# -----------------------------
# Train MultinomialNB
# -----------------------------
# Your code goes here:
# call MultinomialNB()
clf = MultinomialNB(alpha=ALPHA)
clf.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------
# Replace ? mark: 
proba_test = clf.predict_proba(X_test)[:,1]  # probability of spam
y_pred     = (proba_test >= .5).astype(int) # prediction of spam (1) or ham (0)

print("\nClassification report @ threshold=0.5")
print(classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=3))

# -----------------------------
# ROC Curve
# -----------------------------
fpr, tpr, _ = roc_curve(y_test, proba_test)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"MultinomialNB (AUC={roc_auc:.3f})")
plt.plot([0, 1], [0, 1], "--", linewidth=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (SMS Spam)")
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig("roc_sms_nb_sklearn.png", dpi=150)

# -----------------------------
# Precision–Recall Curve
# -----------------------------
prec, rec, _ = precision_recall_curve(y_test, proba_test)
ap = average_precision_score(y_test, proba_test)

plt.figure()
plt.plot(rec, prec, label=f"MultinomialNB (AP={ap:.3f})")
baseline = np.mean(y_test)  # spam prevalence
plt.hlines(baseline, 0, 1, linestyles="dashed")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve (SMS Spam)")
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig("pr_sms_nb_sklearn.png", dpi=150)