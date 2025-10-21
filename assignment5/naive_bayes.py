import os, csv, math, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

from sklearn.metrics import (
    classification_report,
    roc_curve, auc,
    precision_recall_curve, average_precision_score
)

# --------------------------
# Config
# --------------------------
DATA_FILE   = "SMSSpamCollection"  # TSV: label \t text
TEST_SIZE   = 0.2
RANDOM_SEED = 42

# CountVectorizer controls (roughly mirror your MIN_DF / MAX_DF_RATIO idea)
MIN_DF       = 3       # keep tokens that appear in >= 3 train docs
MAX_DF_RATIO = 0.9       # drop tokens in > 90% of train docs
ALPHA        = 1       # Laplace smoothing 1 for NB

np.random.seed(RANDOM_SEED)

# --------------------------
# Load dataset
# X are the SMS message 
# y are the labels: spam or ham 
# --------------------------
def load_sms(path):
    labels, texts = [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                continue
            lbl, txt = row[0].strip().lower(), row[1]
            if lbl not in ("ham", "spam"):  # skip odd headers/lines if any
                continue
            labels.append(1 if lbl == "spam" else 0)  # 1=spam, 0=ham
            texts.append(txt)
    return np.array(labels, dtype=int), texts

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Could not find {DATA_FILE}. Download the UCI SMS Spam Collection file "
        "and place it beside this script."
    )

y_all, X_all_text = load_sms(DATA_FILE)
print(f"Total messages: {len(X_all_text)} | spam={np.sum(y_all==1)} | ham={np.sum(y_all==0)}")

# --------------------------
# Split (stratified) via sklearn
# If TEST_SIZE is 0.2, we split the dataset as 80% training and 20% testing.
# --------------------------
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_all_text, y_all, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_all
)
print(f"Train={len(X_train_text)} (spam={np.sum(y_train==1)}), "
      f"Test={len(X_test_text)} (spam={np.sum(y_test==1)})")

# --------------------------
# Vectorize via CountVectorizer (fit on TRAIN, transform TEST)
# --------------------------
vectorizer = CountVectorizer(stop_words="english", min_df=MIN_DF, max_df=MAX_DF_RATIO)
X_train = vectorizer.fit_transform(X_train_text)
X_test  = vectorizer.transform(X_test_text)

print("Vocab size:", len(vectorizer.get_feature_names_out()))

X_train = vectorizer.fit_transform(X_train_text).toarray()
X_test  = vectorizer.transform(X_test_text).toarray()

V = len(vectorizer.vocabulary_)
print(f"Vocabulary size = {V}")

def naive_bayes(X_train, y_train, X_test, alpha=1.0, task = 'pred'):
    """
    Multinomial Naive Bayes using LOG probabilities.

    Parameters
    ----------
    X_train : ndarray of shape (n_train, V)
        Count vectors for training samples.
    y_train : ndarray of shape (n_train,)
        Class labels in {0, 1}.
    X_test : ndarray of shape (n_test, V)
        Count vectors for test samples.
    alpha : float, default=1.0
        Laplace smoothing constant.
    task : str, default=pred
        If pred, returns the prediction as spam (1) or ham (0) using threshold 0.5. 
        If prob, returns the probabilities of spam and ham for each sample in X. 
    """
    # --- coerce & basic checks ---
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=int)
    X_test = np.asarray(X_test, dtype=np.float64)

    n_docs, V = X_train.shape

    # Your code goes here:
    spam_i = (y_train == 1)
    ham_i = (y_train == 0)

    X_spam = X_train[spam_i]
    X_ham = X_train[ham_i]

    spam_token_count = X_spam.sum(axis=0)
    ham_token_count = X_ham.sum(axis=0)

    spam_token_sum = spam_token_count.sum()
    ham_token_sum = ham_token_count.sum()

    spam_token_p = (spam_token_count + alpha) / (spam_token_sum + alpha * V)
    ham_token_p = (ham_token_count + alpha) / (ham_token_sum + alpha * V)

    spam_p = np.mean(y_train).astype(float)
    ham_p = 1 - spam_p

    spam_token_log_p = np.log(spam_token_p)
    ham_token_log_p = np.log(ham_token_p)

    spam_log_p = np.log(spam_p)
    ham_log_p = np.log(ham_p)

    spam_s = X_test @ spam_token_log_p + spam_log_p
    ham_s = X_test @ ham_token_log_p + ham_log_p

    if task == "pred":
        # Your code goes here:
        return (spam_s > ham_s).astype(int)

    elif task == "prob":
        # Your code goes here:
        spam_prob = 1 / (1 + np.exp(ham_s - spam_s))
        ham_prob = 1 - spam_prob
        return np.vstack([ham_prob, spam_prob]).T

# prediction 
y_pred =  naive_bayes(X_train, y_train, X_test, alpha=ALPHA, task="pred")

# --------------------------
# Manual metrics & curves
# --------------------------
def confusion_counts(y_true, y_pred):
    # Your code goes here:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    return tp, fp, tn, fn

def precision_recall_f1(tp, fp, tn, fn):
    # Your code goes here:
    prec = tp / (tp + fp + 1e-10)
    rec = tp / (tp + fn + 1e-10)
    f1 = 2 * prec * rec / (prec + rec + 1e-10)
    acc = (tp + tn) / (tp + tn + fp + fn)
    
    return prec, rec, f1, acc

# Evaluate @ threshold 0.5
tp, fp, tn, fn = confusion_counts(y_test, y_pred)
prec, rec, f1, acc = precision_recall_f1(tp, fp, tn, fn)
print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
print(f"Precision={prec:.3f} Recall={rec:.3f} F1={f1:.3f} Accuracy={acc:.3f}")


# probability
proba_test =  naive_bayes(X_train, y_train, X_test, alpha=ALPHA, task = "prob")[:, 1] # second column is the probabilities of spam 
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
plt.savefig("roc_sms_nb.png", dpi=150)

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
plt.savefig("pr_sms_nb.png", dpi=150)

