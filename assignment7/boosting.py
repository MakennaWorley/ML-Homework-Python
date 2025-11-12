import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier

# If xgboost isn't installed, run: pip install xgboost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("Warning: xgboost is not installed; XGBoost part will be skipped. Run 'pip install xgboost'")


# ----------------------------------------------------
#  Helper: plot decision boundary for any classifier
# ----------------------------------------------------
def plot_decision_boundary(clf_predict, X, y, filename, title="Decision boundary", h=0.02):
    """
    clf_predict: function that takes X (n_samples, 2) and returns predicted labels {0,1}
    """
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    Z = clf_predict(grid)          # {0,1} predictions on the grid
    Z = Z.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k")
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.tight_layout()
    plt.savefig(filename+'.png')
    plt.show()

# ----------------------------------------------------
#  Step 0: Make data (same moons data as before)
# ----------------------------------------------------
X, y = make_moons(n_samples=400, noise=0.25, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# AdaBoost formulas use labels in {-1, +1}, so convert:
y_train_pm = np.where(y_train == 1, 1, -1)   # +1 for class 1, -1 for class 0
y_test_pm  = np.where(y_test  == 1, 1, -1)


# ----------------------------------------------------
#  AdaBoost implementation (depth-1 decision trees)
# ----------------------------------------------------
def adaboost_train(X, y_pm, M=200):
    """
    Train AdaBoost with depth-1 decision trees (stumps).

    X    : training features
    y_pm : labels in {-1, +1}
    M    : max number of boosting rounds

    returns:
        alphas : array of alpha_k
        stumps : list of shallow DecisionTreeClassifier models
    """
    N = len(y_pm)

    # 1. Initialization
    w = np.ones(N, dtype=float) / N
    alphas = []
    stumps = []

    for k in range(M):
        # 2a. Fit Weak Learner G_k using current weights w via calling DecisionTreeClassifier
        stump = DecisionTreeClassifier(max_depth=1, random_state=1234 + k)
        stump.fit(X, y_pm, sample_weight=w)

        # Do not forget normalize err_k.
        pred = stump.predict(X)

        # 2b. Calculate weighted error Err_k
        incorrect = (pred != y_pm).astype(float)
        err_k = np.dot(w, incorrect) / np.sum(w)

        # Early stopping using break if err_k is negative or larger than 0.5.
        if err_k <= 0.0:
            alpha_k = 1.0
            alphas.append(alpha_k)
            stumps.append(stump)
            break
        if err_k >= 0.5:
            break

        # 2c. Calculate learner weight alpha_k
        alpha_k = 0.5 * np.log((1.0 - err_k) / err_k)

        # 2d. Update weights
        w *= np.exp(-alpha_k * y_pm * pred)

        # Normalize so weights sum to 1
        w_sum = np.sum(w)
        if w_sum == 0.0:
            alphas.append(alpha_k)
            stumps.append(stump)
            break
        w /= w_sum

        # Update alphas and stumps
        alphas.append(alpha_k)
        stumps.append(stump)

    return alphas, stumps


def adaboost_predict(X, alphas, stumps):
            
    # Return label as 0 or 1 even though it is -1 and 1 in AdaBoost.
    agg = np.zeros(X.shape[0], dtype=float)
    for alpha_k, stump in zip(alphas, stumps):
        agg += alpha_k * stump.predict(X)

    signed = np.sign(agg)
    signed[signed == 0] = 1
    return (signed == 1).astype(int)

# ----------------------------------------------------
#  Train AdaBoost and visualize (depth-1 trees)
# ----------------------------------------------------
alphas, stumps = adaboost_train(X_train, y_train_pm, M=200)
print(f"Number of AdaBoost weak learners: {len(alphas)}")

def boosted_predict(X_new):
    return adaboost_predict(X_new, alphas, stumps)

plot_decision_boundary(
    boosted_predict,
    X_train,
    y_train,
    filename = 'adaboost',
    title="AdaBoost (depth-1 stumps) on Moons"
)

# ----------------------------------------------------
#  Gradient Boosting (sklearn) on the same data
# ----------------------------------------------------

# Call GradientBoostingClassifier here:
gbrt = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    subsample=1.0,
    random_state=7
)
gbrt.fit(X_train, y_train)

def gbrt_predict(X):
        
    # Return label as 0 or 1.
    return gbrt.predict(X).astype(int)

plot_decision_boundary(
    gbrt_predict,
    X_train,
    y_train,
    filename = 'gb',
    title="Gradient Boosting (sklearn) on Moons"
)


# ----------------------------------------------------
#  XGBoost on the same data (if available)
# ----------------------------------------------------

# Call XGBClassifier here:
xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=7,
    n_jobs=4
)
xgb.fit(X_train, y_train)

def xgb_predict(X):

    # Return label as 0 or 1.
    return xgb.predict(X).astype(int)

plot_decision_boundary(
    xgb_predict,
    X_train,
    y_train,
    filename='xgboost',
    title="XGBoost on Moons"
)

