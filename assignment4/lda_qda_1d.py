"""
Jingsai Liang
9-25-25
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd

# LDA implentation for 1D data. 
def fit_lda_1d(X, y):
    """
    Input:
    1. X: 1-D array of the data
    2. y: 1-D array of the class labels, such as 0, 1, 2 for three classes. 
    Output:
    1. classes: an 1D np array of distinctive values of class labels in y, such as [0,1,2].
    2. priors: a dictionary of prior values with structure as 
        class_label:percentage of samples in this class, such as {0:0.2, 1:0.7, 2:0.1}
    3. mus: a dictionary of mus of classes with structure as
        class_label:mu of the class, such as {0:0.01, 1:0.5, 2:0.2}
    4. var: a single numerical value of the pooled (common) variance of all classes.
        please note that it is variance, not the standard deviation. 
    """
    classes = np.unique(y)
    priors = {}
    mus = {}
    pooled_var = 0 # pooled variance (shared across classes)
    # Your code goes here:

    number = len(X)

    for c in classes:
        mask = (y == c)
        number_mask = mask.sum()
        priors[c] = number_mask / number
        mus[c] = float(np.mean(X[mask]))

    for c in classes:
        mask = (y == c)
        number_mask = mask.sum()
        var_k = float(np.var(X[mask], ddof=0))
        pooled_var += (number_mask / number) * var_k

    return {"classes": classes, "priors": priors, "mus": mus, "var": pooled_var}

def predict_lda_1d(model, data):
    """
    Input:
    1. model: a dictionary returned from fit_lda_1d(X, y)
    2. data: 1-D array of data X such as [0.1, 0.2, -0.3]
    Output:
    1. preds: predictions on X. It is a 1-D array of corresponding class labels of X, such as [0,0,1]
    2. post: posterior probability on X. It is a 2-D np array of len(X) by number of classes, such as
        [[0.1, 0.2, 0.7], 
         [0.8, 0.1, 0.1],
         ....,
        ]
         where one row is a list of posterior probability of one value x in X, and
         one column is posterior probabilities of one class label of all values in X. 
    """
    classes = model["classes"]
    mus = model["mus"]
    var = model["var"]
    priors = model["priors"]
    # Your code goes here:

    data = np.array(data)
    like_cols = []

    standard_deviations = np.sqrt(var)

    for c in classes:
        mu = mus[c]
        likelihood = norm.pdf(data, loc=mu, scale=standard_deviations)
        like_cols.append(likelihood * priors[c])

    top = np.vstack([like_cols]).T
    bottom = top.sum(axis=1, keepdims=True) + 1e-15
    post = top/bottom

    i = np.argmax(post, axis=1)
    preds = classes[i]

    return preds, post

# QDA implentation for 1D data. 
def fit_qda_1d(X, y):
    """
    The input and output are same as fit_lda_1d with only one difference that
    each class has its own variance. So we return a dictionary of vars instead of 
    a single value var. 
    vars is a dictionary with structure as class_label:variance of the class, 
    such as {0:0.01, 1:0.5, 2:0.2}
    """
    classes = np.unique(y)
    priors = {}
    mus = {}
    vars = {}
    # Your code goes here:

    number = len(X)

    for c in classes:
        mask = (y == c)
        number_mask = mask.sum()
        priors[c] = number_mask / number
        i = X[mask]
        mus[c] = float(np.mean(i))
        vars[c] = float(np.var(i, ddof=0))

    return {"classes": classes, "priors": priors, "mus": mus, "vars": vars}

def predict_qda_1d(model, data):
    """
    Same as predict_lda_1d.
    """
    classes = model["classes"]
    mus = model["mus"]
    vars = model["vars"]
    priors = model["priors"]
    # Your code goes here:

    data = np.array(data)
    like_cols = []

    for c in classes:
        mu = mus[c]
        standard_deviations = np.sqrt(vars[c])
        likelihood = norm.pdf(data, loc=mu, scale=standard_deviations)
        like_cols.append(likelihood * priors[c])

    top = np.vstack([like_cols]).T
    bottom = top.sum(axis=1, keepdims=True) + 1e-15
    post = top / bottom

    i = np.argmax(post, axis=1)
    preds = classes[i]

    return preds, post

"""
Visualization Code for 1D.
"""
def plot_1d_lda_qda(X, y, type, title_prefix):
    classes = np.unique(y)
    # fit
    lda = fit_lda_1d(X, y)
    qda = fit_qda_1d(X, y)
    # grid
    x_min, x_max = X.min() - 2, X.max() + 2
    grid = np.linspace(x_min, x_max, 100)
    lda_pred, lda_post = predict_lda_1d(lda, grid)
    qda_pred, qda_post = predict_qda_1d(qda, grid)

    # 2‑panel figure: (A) data distributino, (B) LDA posterior + boundary, (C) QDA posterior + boundary
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    colors = ['r', 'b', 'g']

    # (A) Empirical 1D scatter
    ax = axes[0]
    # Rug plot (jitter for visibility)
    for c in classes:
        Xc = X[y == c]
        ax.plot(Xc, np.full_like(Xc, -0.002) - 0.002*c, '|', ms=12, label=f"class {int(c)}", color = colors[c])

    # Helper to mark decision boundaries
    def mark_boundaries(ax, pred, name):
        # boundary points where prediction changes
        change = np.where(np.diff(pred) != 0)[0]
        for idx in change:
            x0 = 0.5*(grid[idx] + grid[idx+1])
            ax.axvline(x0, linestyle=':', linewidth=3)
        ax.set_ylabel(name)

    # (B) LDA posteriors
    if type == "LDA":
        # Normal distribution of the data for LDA
        for c in classes:
            ax.plot(grid, norm.pdf(grid, loc=lda["mus"][c], scale=np.sqrt(lda["var"])), linestyle='--', color = colors[c])
        ax.set_title(f"{title_prefix} — 1D data + Normal Distribution")
        ax.legend(loc="upper left")

        ax = axes[1]
        for i, c in enumerate(classes):
            ax.plot(grid, lda_post[:, i], label=f"P(c={int(c)}|x)", color = colors[c])
        mark_boundaries(ax, lda_pred, "LDA posteriors")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper left")
        ax.set_title(f"{title_prefix} — LDA: class posterior curves & decision boundary")

    # (C) QDA posteriors
    elif type == "QDA":
        # Normal distribution of the data for QDA
        for c in classes:
            ax.plot(grid, norm.pdf(grid, loc=qda["mus"][c], scale=np.sqrt(qda["vars"][c])), linestyle='--', color = colors[c])
        ax.set_title(f"{title_prefix} — 1D data + Normal Distribution")
        ax.legend(loc="upper left")

        ax = axes[1]
        for i, c in enumerate(classes):
            ax.plot(grid, qda_post[:, i], label=f"P(c={int(c)}|x)", color = colors[c])
        mark_boundaries(ax, qda_pred, "QDA posteriors")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper left")
        ax.set_title(f"{title_prefix} — QDA: class posterior curves & decision boundary")

        axes[-1].set_xlabel("x (one-dimensional feature)")

    plt.tight_layout()
    plt.savefig(type + "_1D.png")
    plt.show()

def main():
    # Read data for LDA
    data_a = pd.read_csv("1D_equal_cov.csv")
    Xa, ya = data_a['x'], data_a['y']
    plot_1d_lda_qda(Xa, ya, "LDA", "Equal variance (shared σ²)")

    # Read data for QDA
    data_b = pd.read_csv("1D_unequal_cov.csv")
    Xb, yb = data_b['x'], data_b['y']
    plot_1d_lda_qda(Xb, yb, "QDA", "Unequal variance (class-specific σ²)")

if __name__ == "__main__":
    main()
