"""
Jingsai Liang
9-25-25
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.linalg import inv, det

# LDA implentation for 2D data. 
class LDA:
    def fit(self, X, y):
        """
        Input:
        1. X: a 2D array of data with size N by 2
        2. y: a 1D array of class labels
        Output:
        Please note that self contains following attributes:
        1. classes: an 1D np array of distinctive values of class labels in y, such as [0,1,2].
        2. priors: a dictionary of prior values with structure as 
            class_label:percentage of samples in this class, such as {0:0.2, 1:0.7, 2:0.1}
        3. mus: a dictionary of 2D mus of classes with structure as
            class_label:mu of the class, such as {0:[0.01,3], 1:[0.5,0.1], 2:[0.2,0.3]}
        4. Sigma: a 2 by 2 of the pooled (common) covariance matrix of all classes, which shows
            [sigma_x^2,  rho * sigma_x * sigma_y
             rho * sigma_x * sigma_y,  sigma_y^2]
            or
            [E((X-EX)(X-EX)), E((X-EX)(Y-EY))
             E((X-EX)(Y-EY)), E((Y-EY)(Y-EY))]
        5. Inverse of Sigma. 
        """
        n, d = X.shape
        self.classes = np.unique(y)
        self.priors = {}
        self.means = {}
        self.Sigma = np.zeros((d, d))
        # Your code goes here:

        classes = self.classes
        for c in classes:
            i = (y == c)
            Xi = X[i]
            self.priors[c] = Xi.shape[0] / n
            self.means[c] = Xi.mean(axis=0)

        sigma = np.zeros((d, d), dtype=float)
        for c in classes:
            Xi = X[y==c]
            mu = self.means[c]
            center = Xi - mu
            sigma = sigma + center.T @ center

        Sigma = sigma / n
        self.Sigma = Sigma

        self.Sigma_inv = inv(self.Sigma)

        return self

    def predict(self, X):
        """
        Input:
        1. data: 2-D array of data X with size N by 2.
        2. self: which contains five attributes defined in fit()
        Output:
        1. predictions: 1-D array of corresponding class labels of X. 
        """
        scores = np.zeros((X.shape[0], len(self.classes)))
        # Your code goes here:

        for r, c in enumerate(self.classes):
            mu = self.means[c]
            linear_term = X @ (self.Sigma_inv @ mu)
            constant_term = -.5 * (mu.T @ self.Sigma_inv @ mu)
            prior_term = np.log(self.priors[c]) if self.priors[c] > 0 else -np.inf
            scores[:, r] = linear_term + constant_term + prior_term

        winner_i = np.argmax(scores, axis=1)
        preds = self.classes[winner_i]

        return preds


# QDA implentation for 2D data. 
class QDA:
    def fit(self, X, y):
        """
        The input and output are same as fit() in LDA() with following differences:
        1. Each class has its own covariance matrix. So we return a dictionary of 
        Sigma with key as class label and value as a 2 by 2 matrix.
        2. logdet: log of the determinant of each Sigma. Save in a dictionary as
            class_label:log(det(Sigma))
        """
        self.classes = np.unique(y)
        self.priors = {}
        self.means = {}
        self.Sigma = {}
        self.Sigma_inv = {}
        self.logdet = {}
        # Your code goes here:

        n, d = X.shape
        classes = self.classes
        for c in classes:
            i = (y == c)
            Xi = X[i]
            X_i = Xi.shape[0]

            self.priors[c] = X_i / n
            mu = Xi.mean(axis=0)
            self.means[c] = mu

            center = Xi - mu
            sigma_i = (center.T @ center) / X_i
            self.Sigma[c] = sigma_i

            sigma_inv_k = np.linalg.inv(sigma_i)
            self.Sigma_inv[c] = sigma_inv_k

            det_val = np.linalg.det(sigma_i)
            if det_val <= 0:
                det_val = np.finfo(float).eps
            self.logdet[c] = np.log(det_val)

        return self


    def predict(self, X):
        """
        Input:
        1. data: 2-D array of data X with size N by 2.
        2. self: which contains five attributes defined in fit()
        Output:
        1. predictions: 1-D array of corresponding class labels of X. 
        """
        scores = np.zeros((X.shape[0], len(self.classes)))
        # Your code goes here:

        for r, c in enumerate(self.classes):
            mu = self.means[c]
            sigma_inv = self.Sigma_inv[c]
            logdet = self.logdet[c]
            prior_term = np.log(self.priors[c]) if self.priors[c] > 0 else -np.inf

            center = X - mu
            quad = np.einsum('ij,ij->i', center @ sigma_inv, center)
            scores[:, r] = -.5 * logdet - .5 * quad + prior_term

        winner_i = np.argmax(scores, axis=1)
        preds = self.classes[winner_i]

        return preds

"""
Visualization Code for 2D.
"""
def plot_decision_regions(X, y, model, type,  title):
    x_min, x_max = X[:,0].min() - 1.0, X[:,0].max() + 1.0
    y_min, y_max = X[:,1].min() - 1.0, X[:,1].max() + 1.0
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid).reshape(xx.shape)

    plt.figure(figsize=(7,6))
    plt.contourf(xx, yy, Z, levels=len(np.unique(y))-1, alpha=0.2)
    plt.contour(xx, yy, Z, levels=np.unique(y), linewidths=1)
    for c in np.unique(y):
        Xc = X[y == c]
        plt.scatter(Xc[:,0], Xc[:,1], s=15, label=f"class {int(c)}")
    plt.legend(loc="upper right")
    plt.title(title)
    plt.xlabel("x1"); plt.ylabel("x2")
    plt.gca().set_aspect('equal')
    plt.savefig(type+"_2D.png")
    plt.show()

def main():
    # LDA
    dataA = pd.read_csv("2D_equal_cov.csv")
    XA, yA = np.array(dataA[['x1','x2']]), np.array(dataA['y'])
    lda = LDA().fit(XA, yA)
    plot_decision_regions(XA, yA, lda, "LDA", "Dataset (Equal Covariances) — LDA")

    # QDA
    dataB = pd.read_csv("2D_unequal_cov.csv")
    XB, yB = np.array(dataB[['x1','x2']]), np.array(dataB['y'])
    qda = QDA().fit(XB, yB)
    plot_decision_regions(XB, yB, qda, "QDA", "Dataset (Unequal Covariances) — QDA")

if __name__ == "__main__":
    main()
