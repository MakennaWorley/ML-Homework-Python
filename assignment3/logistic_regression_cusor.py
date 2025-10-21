from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

@dataclass
class GDConfig:
    """
    Configuration parameters for gradient descent.
    Please replace ? as default values. 
    """
    lr: float = .05  # learning rate (step size for updates)
    max_iters: int = 50_000  # max loop times in training
    tol: float = 1e-9  # tolerance for convergence
    l2: float = 0.1  # L2 regularization strength (only on w, not b)
    seed: int = 0  # random seed for reproducibility

class LogisticRegression:
    """
    Logistic Regression trained with batch Gradient Descent
    for 2D data only.

    Parameters learned:
    - w: weight vector (one weight per feature)
    - b: bias (scalar, intercept)

    Main methods:
    - fit(X, y): train the model
    - predict_proba(X): return probabilities of class 1
    - predict(X): return predicted labels (0 or 1)
    - plot_history(): visualize loss over iterations
    - plot_decision_boundary(): plot line for 2D datasets
    """

    def __init__(self, config: GDConfig):
        self.cfg = config
        self.w = None        # weight vector (learned after training)
        self.b = None        # bias scalar
        self.mu = None       # mean of each feature (for standardization)
        self.sigma = None    # std of each feature (for standardization)
        self.history = []    # store loss values for each iteration

    # ---------- helper functions ----------

    def compute_loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        """
        Compute binary cross-entropy loss with optional L2 regularization.
        L2 applies to w only (not b).
        """
        z = X @ w + b
        p = self.sigmoid(z)
        eps = 1e-12  # avoid log(0)
        ce = -(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean()

        # Add L2 penalty: (λ/2)*||w||²
        # No b in penalty. 
        if self.cfg.l2 > 0:
            ce += 0.5 * self.cfg.l2 * np.sum(w * w)
        return float(ce)

    def compute_grad(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float):
        """
        Compute gradient of loss wrt w and b.
        """
        n = X.shape[0]
        p = self.sigmoid(X @ w + b)

        # Gradient for weights
        dw = (X.T @ (p - y)) / n
        # Add L2 penalty (derivative of λ/2 * ||w||² is λw)
        if self.cfg.l2 > 0:
            dw = dw + self.cfg.l2 * w

        # Gradient for bias
        db = np.sum(p - y) / n

        return dw, db

    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        """
        Compute the sigmoid function σ(z) = 1 / (1 + exp(-z)).
        Uses clipping to avoid overflow when z is very large/small.
        """
        # Your code goes here:
        z = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))

    
    # ---------- training and prediction ----------

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the logistic regression model using batch gradient descent.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        n, d = X.shape

        """ 
        Standardization:
        1. Compute mean and std of features for standardization.
        2. Save the mu and sigma as self.mu and self.sigma.
        3. Add tiny value to sigma avoid divide-by-zero.
        4. Apply standardization using mean and std on X.
        """
        # Your code goes here:
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-12
        std = (X - self.mu) / self.sigma
        


        """
        Initialization:
        1. Initialize weights w as two small random numbers.
        2. Initialize bias b as 0.0.
        3. Initialize self.history as an empty list.
        4. Initialize current loss as positive infinity. 
        """
        # Your code goes here:
        rng = np.random.default_rng(getattr(self.cfg, "seed", None))
        weights = rng.normal(0.0, 1e-4, size=d)
        bias = 0.0
        self.history = []
        prev_loss = float('inf')


        """
        Training Loop:
        Loop at most max_iters times:
            1. Computer the loss. Call self.compute_loss(). Save the loss in loss history.
            2. Check convergence. If the relative improvement of loss is less than tol, break.
            3. Compute gradient. Call self.compute_grad() to get dw and db. 
            4. Update gradient. Use w = w - lr*dw and b = b - lr*db. 
        """
        # Your code goes here:
        for _ in range(self.cfg.max_iters):
            loss = self.compute_loss(std, y, weights, bias)
            self.history.append(loss)

            if prev_loss < float('inf'):
                rel_impr = (prev_loss - loss) / max(prev_loss, 1.0)
                if 0 <= rel_impr < self.cfg.tol:
                    break
            prev_loss = loss

            dw, db = self.compute_grad(std, y, weights, bias)
            weights -= self.cfg.lr * dw
            bias -= self.cfg.lr * db

        


        # Save learned parameters
        self.w, self.b = weights, bias
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities of class 1 for each input row.
        Do not forget to standardize X using self.mu and self.sigma.
        Call sigmoid(X multiply W + b). 
        """
        # Your code goes here: 
        X = np.asarray(X, dtype=float)
        return self.sigmoid(X @ self.w + self.b)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict class labels (0 or 1) given input X.
        Uses threshold=0.5 by default.
        Return 1 if probability is larger than the threshold. Otherwise, return 0. 
        """
        # Your code goes here: 
        prob = self.predict_proba(X)
        return (prob > threshold).astype(int)
    

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Return the accuracy by comparing y and the predictions on X.
        Print the accuracy. 
        """
        # Your code goes here: 
        y = np.asarray(y).reshape(-1)
        pred = self.predict(X)
        acc = (pred == y).mean()
        print(f"Accuracy: {acc:.4f}")
        return float(acc)

    # ---------- visualization ----------

    def plot_history(self):
        """
        Plot the training loss over iterations.
        """
        if not self.history:
            print("No history to plot. Did you call fit()?")
            return
        plt.figure()
        plt.plot(self.history)
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title("GD Convergence")
        plt.savefig("Loss_Plot.png")
        plt.show()

    def plot_decision_boundary(self, X: np.ndarray, y: np.ndarray):
        """
        Plot decision boundary line for 2D data using w and b directly.
        """
        if X.shape[1] != 2:
            raise ValueError("plot_decision_boundary requires X with 2 features.")

        # Scatter data points
        m0, m1 = (y == 0), (y == 1)
        plt.figure()
        plt.scatter(X[m0, 0], X[m0, 1], s=12, label="class 0")
        plt.scatter(X[m1, 0], X[m1, 1], s=12, marker="s", label="class 1")

        # scale back w and b from the standardized feature space
        w_raw = self.w / self.sigma
        b_raw = self.b - np.sum((self.w * self.mu) / self.sigma)

        # Decision line: w0*x1 + w1*x2 + b = 0  →  x2 = -(w0*x1 + b)/w1
        w0, w1 = w_raw[0], w_raw[1]
        x1_vals = np.linspace(X[:, 0].min(), X[:, 0].max(), 200)
        if abs(w1) < 1e-12:
            # vertical boundary if w1 ≈ 0
            x2_vals = np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200)
            plt.plot([-b_raw / w0] * len(x2_vals), x2_vals, linewidth=2)
        else:
            x2_vals = -(w0 * x1_vals + b_raw) / w1
            plt.plot(x1_vals, x2_vals, linewidth=2)

        plt.legend()
        plt.title("Decision boundary (line from w, b)")
        plt.savefig("Boundary_Line.png")
        plt.show()

# ----------------- demo -----------------
if __name__ == "__main__":
    # Create toy dataset with 2 classes
    rng = np.random.default_rng(42)
    n = 400
    X_pos = rng.normal([2.0, 2.0], [1.5, 1.5], size=(n//2, 2))
    X_neg = rng.normal([-2.0, -2.0], [2, 3], size=(n//2, 2))
    X = np.vstack([X_pos, X_neg])
    y = np.hstack([np.ones(n//2, dtype=int), np.zeros(n//2, dtype=int)])

    # Shuffle the data
    # X is 400 rows by 2 columns, where one row is one sample
    # y is a vector with 400 values of 1 or 0. 
    idx = rng.permutation(n)
    X, y = X[idx], y[idx]

    # Configuration
    """
    Replace ? to override the default value in the configuration. 
    Or delete parameter=? if using the default value of the parameter. 
    """
    cfg = GDConfig(lr=0.05, max_iters=50_000, tol=1e-9, l2=1e-4)

    # Train model
    model = LogisticRegression(cfg).fit(X, y)

    # Report accuracy on training set
    model.accuracy(X, y)

    # Plotting
    model.plot_history()
    model.plot_decision_boundary(X, y)