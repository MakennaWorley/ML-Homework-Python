from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import kmeans_plusplus
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_wine


def kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    K-means clustering with multiple restarts.
    Initialization uses scikit-learn's kmeans_plusplus.

    Returns:
        centers: (k, d)
        labels:  (n,)
        inertia: float (sum of squared distances to assigned centers)
    """
    best_inertia = np.inf
    best_centers = None
    best_labels = None

    # Your code goes here:
    rng = np.random.default_rng()
    n, d = X.shape

    for run in range(n_init):
        centers, labels = kmeans_plusplus(X, n_clusters=k)
        prev_inertia = None

        for i in range(max_iter):
            dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)

            labels = np.argmin(dists, axis=1)
            inertia = np.sum(dists[np.arange(n), labels])

            if prev_inertia is not None:
                rel_change = abs(prev_inertia - inertia) / max(prev_inertia, 1e-12)
                if rel_change < tol:
                    break

            new_centers = np.empty_like(centers)
            for c in range(k):
                mask = (labels == c)
                if np.any(mask):
                    new_centers[c] = X[mask].mean(axis=0)
                else:
                    new_centers[c] = X[rng.integers(0, n)]
            centers = new_centers
            prev_inertia = inertia

        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        inertia = np.sum(dists[np.arange(n), labels])

        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.copy()
            best_labels = labels.copy()

    return best_centers, best_labels, best_inertia


# ---------- Plot helpers ----------

def elbow_plot(X: np.ndarray, k_values: list[int]):
    inertias = []
    for k in k_values:
        _, _, J = kmeans(X, k, n_init=10)
        inertias.append(J)

    plt.figure()
    plt.plot(k_values, inertias, marker='o')
    plt.title("Elbow Curve")
    plt.xlabel("k")
    plt.ylabel("Inertia (sum of squared distances)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("elbow_plot.png", dpi=150)
    plt.close()


def silhouette_curve(X: np.ndarray, k_values: list[int]):
    scores = []
    for k in k_values:
        if k < 2:
            scores.append(np.nan)
            continue
        _, labels, _ = kmeans(X, k, n_init=10)
        scores.append(silhouette_score(X, labels))
    plt.figure()
    plt.plot(k_values, scores, marker='o')
    plt.title("Silhouette Score vs k")
    plt.xlabel("k")
    plt.ylabel("Silhouette score")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("silhouette_curve.png", dpi=150)
    plt.close()


def silhouette_barplot(X: np.ndarray, k: int):
    """
    Detailed silhouette diagram like:
    https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html
    """
    centers, labels, _ = kmeans(X, k, n_init=10)
    sample_sil = silhouette_samples(X, labels)

    y_lower = 10
    plt.figure(figsize=(6.5, 5))
    for c in range(k):
        cluster_sil = np.sort(sample_sil[labels == c])
        size_c = cluster_sil.shape[0]
        y_upper = y_lower + size_c
        plt.fill_betweenx(
            np.arange(y_lower, y_upper),
            0, cluster_sil,
            alpha=0.7
        )
        plt.text(-0.05, y_lower + 0.5 * size_c, str(c))
        y_lower = y_upper + 10  # 10 for spacing

    # Average silhouette
    s_avg = sample_sil.mean()
    plt.axvline(x=s_avg, color="red", linestyle="--", linewidth=1.5, label=f"avg={s_avg:.3f}")

    plt.title(f"Silhouette plot for k={k}")
    plt.xlabel("Silhouette coefficient values")
    plt.ylabel("Cluster label")
    plt.yticks([])  # Clear the yaxis labels / ticks
    plt.legend()
    plt.tight_layout()
    plt.savefig("silhouette_barplot_"+str(k)+".png", dpi=150)
    plt.close()


def pca_scatter(X: np.ndarray, labels: np.ndarray, centers: np.ndarray):
    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(X)
    C2 = pca.transform(centers)

    plt.figure(figsize=(6.5, 5))
    k = len(np.unique(labels))
    for c in range(k):
        mask = (labels == c)
        plt.scatter(Z[mask, 0], Z[mask, 1], s=20, label=f"Cluster {c}", alpha=0.8)
    plt.scatter(C2[:, 0], C2[:, 1], marker="X", s=120, edgecolor="k", linewidths=1.2, label="Centroids")
    plt.title("Scatter Plot")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("Scatter_Plot_PCA.png", dpi=150)
    plt.close()

def run_kmeans(X, K):
    centers, labels, inertia = kmeans(X, K, n_init=20)

    # Draw first two components of the data 
    pca_scatter(X, labels, centers)

    print(f"inertia={inertia:.1f}")


if __name__ == "__main__":
    # Load wine data 
    # Same data from https://archive.ics.uci.edu/dataset/109/wine
    wine = load_wine()
    X_raw = wine.data
    X = StandardScaler().fit_transform(X_raw)

    # Initilize values of k from 2 to 11
    k_values = list(range(2, 11))

    # 1. elbow plot
    elbow_plot(X, k_values)
    
    # 2. silhouette curve
    silhouette_curve(X, k_values)

    # 3. silhouette plot given k 
    silhouette_barplot(X, 3)
    silhouette_barplot(X, 4) # choose a different k to run
                       
    # Based on 1, 2, and 3, choose a best K
    Best_K = 3 # replace ? as best k
    
    # Run kmeans using the best K
    run_kmeans(X, Best_K)
