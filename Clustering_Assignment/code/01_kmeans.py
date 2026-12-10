"""
01 - K-MEANS  (Centroid-based clustering)
=========================================
Idea : Represent every cluster by the MEAN (centroid) of its points.
Goal : Minimise inertia = sum of squared distances from each point to its centroid.

Steps (Lloyd's algorithm, repeated n_init times - the best run is kept)
    1. Choose k initial centroids (we use k-means++ for a good start).
    2. ASSIGN  every point to its nearest centroid.
    3. UPDATE  every centroid to the mean of the points assigned to it.
    4. Repeat 2-3 until the centroids stop moving.

Requires: numpy, matplotlib      Run: python 01_kmeans.py
"""
import numpy as np
import matplotlib.pyplot as plt


class KMeans:
    def __init__(self, k=3, n_init=10, max_iter=100, tol=1e-6, seed=0):
        self.k = k
        self.n_init = n_init          # number of random restarts (best result is kept)
        self.max_iter = max_iter
        self.tol = tol
        self.rng = np.random.default_rng(seed)

    def _init_centroids(self, X):
        """k-means++: pick far-apart starting centroids."""
        centroids = [X[self.rng.integers(len(X))]]
        for _ in range(1, self.k):
            # squared distance of every point to its closest chosen centroid
            d2 = np.min([((X - c) ** 2).sum(axis=1) for c in centroids], axis=0)
            centroids.append(X[self.rng.choice(len(X), p=d2 / d2.sum())])
        return np.array(centroids)

    def _assign(self, X):
        """Label of the nearest centroid for every point."""
        dist = np.linalg.norm(X[:, None, :] - self.centroids_[None, :, :], axis=2)
        return dist.argmin(axis=1)

    def _run_once(self, X):
        """One full run of Lloyd's algorithm from a fresh k-means++ start."""
        self.centroids_ = self._init_centroids(X)
        for _ in range(self.max_iter):
            labels = self._assign(X)                                   # step 2
            new_centroids = np.array([
                X[labels == j].mean(axis=0) if np.any(labels == j)     # step 3
                else self.centroids_[j]                                # keep empty cluster
                for j in range(self.k)
            ])
            shift = np.linalg.norm(new_centroids - self.centroids_)
            self.centroids_ = new_centroids
            if shift < self.tol:                                       # step 4
                break
        labels = self._assign(X)
        inertia = ((X - self.centroids_[labels]) ** 2).sum()
        return self.centroids_, labels, inertia

    def fit(self, X):
        best = None
        for _ in range(self.n_init):                                   # K-Means can hit a bad local
            result = self._run_once(X)                                 # optimum, so restart and keep
            if best is None or result[2] < best[2]:                    # the run with lowest inertia
                best = result
        self.centroids_, self.labels_, self.inertia_ = best
        return self


def make_blobs(n=300, centers=((0, 0), (6, 6), (0, 7)), std=0.9, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array(centers, dtype=float)
    X = np.vstack([c + std * rng.standard_normal((n // len(centers), 2)) for c in centers])
    return X


if __name__ == "__main__":
    X = make_blobs()
    model = KMeans(k=3).fit(X)
    print("Centroids:\n", np.round(model.centroids_, 2))
    print("Inertia  :", round(model.inertia_, 2))

    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="viridis", s=18)
    plt.scatter(*model.centroids_.T, c="red", marker="*", s=300, edgecolor="k", label="centroids")
    plt.title("K-Means (k=3)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("01_kmeans.png", dpi=130)
    plt.show()
