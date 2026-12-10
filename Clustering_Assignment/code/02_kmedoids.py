"""
02 - K-MEDOIDS  (Centroid-based / representative-point clustering)
==================================================================
Idea : Like K-Means, but each cluster is represented by a MEDOID - an ACTUAL
       data point that has the smallest total distance to the other members.
       Because the centre must be a real point, it is robust to outliers and
       works with any distance (Manhattan, cosine, ...).

Steps (alternating / Voronoi-iteration version of PAM)
    1. Pick k random points as the initial medoids.
    2. ASSIGN  every point to its nearest medoid.
    3. UPDATE  each medoid = the member with the lowest total distance
               to all other members of its cluster.
    4. Repeat 2-3 until the medoids no longer change.

Requires: numpy, matplotlib      Run: python 02_kmedoids.py
"""
import numpy as np
import matplotlib.pyplot as plt


def pairwise_distances(X, metric="euclidean"):
    diff = X[:, None, :] - X[None, :, :]
    if metric == "manhattan":
        return np.abs(diff).sum(axis=2)
    return np.sqrt((diff ** 2).sum(axis=2))


class KMedoids:
    def __init__(self, k=3, metric="euclidean", n_init=10, max_iter=100, seed=0):
        self.k = k
        self.n_init = n_init          # random restarts (best result is kept)
        self.metric = metric
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)

    def _run_once(self, D):
        medoids = self.rng.choice(len(D), self.k, replace=False)     # step 1
        for _ in range(self.max_iter):
            labels = D[:, medoids].argmin(axis=1)                    # step 2
            new_medoids = medoids.copy()
            for j in range(self.k):                                  # step 3
                members = np.where(labels == j)[0]
                if len(members) == 0:
                    continue
                cost = D[np.ix_(members, members)].sum(axis=1)       # total distance inside cluster
                new_medoids[j] = members[cost.argmin()]
            if np.array_equal(new_medoids, medoids):                 # step 4
                break
            medoids = new_medoids
        cost = D[np.arange(len(D)), medoids[D[:, medoids].argmin(axis=1)]].sum()
        return medoids, cost

    def fit(self, X):
        D = pairwise_distances(X, self.metric)                       # n x n distances
        runs = [self._run_once(D) for _ in range(self.n_init)]       # restarts avoid bad local optima
        medoids, self.cost_ = min(runs, key=lambda r: r[1])
        self.medoid_indices_ = medoids
        self.medoids_ = X[medoids]
        self.labels_ = D[:, medoids].argmin(axis=1)
        return self


def make_blobs_with_outliers(n=240, seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([(0, 0), (6, 6), (0, 7)], dtype=float)
    X = np.vstack([c + 0.9 * rng.standard_normal((n // 3, 2)) for c in centers])
    outliers = np.array([[14, -4], [15, -3], [-8, -6]], dtype=float)   # a few extreme points
    return np.vstack([X, outliers])


if __name__ == "__main__":
    X = make_blobs_with_outliers()
    model = KMedoids(k=3).fit(X)
    print("Medoids (real data points):\n", np.round(model.medoids_, 2))
    print("Total cost:", round(model.cost_, 2))

    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="viridis", s=18)
    plt.scatter(*model.medoids_.T, c="red", marker="*", s=300, edgecolor="k", label="medoids")
    plt.title("K-Medoids (k=3) - medoids are real points")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_kmedoids.png", dpi=130)
    plt.show()
