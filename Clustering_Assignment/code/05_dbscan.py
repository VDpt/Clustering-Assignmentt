"""
05 - DBSCAN  (Density-based clustering)
=======================================
Idea : A cluster is a dense region of points separated from other dense
       regions by sparse areas. Points in sparse areas are NOISE (outliers).

Parameters
    eps         : radius of the neighbourhood around a point
    min_samples : number of points (including itself) needed inside eps
                  for a point to be a CORE point

Point types
    CORE   : has at least min_samples points within eps
    BORDER : not core, but lies within eps of a core point
    NOISE  : neither (label = -1)

Steps
    1. For each unvisited core point, start a new cluster.
    2. Add all points within eps; if one of them is also core, add ITS
       neighbours too (the cluster "expands" through dense areas).
    3. Border points join the cluster but do not expand it.
    4. Points never reached are noise.

Requires: numpy, matplotlib      Run: python 05_dbscan.py
"""
import numpy as np
import matplotlib.pyplot as plt


class DBSCAN:
    def __init__(self, eps=0.3, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X):
        n = len(X)
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))
        neighbours = [np.where(D[i] <= self.eps)[0] for i in range(n)]
        is_core = np.array([len(nb) >= self.min_samples for nb in neighbours])

        labels = np.full(n, -1)                       # -1 = noise (until proven otherwise)
        cluster = 0
        for i in range(n):
            if labels[i] != -1 or not is_core[i]:     # already clustered, or cannot start a cluster
                continue
            labels[i] = cluster                       # step 1
            queue = [i]
            while queue:                              # step 2: expand
                p = queue.pop()
                for q in neighbours[p]:
                    if labels[q] == -1:
                        labels[q] = cluster
                        if is_core[q]:                # only core points keep expanding (step 3)
                            queue.append(q)
            cluster += 1

        self.labels_ = labels
        self.core_mask_ = is_core
        self.n_clusters_ = cluster
        return self


def make_moons(n=300, noise=0.07, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, np.pi, n // 2)
    upper = np.c_[np.cos(t), np.sin(t)]
    lower = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([upper, lower]) + noise * rng.standard_normal((n, 2))
    return X


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    X = np.vstack([make_moons(), rng.uniform(-1.5, 2.5, (25, 2))])   # moons + random noise
    model = DBSCAN(eps=0.15, min_samples=5).fit(X)
    print("Clusters found:", model.n_clusters_)
    print("Noise points  :", int((model.labels_ == -1).sum()))

    plt.figure(figsize=(6, 5))
    noise = model.labels_ == -1
    plt.scatter(X[~noise, 0], X[~noise, 1], c=model.labels_[~noise], cmap="viridis", s=18)
    plt.scatter(X[noise, 0], X[noise, 1], c="k", marker="x", s=30, label="noise")
    plt.title(f"DBSCAN (eps=0.15, min_samples=5) -> {model.n_clusters_} clusters")
    plt.legend()
    plt.tight_layout()
    plt.savefig("05_dbscan.png", dpi=130)
    plt.show()
