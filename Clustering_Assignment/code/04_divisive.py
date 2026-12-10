"""
04 - DIVISIVE HIERARCHICAL CLUSTERING  (top-down, DIANA)
========================================================
Idea : Start with ONE cluster that holds all points and repeatedly SPLIT it.
       This is the opposite of agglomerative clustering.
       We implement DIANA (DIvisive ANAlysis).

Steps
    1. Put all points in a single cluster.
    2. Pick the cluster with the largest diameter (its two farthest points are
       the most spread out) - it is the best one to split.
    3. SPLIT it:
         a. Move the point with the highest average distance to the others
            into a new "splinter group".
         b. Keep moving a point from the old cluster to the splinter group
            while it is closer (on average) to the splinter group than to
            the rest of the old cluster.
    4. Repeat 2-3 until k clusters exist.

Requires: numpy, matplotlib      Run: python 04_divisive.py
"""
import numpy as np
import matplotlib.pyplot as plt


class DivisiveClustering:
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters

    def _split(self, cluster, D):
        """Split one cluster into (splinter, rest) using the DIANA procedure."""
        rest = list(cluster)
        sub = D[np.ix_(rest, rest)]
        first = rest[int(sub.sum(axis=1).argmax())]          # most "different" point
        splinter = [first]
        rest.remove(first)

        while len(rest) > 1:
            # average distance to the old cluster minus average distance to the splinter group
            gain = [D[p, [q for q in rest if q != p]].mean() - D[p, splinter].mean() for p in rest]
            best = int(np.argmax(gain))
            if gain[best] <= 0:                              # nobody prefers the splinter group
                break
            splinter.append(rest.pop(best))
        return splinter, rest

    def fit(self, X):
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))
        clusters = [list(range(len(X)))]                     # step 1
        self.history_ = [[c[:] for c in clusters]]

        while len(clusters) < self.n_clusters:
            splittable = [c for c in clusters if len(c) > 1]
            target = max(splittable, key=lambda c: D[np.ix_(c, c)].max())   # step 2: largest diameter
            clusters.remove(target)
            clusters.extend(self._split(target, D))          # step 3
            self.history_.append([c[:] for c in clusters])

        self.labels_ = np.empty(len(X), dtype=int)
        for label, members in enumerate(clusters):
            self.labels_[members] = label
        return self


def make_blobs(n=150, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([(0, 0), (6, 6), (0, 7)], dtype=float)
    return np.vstack([c + 0.9 * rng.standard_normal((n // 3, 2)) for c in centers])


if __name__ == "__main__":
    X = make_blobs()
    model = DivisiveClustering(n_clusters=3).fit(X)
    print("Splits performed:", len(model.history_) - 1)
    print("Cluster sizes   :", np.bincount(model.labels_))

    steps = len(model.history_)
    fig, axes = plt.subplots(1, steps, figsize=(4.5 * steps, 4))
    for i, (ax, clusters) in enumerate(zip(np.atleast_1d(axes), model.history_)):
        labels = np.empty(len(X), dtype=int)
        for lab, members in enumerate(clusters):
            labels[members] = lab
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=18)
        ax.set_title(f"Step {i}: {len(clusters)} cluster(s)")
    plt.suptitle("Divisive (DIANA) - top-down splitting")
    plt.tight_layout()
    plt.savefig("04_divisive.png", dpi=130)
    plt.show()
