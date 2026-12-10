"""
03 - AGGLOMERATIVE HIERARCHICAL CLUSTERING  (bottom-up)
=======================================================
Idea : Start with every point as its own cluster and repeatedly MERGE the two
       closest clusters until only one remains. The merge history is a tree
       (dendrogram); cutting it at a chosen level gives the final clusters.

Linkage = how the distance between two clusters is measured
    single   : distance of the two closest points
    complete : distance of the two farthest points
    average  : mean distance over all point pairs
    ward     : merge that increases the within-cluster variance the least

Steps
    1. Each point is a cluster.
    2. Find the closest pair of clusters (using the linkage).
    3. Merge them and update the distances (Lance-Williams formulas).
    4. Repeat until one cluster remains; cut the tree into k clusters.

Requires: numpy, matplotlib      Run: python 03_agglomerative.py
"""
import numpy as np
import matplotlib.pyplot as plt


class AgglomerativeClustering:
    def __init__(self, n_clusters=3, linkage="average"):
        assert linkage in ("single", "complete", "average", "ward")
        self.n_clusters = n_clusters
        self.linkage = linkage

    def _new_distance(self, dki, dkj, dij, nk, ni, nj):
        """Lance-Williams update: distance from cluster k to the merged (i U j)."""
        if self.linkage == "single":
            return min(dki, dkj)
        if self.linkage == "complete":
            return max(dki, dkj)
        if self.linkage == "average":
            return (ni * dki + nj * dkj) / (ni + nj)
        return ((nk + ni) * dki + (nk + nj) * dkj - nk * dij) / (nk + ni + nj)   # ward

    def fit(self, X):
        n = len(X)
        D0 = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))
        if self.linkage == "ward":
            D0 = D0 ** 2                                   # Ward works on squared distances
        D = np.full((2 * n - 1, 2 * n - 1), np.inf)        # room for the n-1 new clusters
        D[:n, :n] = D0
        np.fill_diagonal(D, np.inf)

        size = {i: 1 for i in range(n)}
        active = list(range(n))
        self.merges_ = []                                  # rows: (cluster_a, cluster_b, height, size)

        for step in range(n - 1):
            i, j = np.unravel_index(D.argmin(), D.shape)   # step 2: closest pair
            new = n + step
            height = np.sqrt(D[i, j]) if self.linkage == "ward" else D[i, j]
            for k in active:                               # step 3: update distances
                if k in (i, j):
                    continue
                D[k, new] = D[new, k] = self._new_distance(
                    D[k, i], D[k, j], D[i, j], size[k], size[i], size[j])
            D[[i, j], :] = np.inf
            D[:, [i, j]] = np.inf
            active = [k for k in active if k not in (i, j)] + [new]
            size[new] = size[i] + size[j]
            self.merges_.append((min(i, j), max(i, j), height, size[new]))

        self.labels_ = self._cut(n)
        return self

    def _cut(self, n):
        """Replay the first n - k merges to obtain k clusters."""
        members = {i: [i] for i in range(n)}
        for step, (a, b, _, _) in enumerate(self.merges_[: n - self.n_clusters]):
            members[n + step] = members.pop(a) + members.pop(b)
        labels = np.empty(n, dtype=int)
        for label, pts in enumerate(members.values()):
            labels[pts] = label
        return labels


def plot_dendrogram(merges, n, ax, n_clusters=None):
    """Draw the dendrogram from the merge history."""
    left, right = {}, {}
    for step, (a, b, _, _) in enumerate(merges):
        left[n + step], right[n + step] = a, b

    order = []
    def leaves(node):                                      # left-to-right leaf order
        if node < n:
            order.append(node)
        else:
            leaves(left[node]); leaves(right[node])
    leaves(2 * n - 2)
    xpos = {leaf: i for i, leaf in enumerate(order)}
    ypos = {i: 0.0 for i in range(n)}

    for step, (a, b, h, _) in enumerate(merges):
        node = n + step
        xpos[node] = (xpos[a] + xpos[b]) / 2
        ax.plot([xpos[a], xpos[a], xpos[b], xpos[b]], [ypos[a], h, h, ypos[b]], c="steelblue")
        ypos[node] = h

    if n_clusters:                                         # draw the cut line
        cut = (merges[n - n_clusters - 1][2] + merges[n - n_clusters][2]) / 2
        ax.axhline(cut, color="red", ls="--", label=f"cut -> {n_clusters} clusters")
        ax.legend()
    ax.set_xticks([]); ax.set_ylabel("merge distance"); ax.set_title("Dendrogram")


def make_blobs(n=45, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([(0, 0), (5, 5), (0, 6)], dtype=float)
    return np.vstack([c + 0.8 * rng.standard_normal((n // 3, 2)) for c in centers])


if __name__ == "__main__":
    X = make_blobs()
    model = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X)
    print("Cluster sizes:", np.bincount(model.labels_))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="viridis", s=25)
    ax[0].set_title("Agglomerative (ward, k=3)")
    plot_dendrogram(model.merges_, len(X), ax[1], n_clusters=3)
    plt.tight_layout()
    plt.savefig("03_agglomerative.png", dpi=130)
    plt.show()
