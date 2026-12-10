"""
08 - SPECTRAL CLUSTERING  (Graph-based clustering)
==================================================
Idea : Treat the data as a GRAPH (points = nodes, similarity = edge weight)
       and cut the graph into pieces that are strongly connected inside and
       weakly connected to each other. The eigenvectors of the graph Laplacian
       give a new space where such clusters become easy to separate with
       K-Means - even if they are curved (moons, rings).

Steps (Ng - Jordan - Weiss algorithm)
    1. Build the similarity matrix  W[i,j] = exp(-||xi - xj||^2 / (2 sigma^2)),
       keeping only each point's nearest neighbours (a k-NN graph).
    2. Degree matrix D = diag(row sums of W).
    3. Normalised Laplacian  L = I - D^(-1/2) W D^(-1/2).
    4. Take the k eigenvectors of L with the SMALLEST eigenvalues.
    5. Normalise every row to length 1 (the spectral embedding).
    6. Run K-Means on the rows of the embedding.

Requires: numpy, matplotlib      Run: python 08_spectral.py
"""
import numpy as np
import matplotlib.pyplot as plt


def simple_kmeans(Z, k, n_init=10, max_iter=100, seed=0):
    """Small K-Means used in the last step (best of n_init random starts)."""
    rng = np.random.default_rng(seed)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        centers = Z[rng.choice(len(Z), k, replace=False)]
        for _ in range(max_iter):
            labels = np.linalg.norm(Z[:, None] - centers[None], axis=2).argmin(axis=1)
            new = np.array([Z[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                            for j in range(k)])
            if np.allclose(new, centers):
                break
            centers = new
        inertia = ((Z - centers[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return best_labels


class SpectralClustering:
    def __init__(self, n_clusters=2, n_neighbors=10, sigma=None, seed=0):
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.sigma = sigma
        self.seed = seed

    def fit(self, X):
        n = len(X)
        dist2 = ((X[:, None] - X[None]) ** 2).sum(axis=2)

        # step 1: k-NN similarity graph with a Gaussian (RBF) kernel
        sigma = self.sigma or np.sqrt(np.median(np.sort(dist2, axis=1)[:, self.n_neighbors]))
        W = np.exp(-dist2 / (2 * sigma ** 2))
        nearest = np.argsort(dist2, axis=1)[:, 1:self.n_neighbors + 1]   # skip the point itself
        mask = np.zeros((n, n), dtype=bool)
        mask[np.repeat(np.arange(n), self.n_neighbors), nearest.ravel()] = True
        W = np.where(mask | mask.T, W, 0.0)                              # symmetric k-NN graph
        np.fill_diagonal(W, 0.0)

        # steps 2-3: normalised Laplacian
        d_inv_sqrt = 1.0 / np.sqrt(W.sum(axis=1))
        L = np.eye(n) - d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :]

        # step 4: eigenvectors of the k smallest eigenvalues
        eigvals, eigvecs = np.linalg.eigh(L)
        U = eigvecs[:, :self.n_clusters]

        # step 5: row normalisation
        self.embedding_ = U / np.linalg.norm(U, axis=1, keepdims=True)

        # step 6: K-Means in the embedding
        self.labels_ = simple_kmeans(self.embedding_, self.n_clusters, seed=self.seed)
        self.eigenvalues_ = eigvals[:self.n_clusters + 3]
        return self


def make_moons(n=300, noise=0.06, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, np.pi, n // 2)
    X = np.vstack([np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)]])
    return X + noise * rng.standard_normal(X.shape)


if __name__ == "__main__":
    X = make_moons()
    model = SpectralClustering(n_clusters=2, n_neighbors=10).fit(X)
    print("Cluster sizes      :", np.bincount(model.labels_))
    print("Smallest eigenvalues:", np.round(model.eigenvalues_, 4))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="viridis", s=18)
    ax[0].set_title("Spectral clustering result (two moons)")
    ax[1].scatter(model.embedding_[:, 0], model.embedding_[:, 1], c=model.labels_, cmap="viridis", s=18)
    ax[1].set_title("Spectral embedding: each cluster collapses to one point")
    plt.tight_layout()
    plt.savefig("08_spectral.png", dpi=130)
    plt.show()
