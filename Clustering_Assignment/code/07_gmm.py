"""
07 - GAUSSIAN MIXTURE MODEL  (Model / distribution-based clustering)
====================================================================
Idea : Assume the data come from a mixture of k Gaussian distributions.
       Each cluster has a weight (pi), a mean (mu) and a covariance (Sigma).
       Unlike K-Means this gives SOFT assignments: the probability that a
       point belongs to each cluster, and it learns elliptical shapes.

Parameters are learned with the EM (Expectation-Maximisation) algorithm:
    1. Initialise means (random points), covariances (data covariance), weights (1/k).
    2. E-step : responsibility r[i,j] = P(cluster j | point i)
                                      = pi_j N(x_i | mu_j, Sigma_j) / sum_l(...)
    3. M-step : re-estimate with the responsibilities as weights
                N_j = sum_i r[i,j]
                pi_j = N_j / n
                mu_j = sum_i r[i,j] x_i / N_j
                Sigma_j = sum_i r[i,j] (x_i - mu_j)(x_i - mu_j)^T / N_j
    4. Repeat until the log-likelihood stops improving.

Requires: numpy, matplotlib      Run: python 07_gmm.py
"""
import numpy as np
import matplotlib.pyplot as plt


class GaussianMixture:
    def __init__(self, k=3, max_iter=200, tol=1e-6, reg=1e-6, seed=0):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.reg = reg                       # tiny value added to the covariance diagonal for stability
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _log_gaussian(X, mean, cov):
        """log N(x | mean, cov) for every row of X."""
        d = X.shape[1]
        diff = X - mean
        _, logdet = np.linalg.slogdet(cov)
        maha = np.einsum("ij,ij->i", diff @ np.linalg.inv(cov), diff)   # Mahalanobis distance^2
        return -0.5 * (d * np.log(2 * np.pi) + logdet + maha)

    def _e_step(self, X):
        log_p = np.column_stack([
            np.log(self.weights_[j]) + self._log_gaussian(X, self.means_[j], self.covs_[j])
            for j in range(self.k)
        ])
        m = log_p.max(axis=1, keepdims=True)                           # log-sum-exp trick
        log_norm = m + np.log(np.exp(log_p - m).sum(axis=1, keepdims=True))
        return np.exp(log_p - log_norm), log_norm.sum()                # responsibilities, log-likelihood

    def _m_step(self, X, resp):
        n, d = X.shape
        Nk = resp.sum(axis=0)
        self.weights_ = Nk / n
        self.means_ = (resp.T @ X) / Nk[:, None]
        self.covs_ = np.array([
            ((resp[:, j, None] * (X - self.means_[j])).T @ (X - self.means_[j])) / Nk[j]
            + self.reg * np.eye(d)
            for j in range(self.k)
        ])

    def fit(self, X):
        n, d = X.shape
        self.means_ = X[self.rng.choice(n, self.k, replace=False)]       # step 1
        self.covs_ = np.array([np.cov(X.T) + self.reg * np.eye(d)] * self.k)
        self.weights_ = np.full(self.k, 1 / self.k)

        self.log_likelihood_ = []
        for _ in range(self.max_iter):
            resp, ll = self._e_step(X)                                   # step 2
            self._m_step(X, resp)                                        # step 3
            self.log_likelihood_.append(ll)
            if len(self.log_likelihood_) > 1 and abs(ll - self.log_likelihood_[-2]) < self.tol:
                break                                                    # step 4
        self.resp_ = self._e_step(X)[0]
        self.labels_ = self.resp_.argmax(axis=1)                         # hard label = most probable cluster
        return self

    def predict_proba(self, X):
        return self._e_step(X)[0]


def make_gaussians(n=450, seed=0):
    rng = np.random.default_rng(seed)
    specs = [((0, 0), [[2.0, 1.2], [1.2, 1.0]]),
             ((6, 1), [[1.0, -0.6], [-0.6, 1.5]]),
             ((3, 6), [[1.5, 0.0], [0.0, 0.4]])]
    return np.vstack([rng.multivariate_normal(m, c, n // 3) for m, c in specs])


def draw_ellipse(ax, mean, cov, color):
    """Draw the 2-standard-deviation contour of a Gaussian."""
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 100)
    pts = (vecs @ np.diag(2 * np.sqrt(vals)) @ np.array([np.cos(t), np.sin(t)])).T + mean
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=2)


if __name__ == "__main__":
    X = make_gaussians()
    model = GaussianMixture(k=3, seed=2).fit(X)
    print("Weights:", np.round(model.weights_, 3))
    print("Means  :\n", np.round(model.means_, 2))
    print("EM iterations:", len(model.log_likelihood_))
    print("Soft assignment of first point:", np.round(model.predict_proba(X[:1])[0], 3))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="viridis", s=14)
    for j in range(3):
        draw_ellipse(ax[0], model.means_[j], model.covs_[j], "red")
    ax[0].scatter(*model.means_.T, c="red", marker="*", s=250, edgecolor="k")
    ax[0].set_title("Gaussian Mixture (EM) with 2-sigma ellipses")
    ax[1].plot(model.log_likelihood_, marker="o", ms=3)
    ax[1].set_title("Log-likelihood increases every EM iteration")
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("log-likelihood")
    plt.tight_layout()
    plt.savefig("07_gmm.png", dpi=130)
    plt.show()
