"""
06 - HDBSCAN  (Hierarchical Density-Based clustering)
=====================================================
Idea : DBSCAN with a single eps cannot handle clusters of DIFFERENT densities.
       HDBSCAN runs DBSCAN for ALL eps values at once, builds a hierarchy, and
       keeps the most STABLE clusters. Only min_cluster_size must be chosen.

Steps
    1. CORE DISTANCE of a point = distance to its min_samples-th neighbour.
    2. MUTUAL REACHABILITY distance
           d_mreach(a, b) = max( core(a), core(b), dist(a, b) )
       (this pushes sparse points away from everything).
    3. Build the minimum spanning tree (MST) of that distance graph.
    4. Remove MST edges from the longest to the shortest -> single-linkage
       hierarchy (each removal splits a cluster in two).
    5. CONDENSE the tree: a split only counts when BOTH parts have at least
       min_cluster_size points, otherwise the small part is just "points
       falling out" of the big cluster.
    6. STABILITY of a cluster = sum over its points of (lambda_leave - lambda_birth)
       with lambda = 1 / distance.  Select clusters that maximise total stability
       (a parent is kept only if it is more stable than its children combined).
    7. Points that are in no selected cluster are NOISE (label = -1).

Requires: numpy, matplotlib      Run: python 06_hdbscan.py
"""
import numpy as np
import matplotlib.pyplot as plt


class HDBSCAN:
    def __init__(self, min_cluster_size=15, min_samples=None):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples or min_cluster_size

    # ---- steps 1-2 -------------------------------------------------------
    def _mutual_reachability(self, X):
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))
        core = np.sort(D, axis=1)[:, self.min_samples - 1]            # self counts as 1st neighbour
        return np.maximum(D, np.maximum(core[:, None], core[None, :]))

    # ---- step 3: Prim's algorithm ---------------------------------------
    @staticmethod
    def _mst(W):
        n = len(W)
        in_tree = np.zeros(n, dtype=bool)
        in_tree[0] = True
        best = W[0].copy()
        best_from = np.zeros(n, dtype=int)
        edges = []
        for _ in range(n - 1):
            cand = np.where(in_tree, np.inf, best)
            v = int(cand.argmin())
            edges.append((best_from[v], v, best[v]))
            in_tree[v] = True
            closer = W[v] < best
            best[closer] = W[v][closer]
            best_from[closer] = v
        return edges

    # ---- step 4: single-linkage tree from the MST -----------------------
    @staticmethod
    def _single_linkage_tree(edges, n):
        parent = list(range(2 * n - 1))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        left, right, height, size = {}, {}, {}, {i: 1 for i in range(n)}
        for step, (a, b, w) in enumerate(sorted(edges, key=lambda e: e[2])):
            ra, rb, new = find(a), find(b), n + step
            left[new], right[new], height[new] = ra, rb, max(w, 1e-12)
            size[new] = size[ra] + size[rb]
            parent[ra] = parent[rb] = new
        return left, right, height, size

    # ---- step 5-6: condense the tree and compute stability --------------
    def _condense(self, left, right, height, size, n):
        m = self.min_cluster_size
        birth, stability, children, start_node = {0: 0.0}, {0: 0.0}, {0: []}, {0: 2 * n - 2}
        next_id, stack = 1, [(2 * n - 2, 0)]
        while stack:
            node, cid = stack.pop()
            if node < n:
                continue
            l, r, lam = left[node], right[node], 1.0 / height[node]
            ls, rs = size[l], size[r]
            if ls >= m and rs >= m:                                   # real split -> two new clusters
                stability[cid] += (ls + rs) * (lam - birth[cid])
                for child in (l, r):
                    birth[next_id], stability[next_id] = lam, 0.0
                    children[next_id], start_node[next_id] = [], child
                    children[cid].append(next_id)
                    stack.append((child, next_id))
                    next_id += 1
            elif ls < m and rs < m:                                   # cluster dissolves
                stability[cid] += (ls + rs) * (lam - birth[cid])
            else:                                                     # small part falls out
                small, big = (ls, r) if ls < m else (rs, l)
                stability[cid] += small * (lam - birth[cid])
                stack.append((big, cid))
        return stability, children, start_node

    # ---- step 6: pick the most stable clusters (excess of mass) ---------
    @staticmethod
    def _select(stability, children):
        selected = {c: True for c in stability}
        for c in sorted(stability, reverse=True):                     # children before parents
            kids_total = sum(stability[k] for k in children[c])
            if children[c] and kids_total > stability[c]:
                stability[c], selected[c] = kids_total, False         # children win
            else:
                stack = list(children[c])                             # parent wins -> drop descendants
                while stack:
                    k = stack.pop()
                    selected[k] = False
                    stack.extend(children[k])
        selected[0] = False                                           # root = "everything", never a cluster
        return [c for c in selected if selected[c]]

    def fit(self, X):
        n = len(X)
        edges = self._mst(self._mutual_reachability(X))
        left, right, height, size = self._single_linkage_tree(edges, n)
        stability, children, start_node = self._condense(left, right, height, size, n)
        chosen = self._select(stability, children)

        self.labels_ = np.full(n, -1)
        for label, cid in enumerate(chosen):
            stack = [start_node[cid]]                                 # collect every point below the node
            while stack:
                node = stack.pop()
                if node < n:
                    self.labels_[node] = label
                else:
                    stack.extend((left[node], right[node]))
        self.n_clusters_ = len(chosen)
        return self


def make_varied_density(seed=0):
    """Two tight blobs + one loose blob + background noise (DBSCAN struggles here)."""
    rng = np.random.default_rng(seed)
    tight1 = np.array([0, 0]) + 0.25 * rng.standard_normal((100, 2))
    tight2 = np.array([4, 0]) + 0.25 * rng.standard_normal((100, 2))
    loose = np.array([2, 4]) + 0.9 * rng.standard_normal((100, 2))
    noise = rng.uniform(-3, 7, (20, 2))
    return np.vstack([tight1, tight2, loose, noise])


if __name__ == "__main__":
    X = make_varied_density()
    model = HDBSCAN(min_cluster_size=20, min_samples=10).fit(X)
    print("Clusters found:", model.n_clusters_)
    print("Noise points  :", int((model.labels_ == -1).sum()))

    plt.figure(figsize=(6, 5))
    noise = model.labels_ == -1
    plt.scatter(X[~noise, 0], X[~noise, 1], c=model.labels_[~noise], cmap="viridis", s=18)
    plt.scatter(X[noise, 0], X[noise, 1], c="k", marker="x", s=30, label="noise")
    plt.title(f"HDBSCAN -> {model.n_clusters_} clusters (different densities)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("06_hdbscan.png", dpi=130)
    plt.show()
