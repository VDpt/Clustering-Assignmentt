# Clustering Algorithms – Assignment

| # | Algorithm | Family | File |
|---|-----------|--------|------|
| 1 | K-Means | Centroid-based | `code/01_kmeans.py` |
| 2 | K-Medoids | Centroid-based | `code/02_kmedoids.py` |
| 3 | Agglomerative | Hierarchical | `code/03_agglomerative.py` |
| 4 | Divisive (DIANA) | Hierarchical | `code/04_divisive.py` |
| 5 | DBSCAN | Density-based | `code/05_dbscan.py` |
| 6 | HDBSCAN | Density-based | `code/06_hdbscan.py` |
| 7 | Gaussian Mixture Models | Model-based | `code/07_gmm.py` |
| 8 | Spectral Clustering | Graph-based | `code/08_spectral.py` |

* `Clustering_Algorithms_Theory.pdf` – theory for all 8 algorithms.
* `sample_outputs/` – the figure produced by each script.

## Run
```
pip install -r requirements.txt
cd code
python 01_kmeans.py        # or any other file
```
Every script is stand-alone, implemented from scratch with NumPy only (matplotlib is used just for the plot),
prints a short summary, shows a plot and saves a PNG.
