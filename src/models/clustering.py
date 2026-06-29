"""
clustering.py
Unsupervised learning - K-Means clustering.
"""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np


def build_kmeans(n_clusters: int = 3, random_state: int = 42, **kwargs):
    """Return a fitted-ready KMeans model."""
    return KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto", **kwargs)


def train_kmeans(X, n_clusters: int = 3):
    """
    Fit KMeans on X and return (model, labels, metrics).

    Returns:
        (model, labels, metrics_dict)
    """
    model = build_kmeans(n_clusters=n_clusters)
    labels = model.fit_predict(X)

    inertia = model.inertia_
    sil_score = silhouette_score(X, labels)

    metrics = {
        "Inertia": round(float(inertia), 4),
        "Silhouette Score": round(float(sil_score), 4),
        "n_clusters": n_clusters,
    }

    print(f"  Trained: K-Means (k={n_clusters})")
    return model, labels, metrics


def find_optimal_k(X, k_range=range(2, 9)):
    """
    Run KMeans for multiple k values and return inertias and silhouette scores
    for the elbow method / optimal k selection.
    """
    inertias = []
    silhouette_scores = []
    for k in k_range:
        km = build_kmeans(n_clusters=k)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouette_scores.append(silhouette_score(X, labels))
    return list(k_range), inertias, silhouette_scores
