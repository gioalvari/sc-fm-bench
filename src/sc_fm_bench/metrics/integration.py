"""Small wrappers around supported scIB-style integration metrics."""

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def ari(labels: np.ndarray, clusters: np.ndarray) -> float:
    """Return adjusted Rand index between labels and clusters."""
    return float(adjusted_rand_score(labels, clusters))


def nmi(labels: np.ndarray, clusters: np.ndarray) -> float:
    """Return normalized mutual information between labels and clusters."""
    return float(normalized_mutual_info_score(labels, clusters))


def silhouette(embedding: np.ndarray, labels: np.ndarray) -> float:
    """Return silhouette score, rejecting one-cluster inputs explicitly."""
    if len(np.unique(labels)) < 2:
        raise ValueError("Silhouette requires at least two labels.")
    return float(silhouette_score(embedding, labels))
