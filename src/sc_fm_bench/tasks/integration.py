"""Batch-integration task contracts."""

import numpy as np

from sc_fm_bench.metrics.integration import ari, nmi, silhouette


def integration_metrics(
    labels: np.ndarray, clusters: np.ndarray, embedding: np.ndarray
) -> dict[str, float | None]:
    """Compute supported scIB-style metrics and mark unavailable metrics explicitly."""
    return {
        "ari": ari(labels, clusters),
        "nmi": nmi(labels, clusters),
        "silhouette": silhouette(embedding, labels),
        "ilisi": None,
        "kbet": None,
    }
