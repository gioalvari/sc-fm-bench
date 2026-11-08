"""Simple, transparent reference models."""

from typing import Self

import numpy as np
from anndata import AnnData
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from sc_fm_bench.models.base import Embedder


def _dense_matrix(adata: AnnData) -> np.ndarray:
    """Return expression values as a two-dimensional dense float array."""
    matrix = adata.X
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=float)


class PCAEmbedder(Embedder):
    """PCA baseline trained only on the training partition."""

    def __init__(self, n_components: int = 50) -> None:
        self.n_components = n_components
        self._model: PCA | None = None

    def fit(self, adata: AnnData) -> Self:
        """Fit PCA, clipping components to the available matrix rank."""
        matrix = _dense_matrix(adata)
        n_components = min(self.n_components, *matrix.shape)
        self._model = PCA(n_components=n_components, random_state=0).fit(matrix)
        return self

    def transform(self, adata: AnnData) -> np.ndarray:
        """Return PCA embeddings for cells in ``adata``."""
        if self._model is None:
            raise RuntimeError("PCAEmbedder must be fitted before transform.")
        return self._model.transform(_dense_matrix(adata))


class HVGLogisticRegression:
    """Variance-selected gene features followed by multinomial logistic regression."""

    def __init__(self, n_genes: int = 2_000, random_state: int = 0) -> None:
        self.n_genes = n_genes
        self.random_state = random_state
        self._feature_indices: np.ndarray | None = None
        self._classifier: LogisticRegression | None = None

    def fit(self, adata: AnnData, labels: np.ndarray) -> Self:
        """Select high-variance genes and fit a logistic regression classifier."""
        matrix = _dense_matrix(adata)
        n_genes = min(self.n_genes, matrix.shape[1])
        self._feature_indices = np.argsort(np.var(matrix, axis=0))[-n_genes:]
        self._classifier = LogisticRegression(
            max_iter=1_000, random_state=self.random_state
        ).fit(matrix[:, self._feature_indices], labels)
        return self

    def predict(self, adata: AnnData) -> np.ndarray:
        """Predict labels for cells after fitting the baseline."""
        if self._feature_indices is None or self._classifier is None:
            raise RuntimeError("HVGLogisticRegression must be fitted before predict.")
        return self._classifier.predict(_dense_matrix(adata)[:, self._feature_indices])
