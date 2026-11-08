"""Tests for transparent baseline models."""

import numpy as np
import pytest
from anndata import AnnData

from sc_fm_bench.models import HVGLogisticRegression, PCAEmbedder


def test_pca_embedder_returns_requested_rank(tiny_adata: AnnData) -> None:
    """PCA produces one embedding row per cell."""
    embedding = PCAEmbedder(n_components=2).fit(tiny_adata).transform(tiny_adata)
    assert embedding.shape == (6, 2)


def test_hvg_logistic_regression_fits_separable_fixture(tiny_adata: AnnData) -> None:
    """HVG logistic regression solves the synthetic classification problem."""
    labels = np.asarray(tiny_adata.obs["cell_type"])
    prediction = (
        HVGLogisticRegression(n_genes=2).fit(tiny_adata, labels).predict(tiny_adata)
    )
    assert np.array_equal(prediction, labels)


def test_baselines_reject_predict_or_transform_before_fit(tiny_adata: AnnData) -> None:
    """Baselines make their training dependency explicit."""
    with pytest.raises(RuntimeError, match="fitted"):
        PCAEmbedder().transform(tiny_adata)
    with pytest.raises(RuntimeError, match="fitted"):
        HVGLogisticRegression().predict(tiny_adata)
