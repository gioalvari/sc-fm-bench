"""Explicit placeholders for optional foundation-model adapters."""

from typing import Self

import numpy as np
from anndata import AnnData

from sc_fm_bench.models.base import Embedder


class _UnavailableFoundationModel(Embedder):
    """Base class for adapters deliberately deferred from the scaffold."""

    model_name = "foundation model"

    def fit(self, adata: AnnData) -> Self:
        """Raise until the adapter has a pinned implementation."""
        del adata
        raise NotImplementedError(
            f"TODO: implement the {self.model_name} adapter with pinned weights and "
            "a documented preprocessing contract."
        )

    def transform(self, adata: AnnData) -> np.ndarray:
        """Raise until the adapter has a pinned implementation."""
        del adata
        raise NotImplementedError(
            f"TODO: implement the {self.model_name} adapter before embedding cells."
        )


class ScGPTEmbedder(_UnavailableFoundationModel):
    """Placeholder for the optional scGPT adapter."""

    model_name = "scGPT"


class GeneformerEmbedder(_UnavailableFoundationModel):
    """Placeholder for the optional Geneformer adapter."""

    model_name = "Geneformer"


class UCEEmbedder(_UnavailableFoundationModel):
    """Placeholder for the optional UCE adapter."""

    model_name = "UCE"
