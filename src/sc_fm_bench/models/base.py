"""Interfaces shared by embedding adapters."""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from anndata import AnnData


class Embedder(ABC):
    """Abstract adapter which maps cells to a dense embedding."""

    @abstractmethod
    def fit(self, adata: AnnData) -> Self:
        """Fit the adapter using training cells only."""

    @abstractmethod
    def transform(self, adata: AnnData) -> np.ndarray:
        """Embed cells without fitting on them."""
