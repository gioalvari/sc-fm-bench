"""Tests for explicit unavailable foundation-model adapters."""

import pytest
from anndata import AnnData

from sc_fm_bench.models.base import Embedder
from sc_fm_bench.models.foundation import GeneformerEmbedder, ScGPTEmbedder, UCEEmbedder


@pytest.mark.parametrize(
    "adapter", [ScGPTEmbedder(), GeneformerEmbedder(), UCEEmbedder()]
)
def test_foundation_adapters_fail_explicitly(adapter: Embedder) -> None:
    """Unimplemented adapters fail loudly rather than producing unknown outputs."""
    with pytest.raises(NotImplementedError, match="TODO"):
        adapter.fit(AnnData())
    with pytest.raises(NotImplementedError, match="TODO"):
        adapter.transform(AnnData())
