"""Shared small synthetic AnnData fixtures."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData


@pytest.fixture()
def tiny_adata() -> AnnData:
    """Return a linearly separable six-cell expression fixture."""
    return AnnData(
        X=np.array(
            [[5, 0, 0], [4, 1, 0], [3, 0, 1], [0, 5, 0], [1, 4, 0], [0, 3, 1]],
            dtype=float,
        ),
        obs=pd.DataFrame(
            {
                "donor_id": ["d1", "d1", "d2", "d3", "d3", "d4"],
                "cell_type": ["a", "a", "a", "b", "b", "b"],
            }
        ),
    )
