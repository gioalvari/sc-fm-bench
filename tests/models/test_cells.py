"""Tests for synthesising cell-level predictions."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sc_fm_bench.models import synthesize_cells

GENES = ["g0", "g1", "g2"]


@pytest.fixture()
def control_mean() -> pd.Series:
    """Control mean profile."""
    return pd.Series([1.0, 2.0, 0.5], index=GENES)


@pytest.fixture()
def pred_means() -> pd.DataFrame:
    """Two predicted perturbation means."""
    return pd.DataFrame(
        [[2.0, 2.0, 0.0], [1.0, 3.0, 0.5]], index=["A", "A+B"], columns=GENES
    )


def test_constant_controls_reproduce_clipped_predictions(
    pred_means: pd.DataFrame, control_mean: pd.Series
) -> None:
    """With identical control cells every synthetic cell equals the prediction."""
    controls = np.tile(control_mean.to_numpy(), (4, 1))
    adata = synthesize_cells(
        pred_means, controls, control_mean, 5, np.random.default_rng(0)
    )
    assert adata.shape == (15, 3)
    assert list(adata.var_names) == GENES
    assert adata.obs["perturbation"].value_counts().to_dict() == {
        "control": 5,
        "A": 5,
        "A+B": 5,
    }
    assert adata.obs_names.is_unique
    x = np.asarray(adata.X)
    np.testing.assert_allclose(x[:5], controls[:1].repeat(5, axis=0))
    np.testing.assert_allclose(x[5:10], np.tile(pred_means.loc["A"], (5, 1)))


def test_noise_comes_from_control_cells_and_clips(control_mean: pd.Series) -> None:
    """Deltas shift resampled controls; negative values are clipped to zero."""
    rng = np.random.default_rng(3)
    controls = rng.uniform(0.0, 3.0, size=(50, 3))
    pred = pd.DataFrame([[-5.0, 2.0, 0.5]], index=["A"], columns=GENES)
    adata = synthesize_cells(
        pred, sparse.csr_matrix(controls), control_mean, 30, np.random.default_rng(0)
    )
    perturbed = np.asarray(adata.X)[30:]
    assert np.all(perturbed[:, 0] == 0.0)
    assert perturbed[:, 1].std() > 0
    again = synthesize_cells(pred, controls, control_mean, 30, np.random.default_rng(0))
    np.testing.assert_array_equal(np.asarray(again.X), np.asarray(adata.X))


def test_synthesize_cells_validation(
    pred_means: pd.DataFrame, control_mean: pd.Series
) -> None:
    """Invalid inputs raise ValueError."""
    rng = np.random.default_rng(0)
    controls = np.ones((3, 3))
    with pytest.raises(ValueError, match="n_cells"):
        synthesize_cells(pred_means, controls, control_mean, 0, rng)
    with pytest.raises(ValueError, match="duplicated"):
        synthesize_cells(
            pd.concat([pred_means, pred_means]), controls, control_mean, 2, rng
        )
    with_ctrl = pred_means.rename(index={"A": "control"})
    with pytest.raises(ValueError, match="must not contain the control"):
        synthesize_cells(with_ctrl, controls, control_mean, 2, rng)
    with pytest.raises(ValueError, match="control_mean genes"):
        synthesize_cells(pred_means, controls, control_mean.iloc[:2], 2, rng)
    with pytest.raises(ValueError, match="cells x genes"):
        synthesize_cells(pred_means, np.ones((3, 2)), control_mean, 2, rng)
    with pytest.raises(ValueError, match="empty"):
        synthesize_cells(pred_means, np.ones((0, 3)), control_mean, 2, rng)
    bad = pred_means.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        synthesize_cells(bad, controls, control_mean, 2, rng)
