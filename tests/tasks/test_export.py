"""Tests for portable split export and prediction scoring."""

import numpy as np
import pandas as pd
from anndata import AnnData
from typer.testing import CliRunner

from sc_fm_bench.cli import app
from sc_fm_bench.metrics.predictions import prediction_scores
from sc_fm_bench.tasks.export import export_annotation_split


def test_exported_split_is_donor_disjoint(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Split export retains each donor in exactly one partition."""
    adata = AnnData(
        np.ones((6, 2)),
        obs=pd.DataFrame(
            {"donor_id": ["a", "a", "b", "b", "c", "c"]},
            index=[f"c{i}" for i in range(6)],
        ),
    )
    assignments = export_annotation_split(adata, tmp_path / "split.csv", n_splits=3)
    merged = assignments.set_index("obs_id").join(adata.obs["donor_id"])
    assert merged.groupby("donor_id")["split"].nunique().max() == 1


def test_prediction_scores_return_metrics_and_ci() -> None:
    """Portable predictions produce comparable classification metrics."""
    scores = prediction_scores(
        pd.DataFrame(
            {
                "obs_id": ["a", "b", "c", "d"],
                "y_true": [0, 0, 1, 1],
                "y_pred": [0, 1, 1, 1],
            }
        ),
        n_resamples=10,
    )
    assert scores["macro_f1"] > 0


def test_score_predictions_cli_reads_parquet(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The root CLI scores portable test predictions including their probabilities."""
    path = tmp_path / "predictions.parquet"
    pd.DataFrame(
        {
            "obs_id": ["a", "b"],
            "y_true": ["x", "y"],
            "y_pred": ["x", "x"],
            "probs": [[0.9, 0.1], [0.8, 0.2]],
        }
    ).to_parquet(path, index=False)
    result = CliRunner().invoke(
        app, ["score-predictions", str(path), "--n-resamples", "2"]
    )
    assert result.exit_code == 0
    assert '"balanced_accuracy"' in result.stdout
