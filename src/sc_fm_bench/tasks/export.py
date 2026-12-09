"""Portable, donor-disjoint split assignment artifacts."""

from pathlib import Path

import pandas as pd
from anndata import AnnData, read_h5ad

from sc_fm_bench.tasks.splits import assert_disjoint_groups, donor_group_splits


def export_annotation_split(
    adata: AnnData,
    output: Path,
    group_key: str = "donor_id",
    obs_id_key: str | None = None,
    n_splits: int = 5,
    test_fold: int = 0,
    validation_fold: int = 1,
) -> pd.DataFrame:
    """Write train/validation/test assignments using donor- or study-level folds."""
    if group_key not in adata.obs:
        raise ValueError(
            f"Observation column {group_key!r} is required for grouped splits."
        )
    if test_fold == validation_fold:
        raise ValueError("test_fold and validation_fold must differ.")
    if obs_id_key is None:
        obs_ids = adata.obs_names.astype(str)
    else:
        if obs_id_key not in adata.obs:
            raise ValueError(f"Observation column {obs_id_key!r} does not exist.")
        obs_ids = adata.obs[obs_id_key].astype(str)
    if not obs_ids.is_unique:
        raise ValueError("obs_id values must be unique before exporting a split.")
    folds = donor_group_splits(adata.obs[group_key], n_splits=n_splits)
    if not 0 <= test_fold < len(folds) or not 0 <= validation_fold < len(folds):
        raise ValueError("Fold indexes must be within the configured n_splits.")
    test_indices = folds[test_fold][1]
    validation_indices = folds[validation_fold][1]
    train_indices = folds[test_fold][0][
        ~pd.Index(folds[test_fold][0]).isin(validation_indices)
    ]
    groups = adata.obs[group_key].to_numpy()
    assert_disjoint_groups(groups[train_indices], groups[validation_indices])
    assert_disjoint_groups(groups[train_indices], groups[test_indices])
    assert_disjoint_groups(groups[validation_indices], groups[test_indices])
    assignments = pd.DataFrame({"obs_id": obs_ids, "split": "train"})
    assignments.loc[validation_indices, "split"] = "validation"
    assignments.loc[test_indices, "split"] = "test"
    if output.suffix == ".parquet":
        assignments.to_parquet(output, index=False)
    elif output.suffix == ".csv":
        assignments.to_csv(output, index=False)
    else:
        raise ValueError("Split output must use .csv or .parquet.")
    return assignments


def export_annotation_split_file(
    input_path: Path,
    output: Path,
    group_key: str = "donor_id",
    obs_id_key: str | None = None,
    n_splits: int = 5,
    test_fold: int = 0,
    validation_fold: int = 1,
) -> pd.DataFrame:
    """Read an AnnData file and export its leakage-checked split assignments."""
    return export_annotation_split(
        read_h5ad(input_path),
        output,
        group_key=group_key,
        obs_id_key=obs_id_key,
        n_splits=n_splits,
        test_fold=test_fold,
        validation_fold=validation_fold,
    )
