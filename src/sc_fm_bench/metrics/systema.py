"""Systema evaluation metrics (Vinas Torne et al., Nat Biotechnol 2025).

Systema argues that deltas against the control mean reward models that only
capture the systematic shift shared by all perturbations. It therefore scores
deltas against the *perturbed centroid*, the average of the training
perturbation centroids, and measures whether each prediction is closer to its
own ground truth than to the ground truth of other held-out perturbations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from sc_fm_bench.metrics._utils import align_profiles, de_positions, pearson_or_nan

SYSTEMA_COLUMNS = ("systema_pearson_delta", "systema_pearson_delta_top20de")


def perturbed_centroid_reference(
    train_means: pd.DataFrame, control_label: str = "control"
) -> pd.Series:
    """Average the training perturbation centroids.

    Port of ``average_of_perturbation_centroids`` (Systema,
    ``evaluation/eval_utils.py``): the mean, with equal weight per
    perturbation, of the per-perturbation mean profiles of the perturbed
    (non-control) *training* cells, as recommended in Systema's
    ``evaluation/README.md`` (``pert_adata = train_adata[control == 0]``).

    Parameters
    ----------
    train_means : pandas.DataFrame
        Training pseudobulk profiles (perturbations x genes); a control row, if
        present, is excluded.
    control_label : str, default="control"
        Label of the control row.

    Returns
    -------
    pandas.Series
        Reference profile indexed by gene.

    Raises
    ------
    ValueError
        If there are no perturbed training profiles.
    """
    perturbed = train_means.drop(index=[control_label], errors="ignore")
    if perturbed.empty:
        raise ValueError("No perturbed training profiles to build the reference.")
    reference = perturbed.astype(float).mean(axis=0)
    reference.name = "perturbed_centroid"
    return reference


def pearson_delta_reference(
    pred: pd.DataFrame,
    truth: pd.DataFrame,
    reference: pd.Series,
    top_de: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Pearson correlation of deltas against a custom reference.

    Port of ``pearson_delta_reference_metrics`` (Systema,
    ``evaluation/pearson_delta_reference_metrics.py``): ``corr_all_allpert``
    is Pearson(``truth - reference``, ``pred - reference``) over all genes and
    ``corr_20de_allpert`` the same restricted to the top-20 DE genes. The
    reference script relies on an undefined global ``top20_de_idxs``; here the
    DE genes are passed explicitly via ``top_de``. Undefined correlations
    (``scipy.stats.pearsonr`` warns and returns NaN) are NaN.

    Parameters
    ----------
    pred : pandas.DataFrame
        Predicted mean expression (perturbations x genes).
    truth : pandas.DataFrame
        Ground-truth means with the same perturbations and genes.
    reference : pandas.Series
        Reference profile, typically :func:`perturbed_centroid_reference`.
    top_de : Mapping of str to Sequence of str, optional
        Evaluation-only DE genes per perturbation computed from held-out ground
        truth versus control. When ``None`` the top-20 column is NaN.

    Returns
    -------
    pandas.DataFrame
        Index = perturbations; columns ``systema_pearson_delta``
        (``corr_all_allpert``) and ``systema_pearson_delta_top20de``
        (``corr_20de_allpert``).

    Raises
    ------
    ValueError
        On misaligned perturbations or genes, or invalid ``top_de`` entries.
    """
    pred_aligned, truth_aligned, ref = align_profiles(pred, truth, reference)
    pred_delta = pred_aligned.to_numpy() - ref.to_numpy()
    true_delta = truth_aligned.to_numpy() - ref.to_numpy()
    rows: list[dict[str, float]] = []
    for i, label in enumerate(pred_aligned.index):
        positions = de_positions(top_de, str(label), truth_aligned.columns)
        top = (
            float("nan")
            if positions is None
            else pearson_or_nan(true_delta[i, positions], pred_delta[i, positions])
        )
        rows.append(
            {
                "systema_pearson_delta": pearson_or_nan(true_delta[i], pred_delta[i]),
                "systema_pearson_delta_top20de": top,
            }
        )
    return pd.DataFrame(
        rows,
        index=pd.Index(pred_aligned.index, name="perturbation"),
        columns=list(SYSTEMA_COLUMNS),
        dtype=float,
    )


def centroid_accuracy(pred: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """Fraction of other held-out perturbations farther than the true one.

    Port of ``calculate_centroid_accuracies`` (Systema,
    ``evaluation/centroid_accuracy.py``) for a single method: for each
    predicted perturbation ``p`` compute Euclidean distances from
    ``pred.loc[p]`` to every ground-truth profile in ``truth`` and return
    ``#{q : d(pred_p, truth_q) > d(pred_p, truth_p)} / (n_truth - 1)``. The
    comparison is strict, so ties count against the prediction. ``truth`` may
    hold more perturbations than ``pred`` (they act as decoys); every
    perturbation of ``pred`` must be in ``truth``. With a single ground-truth
    profile the score is NaN (the reference divides by zero), and so is any
    row with non-finite distances (the reference would silently score 0).

    Parameters
    ----------
    pred : pandas.DataFrame
        Predicted profiles (perturbations x genes).
    truth : pandas.DataFrame
        Ground-truth profiles of held-out perturbations (same genes).

    Returns
    -------
    pandas.Series
        Centroid accuracy in ``[0, 1]`` per predicted perturbation.

    Raises
    ------
    ValueError
        On gene mismatch, duplicated labels, or predictions without ground
        truth.
    """
    for name, frame in (("pred", pred), ("truth", truth)):
        if frame.index.has_duplicates or frame.columns.has_duplicates:
            raise ValueError(f"{name} has duplicated perturbations or genes.")
    if set(pred.columns) != set(truth.columns):
        raise ValueError("pred and truth must contain the same genes.")
    missing = pred.index.difference(truth.index)
    if len(missing):
        raise ValueError(f"{len(missing)} predicted perturbations lack ground truth.")
    pred_values = pred.loc[:, truth.columns].to_numpy(dtype=float)
    distances = cdist(pred_values, truth.to_numpy(dtype=float), metric="euclidean")
    self_columns = truth.index.get_indexer(pred.index)
    self_distances = distances[np.arange(len(pred)), self_columns]
    n_truth = len(truth)
    if n_truth < 2:
        scores = np.full(len(pred), np.nan)
    else:
        scores = (distances > self_distances[:, None]).sum(axis=1) / (n_truth - 1)
        scores[~np.all(np.isfinite(distances), axis=1)] = np.nan
    return pd.Series(
        scores,
        index=pd.Index(pred.index, name="perturbation"),
        name="centroid_accuracy",
        dtype=float,
    )
