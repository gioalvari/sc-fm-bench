"""Shared validation helpers for perturbation metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def pearson_or_nan(x: np.ndarray, y: np.ndarray) -> float:
    """Return the Pearson correlation, or NaN when it is undefined.

    Parameters
    ----------
    x, y : numpy.ndarray
        One-dimensional vectors of equal length.

    Returns
    -------
    float
        Pearson's r; NaN with fewer than two values, non-finite values or zero
        variance in either vector.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size < 2 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return float("nan")
    x_c = x - x.mean()
    y_c = y - y.mean()
    denominator = float(np.sqrt(np.sum(x_c**2) * np.sum(y_c**2)))
    if denominator == 0.0:
        return float("nan")
    return float(np.sum(x_c * y_c) / denominator)


def align_profiles(
    pred: pd.DataFrame, truth: pd.DataFrame, reference: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Align predictions, ground truth and a reference profile.

    Parameters
    ----------
    pred : pandas.DataFrame
        Predicted profiles (perturbations x genes).
    truth : pandas.DataFrame
        Ground-truth profiles with the same perturbations and genes.
    reference : pandas.Series
        Reference profile (e.g. control mean) indexed by the same genes.

    Returns
    -------
    tuple
        ``pred`` and ``truth`` ordered by ``pred.index`` and ``truth.columns``,
        and ``reference`` ordered by ``truth.columns``; all as float.

    Raises
    ------
    ValueError
        If perturbations or genes differ, or labels are duplicated.
    """
    for name, frame in (("pred", pred), ("truth", truth)):
        if frame.index.has_duplicates or frame.columns.has_duplicates:
            raise ValueError(f"{name} has duplicated perturbations or genes.")
    if reference.index.has_duplicates:
        raise ValueError("reference has duplicated genes.")
    if set(pred.index) != set(truth.index):
        raise ValueError(
            "pred and truth must contain the same perturbations: "
            f"{len(pred.index.difference(truth.index))} only in pred, "
            f"{len(truth.index.difference(pred.index))} only in truth."
        )
    genes = truth.columns
    if set(pred.columns) != set(genes):
        raise ValueError("pred and truth must contain the same genes.")
    if set(reference.index) != set(genes):
        raise ValueError("reference genes do not match the profile genes.")
    order = pred.index
    return (
        pred.loc[order, genes].astype(float),
        truth.loc[order, genes].astype(float),
        reference.reindex(genes).astype(float),
    )


def de_positions(
    top_de: Mapping[str, Sequence[str]] | None,
    perturbation: str,
    genes: pd.Index,
) -> np.ndarray | None:
    """Return column positions of a perturbation's DE genes.

    Parameters
    ----------
    top_de : Mapping or None
        Perturbation -> DE gene names. ``None`` disables DE-restricted metrics.
    perturbation : str
        Perturbation label.
    genes : pandas.Index
        Gene columns of the evaluated profiles.

    Returns
    -------
    numpy.ndarray or None
        Integer positions, or ``None`` when ``top_de`` is ``None``.

    Raises
    ------
    ValueError
        If ``top_de`` lacks the perturbation or lists unknown genes.
    """
    if top_de is None:
        return None
    if perturbation not in top_de:
        raise ValueError(f"top_de has no entry for perturbation {perturbation!r}.")
    de_genes = pd.Index(list(top_de[perturbation]))
    positions = genes.get_indexer(de_genes)
    if np.any(positions < 0):
        raise ValueError(
            f"top_de genes for {perturbation!r} are not all in the evaluated genes."
        )
    return np.asarray(positions, dtype=int)
