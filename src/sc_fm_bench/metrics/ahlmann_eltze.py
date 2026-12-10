"""Ahlmann-Eltze et al. (Nat Methods 2025) double-perturbation metrics.

Port of ``notebooks/double_perturbation_analysis.Rmd`` in
``const-ae/linear_perturbation_prediction-Paper``:

* gene set (L103-109, L139): the ``n_genes = 1000`` genes with the highest
  mean expression in the control condition, ``rank(desc(observed),
  ties = "first")`` over the genes in dataset order;
* per perturbation (L140-143), with ``baseline`` the control mean (L88-90):
  ``l2 = sqrt(sum((prediction - observed)^2))`` and
  ``r2_delta = cor(prediction - baseline, observed - baseline)`` (Pearson
  delta);
* reported value: the mean over all held-out perturbations of all seeds
  (L171-172, L186-210).

Profiles are pseudobulk means of the log-normalised expression
(``run_ground_truth_for_combinatorial_perturbations.py`` L39-41).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sc_fm_bench.metrics._utils import align_profiles, pearson_or_nan

AE_N_GENES = 1000
AE_METRIC_COLUMNS = ("ae_l2", "ae_pearson_delta")


def top_expressed_genes(
    control_mean: pd.Series, n_genes: int = AE_N_GENES
) -> list[str]:
    """Return the ``n_genes`` genes with the highest control mean.

    Ties keep the gene order of ``control_mean`` (R ``ties = "first"``).

    Parameters
    ----------
    control_mean
        Control mean expression indexed by gene.
    n_genes
        Number of genes (the paper uses 1000).

    Returns
    -------
    list[str]
        Selected genes ordered by decreasing control mean.

    Raises
    ------
    ValueError
        If ``n_genes`` is not positive or exceeds the number of genes.
    """
    if n_genes < 1:
        raise ValueError("n_genes must be positive.")
    if n_genes > control_mean.size:
        raise ValueError(
            f"Need {n_genes} genes but only {control_mean.size} are available."
        )
    values = control_mean.to_numpy(dtype=float)
    order = np.argsort(-values, kind="stable")[:n_genes]
    return [str(control_mean.index[i]) for i in order]


def ahlmann_eltze_metrics(
    pred: pd.DataFrame,
    truth: pd.DataFrame,
    control_mean: pd.Series,
    n_genes: int = AE_N_GENES,
) -> pd.DataFrame:
    """Score predictions with the paper's L2 and Pearson delta.

    Parameters
    ----------
    pred
        Predicted mean expression (perturbations x genes).
    truth
        Observed means with the same perturbations and genes.
    control_mean
        Control mean (the paper's ``baseline``) indexed by the same genes. It
        also defines the gene set (:func:`top_expressed_genes`), so the gene
        columns must include the dataset's ``n_genes`` most expressed control
        genes for the values to match the paper.
    n_genes
        Size of the gene set.

    Returns
    -------
    pandas.DataFrame
        Index = perturbations (``pred`` order); columns ``ae_l2`` and
        ``ae_pearson_delta`` (NaN when the correlation is undefined, e.g. for
        a constant prediction such as no-change).
    """
    pred_aligned, truth_aligned, control = align_profiles(pred, truth, control_mean)
    genes = top_expressed_genes(control, n_genes)
    p = pred_aligned.loc[:, genes].to_numpy()
    t = truth_aligned.loc[:, genes].to_numpy()
    c = control.loc[genes].to_numpy()
    rows = [
        {
            "ae_l2": float(np.sqrt(np.sum((p[i] - t[i]) ** 2))),
            "ae_pearson_delta": pearson_or_nan(p[i] - c, t[i] - c),
        }
        for i in range(p.shape[0])
    ]
    return pd.DataFrame(
        rows,
        index=pd.Index(pred_aligned.index, name="perturbation"),
        columns=list(AE_METRIC_COLUMNS),
        dtype=float,
    )
