"""Construction-free DE calibration for mean-only predictors.

cell-eval's DE metrics run a Wilcoxon test on *cells*. For mean-only
predictors the cells come from :func:`sc_fm_bench.models.synthesize_cells`
(control noise plus the predicted shift), so the number of genes called DE is
set by the synthesis (noise level, ``n_cells``, clipping), not by the model:
on Norman (GEARS-compatible splits 1-3), real cells give 557-579 DE genes per
perturbation, while additive, linear and train_mean synthetic cells give about
900-1,100, 2,650-3,100 and 3,700-3,800, and no_change 0.

The helpers here score DE recovery without synthetic cells. The real DE set of
each perturbation (FDR-controlled, from the real cells only) fixes ``k``; the
prediction is ranked by ``|predicted mean - control mean|`` and only its top
``k`` genes are compared with the real set. The predicted DE *count* never
enters, so the score does not depend on how cells were synthesised, and any
model (cell-level ones via their pseudobulk) is scored the same way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sc_fm_bench.metrics._utils import align_profiles

DE_RECOVERY_COLUMNS = ("n_real_de", "overlap_at_k", "average_precision")


def real_de_sets(
    de_table: pd.DataFrame,
    fdr: float = 0.05,
    target_col: str = "target",
    feature_col: str = "feature",
    fdr_col: str = "fdr",
) -> dict[str, list[str]]:
    """Return the significant genes per perturbation from a DE table.

    Parameters
    ----------
    de_table : pandas.DataFrame
        Long DE table, e.g. cell-eval's ``real_de.csv`` (pdex output).
    fdr : float, default=0.05
        Significance threshold on ``fdr_col`` (strictly below).
    target_col, feature_col, fdr_col : str
        Column names for perturbation, gene and adjusted p-value.

    Returns
    -------
    dict of str to list of str
        Every perturbation in the table, mapped to its significant genes
        (possibly empty), in table order.
    """
    significant = de_table[de_table[fdr_col] < fdr]
    sets: dict[str, list[str]] = {
        str(target): [] for target in de_table[target_col].unique()
    }
    for target, gene in zip(
        significant[target_col], significant[feature_col], strict=True
    ):
        sets[str(target)].append(str(gene))
    return sets


def _average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    """Average precision of ranking ``scores`` (descending) for ``relevant``."""
    order = np.argsort(-scores, kind="stable")
    hits = relevant[order]
    if not hits.any():
        return float("nan")
    precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
    return float(precision[hits].mean())


def de_recovery_at_matched_size(
    pred: pd.DataFrame,
    control_mean: pd.Series,
    real_de: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Score how well predicted shifts rank the real DE genes.

    Parameters
    ----------
    pred : pandas.DataFrame
        Predicted mean expression (perturbations x genes).
    control_mean : pandas.Series
        Control mean indexed by the same genes.
    real_de : Mapping of str to Sequence of str
        Real DE genes per perturbation (see :func:`real_de_sets`). Genes not
        in ``pred`` are ignored.

    Returns
    -------
    pandas.DataFrame
        Index = ``pred`` perturbations; ``n_real_de`` (``k``),
        ``overlap_at_k`` (fraction of the top-``k`` genes by
        ``|pred - control|`` that are real DE genes; equals recall at ``k``)
        and ``average_precision`` of that ranking. Both scores are NaN when
        ``k == 0``, the perturbation is absent from ``real_de``, or the
        predicted shift is the same for every gene (e.g. ``no_change``): such
        a prediction ranks nothing, and scoring the gene order instead would
        reward whatever order the genes happen to be stored in. Other ties are
        broken by gene order.
    """
    aligned, _, control = align_profiles(pred, pred, control_mean)
    genes = aligned.columns
    shift = np.abs(aligned.to_numpy(dtype=float) - control.to_numpy(dtype=float))
    rows: list[dict[str, float]] = []
    for i, label in enumerate(aligned.index):
        relevant = genes.isin(list(real_de.get(str(label), ())))
        k = int(relevant.sum())
        row = {
            "n_real_de": float(k),
            "overlap_at_k": np.nan,
            "average_precision": np.nan,
        }
        if k and np.ptp(shift[i]) > 0:
            top = np.argsort(-shift[i], kind="stable")[:k]
            row["overlap_at_k"] = float(relevant[top].mean())
            row["average_precision"] = _average_precision(shift[i], relevant)
        rows.append(row)
    return pd.DataFrame(
        rows,
        index=pd.Index(aligned.index, name="perturbation"),
        columns=list(DE_RECOVERY_COLUMNS),
    )
