"""Thin wrapper around Arc Institute's cell-eval ``MetricsEvaluator``."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

_INSTALL_HINT = (
    "cell-eval is required for run_cell_eval; install it with "
    "`uv pip install cell-eval` (or the project's optional extra)."
)
# Same bounds as cell_eval.utils.guess_is_lognorm (epsilon, max_threshold).
_FRACTION_EPS = 1e-3
_MAX_LOG1P = 15.0


def _check_lognorm(adata: AnnData, which: str) -> None:
    """Reject count-like or out-of-range matrices before cell-eval sees them.

    cell-eval silently re-normalises integer matrices (``_convert_to_normlog``);
    this benchmark always provides ``log1p(normalize_total)`` data, so integer
    input indicates a pipeline error and is rejected instead.
    """
    matrix = adata.X
    if matrix is None:
        raise ValueError(f"adata_{which}.X is None.")
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError(f"adata_{which}.X is empty.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"adata_{which}.X contains non-finite values.")
    fraction = np.modf(values)[0]
    if not np.any(fraction > _FRACTION_EPS):
        raise ValueError(
            f"adata_{which}.X looks like integer counts; expected log1p-normalised "
            "expression."
        )
    if values.min() < 0 or values.max() >= _MAX_LOG1P:
        raise ValueError(
            f"adata_{which}.X is outside the log1p range [0, {_MAX_LOG1P})."
        )


def _validate(adata: AnnData, which: str, pert_col: str, control_label: str) -> None:
    """Check the perturbation column and control group of one AnnData."""
    if pert_col not in adata.obs.columns:
        raise ValueError(f"adata_{which}.obs has no column {pert_col!r}.")
    if control_label not in set(adata.obs[pert_col].astype(str)):
        raise ValueError(f"adata_{which} has no {control_label!r} cells.")
    _check_lognorm(adata, which)


def _to_pandas(frame: Any) -> pd.DataFrame:
    """Convert a polars (or pandas) frame returned by cell-eval to pandas."""
    if isinstance(frame, pd.DataFrame):
        return frame
    converted = frame.to_pandas()
    if not isinstance(converted, pd.DataFrame):
        raise TypeError("cell-eval returned an unexpected result type.")
    return converted


def run_cell_eval(
    adata_pred: AnnData,
    adata_real: AnnData,
    outdir: Path,
    pert_col: str = "perturbation",
    control_label: str = "control",
    num_threads: int = 4,
    profile: str = "full",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run cell-eval on cell-level predictions and ground truth.

    Calls ``cell_eval.MetricsEvaluator(adata_pred=..., adata_real=...,
    control_pert=control_label, pert_col=pert_col, num_threads=num_threads,
    outdir=str(outdir))`` and then ``.compute(profile=profile)``, which returns
    per-perturbation results and aggregated results as polars frames (and
    writes ``results.csv`` / ``agg_results.csv`` to ``outdir``); both are
    converted to pandas. See ``cell_eval/_evaluator.py`` in cell-eval.

    Mean-only predictors should be expanded to cells first with
    :func:`sc_fm_bench.models.synthesize_cells`.

    Parameters
    ----------
    adata_pred : anndata.AnnData
        Predicted cells, log-normalised, with ``obs[pert_col]``.
    adata_real : anndata.AnnData
        Ground-truth cells with the same ``var_names`` in the same order.
    outdir : pathlib.Path
        Output directory for cell-eval's CSV files (created if missing).
    pert_col : str, default="perturbation"
        ``obs`` column holding perturbation labels.
    control_label : str, default="control"
        Label of the control cells in both objects.
    num_threads : int, default=4
        Threads used by cell-eval's differential expression.
    profile : str, default="full"
        cell-eval metric profile.

    Returns
    -------
    tuple of pandas.DataFrame
        ``(results, agg_results)`` as returned by ``MetricsEvaluator.compute``.

    Raises
    ------
    ImportError
        If cell-eval is not installed.
    ValueError
        On misaligned ``var_names``, missing perturbation column or control
        cells, or input that does not look log-normalised.
    """
    if not adata_pred.var_names.equals(adata_real.var_names):
        raise ValueError(
            "adata_pred and adata_real must have identical var_names in the same order."
        )
    _validate(adata_pred, "pred", pert_col, control_label)
    _validate(adata_real, "real", pert_col, control_label)
    try:
        cell_eval = importlib.import_module("cell_eval")
    except ImportError as error:
        raise ImportError(_INSTALL_HINT) from error
    outdir.mkdir(parents=True, exist_ok=True)
    logger.info("Running cell-eval (profile=%s) into %s", profile, outdir)
    evaluator = cell_eval.MetricsEvaluator(
        adata_pred=adata_pred,
        adata_real=adata_real,
        control_pert=control_label,
        pert_col=pert_col,
        num_threads=num_threads,
        outdir=str(outdir),
    )
    results, agg_results = evaluator.compute(profile=profile)
    return _to_pandas(results), _to_pandas(agg_results)
