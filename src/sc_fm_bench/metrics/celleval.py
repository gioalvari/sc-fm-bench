"""Thin wrapper around Arc Institute's cell-eval ``MetricsEvaluator``."""

from __future__ import annotations

import importlib
import json
import os
import shutil
from importlib import metadata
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
# Packages whose versions key the real DE cache; cell-eval's real DE file name.
_DE_PACKAGES = ("cell-eval", "pdex")
_REAL_DE_FILE = "real_de.csv"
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


def _dense(adata: AnnData) -> AnnData:
    """Return ``adata`` with a dense float32 ``X`` (unchanged if already dense)."""
    if not sparse.issparse(adata.X):
        return adata
    return AnnData(
        X=np.asarray(adata.X.toarray(), dtype=np.float32),
        obs=adata.obs,
        var=adata.var,
    )


def _versions() -> dict[str, str | None]:
    """Return the versions of the packages that produce the real DE table."""
    found: dict[str, str | None] = {}
    for package in _DE_PACKAGES:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def _meta_path(cache: Path) -> Path:
    """Return the sidecar path of a real DE cache file."""
    return cache.with_name(cache.name + ".meta.json")


def _cache_meta(adata_real: AnnData, pert_col: str) -> dict[str, Any]:
    """Describe the real cells and DE software a cached table must match."""
    counts = adata_real.obs[pert_col].astype(str).value_counts()
    return {
        "versions": _versions(),
        "cells_per_group": {str(k): int(v) for k, v in sorted(counts.items())},
        "genes": [str(gene) for gene in adata_real.var_names],
    }


def _cache_is_valid(
    cache: Path, adata_real: AnnData, pert_col: str, control_label: str
) -> bool:
    """Check that a cached real DE table matches ``adata_real`` and versions.

    The sidecar must record the same cell-eval/pdex versions, cells per
    perturbation and genes, and the table must cover every non-control
    perturbation and exactly those genes.
    """
    meta_path = _meta_path(cache)
    if not cache.is_file() or not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected = _cache_meta(adata_real, pert_col)
    if meta != expected:
        return False
    table = pd.read_csv(cache, usecols=["target", "feature"], dtype=str)
    targets = set(expected["cells_per_group"]) - {control_label}
    return set(table["target"]) == targets and set(table["feature"]) == set(
        expected["genes"]
    )


def _write_meta(cache: Path, adata_real: AnnData, pert_col: str, suffix: str) -> None:
    """Write the cache sidecar atomically."""
    meta_path = _meta_path(cache)
    meta_tmp = meta_path.with_name(f".{meta_path.name}{suffix}")
    meta_tmp.write_text(
        json.dumps(_cache_meta(adata_real, pert_col)) + "\n", encoding="utf-8"
    )
    os.replace(meta_tmp, meta_path)
    logger.info("Stored real DE cache at %s", cache)


def _store_cache(outdir: Path, cache: Path, adata_real: AnnData, pert_col: str) -> None:
    """Copy ``outdir/real_de.csv`` to ``cache`` atomically, with a sidecar."""
    source = outdir / _REAL_DE_FILE
    if not source.is_file():
        logger.warning("cell-eval wrote no %s; real DE cache not stored.", source)
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    suffix = f".{os.getpid()}.tmp"
    table_tmp = cache.with_name(f".{cache.name}{suffix}")
    shutil.copyfile(source, table_tmp)
    os.replace(table_tmp, cache)
    _write_meta(cache, adata_real, pert_col, suffix)


def real_de_table(
    adata_real: AnnData,
    cache: Path | None = None,
    pert_col: str = "perturbation",
    control_label: str = "control",
    num_threads: int = 4,
) -> pd.DataFrame:
    """Return the real-cell DE table cell-eval would compute, using the cache.

    A valid ``cache`` (same rules as ``real_de_cache`` in :func:`run_cell_eval`)
    is read; otherwise the table is computed with ``pdex.pdex(adata_real,
    mode="ref", reference=control_label, groupby=pert_col, threads=num_threads,
    is_log1p=True, epsilon=0.0)``, the keyword arguments cell-eval 0.8.2 builds
    in ``_build_pdex_kwargs`` (``cell_eval/_evaluator.py``) for log-normalised
    input, and written to ``cache`` as CSV with its sidecar. The cached file is
    therefore interchangeable with cell-eval's own ``real_de.csv``, and a later
    :func:`run_cell_eval` with the same cache skips the real DE.

    Parameters
    ----------
    adata_real : anndata.AnnData
        Real control and perturbed cells, log-normalised, with
        ``obs[pert_col]``.
    cache : pathlib.Path, optional
        CSV cache keyed by the real cells; ``None`` disables caching.
    pert_col : str, default="perturbation"
        ``obs`` column holding perturbation labels.
    control_label : str, default="control"
        Label of the control cells.
    num_threads : int, default=4
        pdex threads.

    Returns
    -------
    pandas.DataFrame
        Long DE table with at least ``target``, ``feature`` and ``fdr``.

    Raises
    ------
    ImportError
        If pdex (installed with cell-eval) is missing.
    ValueError
        On a missing perturbation column or control cells, or input that does
        not look log-normalised.
    """
    _validate(adata_real, "real", pert_col, control_label)
    if cache is not None and _cache_is_valid(
        cache, adata_real, pert_col, control_label
    ):
        logger.info("Real DE cache %s: hit", cache)
        return pd.read_csv(cache, dtype={"target": str, "feature": str})
    try:
        pdex_module = importlib.import_module("pdex")
    except ImportError as error:
        raise ImportError(_INSTALL_HINT) from error
    logger.info("Computing real DE with pdex (%d threads)", num_threads)
    frame = pdex_module.pdex(
        adata=adata_real,
        groupby=pert_col,
        mode="ref",
        reference=control_label,
        threads=num_threads,
        is_log1p=True,
        epsilon=0.0,
    )
    table = _to_pandas(frame)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        suffix = f".{os.getpid()}.tmp"
        table_tmp = cache.with_name(f".{cache.name}{suffix}")
        if hasattr(frame, "write_csv"):
            frame.write_csv(table_tmp)  # same writer as cell-eval
        else:
            table.to_csv(table_tmp, index=False)
        os.replace(table_tmp, cache)
        _write_meta(cache, adata_real, pert_col, suffix)
    return table


def run_cell_eval(
    adata_pred: AnnData,
    adata_real: AnnData,
    outdir: Path,
    pert_col: str = "perturbation",
    control_label: str = "control",
    num_threads: int = 4,
    profile: str = "full",
    real_de_cache: Path | None = None,
    densify: bool = False,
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

    Differential expression of the real cells against their control (pdex
    Wilcoxon over every real control cell) is the dominant cost and does not
    depend on the prediction. ``MetricsEvaluator`` accepts it precomputed via
    ``de_real`` (a polars frame or a CSV path, read by ``_load_or_build_de`` in
    ``cell_eval/_evaluator.py``; cell-eval 0.8.2). With ``real_de_cache`` set,
    a valid cached table is passed as ``de_real=str(real_de_cache)``;
    otherwise DE is computed as usual and the ``real_de.csv`` cell-eval writes
    to ``outdir`` is copied to ``real_de_cache``. A sidecar
    ``<real_de_cache>.meta.json`` records cell-eval/pdex versions, cells per
    perturbation and genes; any mismatch, or a table that does not cover every
    non-control perturbation and gene, triggers recomputation. The cache must
    be keyed by the real cells (dataset, split, gene selection), never by
    predictor.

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
    real_de_cache : pathlib.Path, optional
        CSV file caching the real-cell DE table (see above). ``None`` disables
        caching.
    densify : bool, default=False
        Pass sparse ``X`` matrices to cell-eval as dense float32. cell-eval's
        ``pearson_edistance`` (``edistance`` in ``cell_eval/metrics/_anndata.py``)
        calls ``sklearn.metrics.pairwise_distances`` between each perturbation
        and all control cells, which is about 4x slower on CSR input (sparse
        matmul to dense); on Norman (45,823 real cells x 5,000 genes) it takes
        64 s sparse vs 15 s dense with identical values. Costs
        ``4 * n_cells * n_genes`` bytes per densified matrix (about 0.9 GB for
        Norman real cells).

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
    use_cache = real_de_cache is not None and _cache_is_valid(
        real_de_cache, adata_real, pert_col, control_label
    )
    if real_de_cache is not None:
        logger.info(
            "Real DE cache %s: %s", real_de_cache, "hit" if use_cache else "miss"
        )
    logger.info("Running cell-eval (profile=%s) into %s", profile, outdir)
    if densify:
        adata_pred, adata_real = _dense(adata_pred), _dense(adata_real)
    evaluator = cell_eval.MetricsEvaluator(
        adata_pred=adata_pred,
        adata_real=adata_real,
        de_real=str(real_de_cache) if use_cache else None,
        control_pert=control_label,
        pert_col=pert_col,
        num_threads=num_threads,
        outdir=str(outdir),
    )
    if real_de_cache is not None and not use_cache:
        _store_cache(outdir, real_de_cache, adata_real, pert_col)
    results, agg_results = evaluator.compute(profile=profile)
    return _to_pandas(results), _to_pandas(agg_results)
