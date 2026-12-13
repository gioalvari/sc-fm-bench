"""Benchmark runner: prepare data, run baselines, evaluate external predictions.

Pipeline per split seed (:func:`prepare`):

1. load and harmonise the dataset (labels, ``log1p(normalize_total 1e4)``);
2. GEARS ``simulation`` split (:mod:`sc_fm_bench.tasks.split_gears`) or the
   Ahlmann-Eltze et al. double-perturbation split
   (:mod:`sc_fm_bench.tasks.split_ahlmann_eltze`);
3. gene selection on training cells only: HVGs (control + train
   perturbations) or the most expressed control genes, forcing perturbation
   target genes present in ``var``;
4. pseudobulk means; top-k DE genes per test perturbation computed from
   held-out ground truth versus control (evaluation-only weighting, identical
   for every model).

Per run seed and predictor (:func:`run_benchmark`): fit on training
pseudobulks, predict test perturbations, score (delta metrics, Systema
metrics, DE recovery at matched size, optional cell-eval) and record compute.
The real-cell DE table (pdex, as in cell-eval) depends only on the real cells
of a split, so it is computed once per split and cached next to the prepared
data (:func:`real_de_cache_path`), shared by DE recovery and cell-eval.
"""

import hashlib
import inspect
import json
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field

from sc_fm_bench.compute import (
    SECONDS_PER_HOUR,
    detect_device,
    environment_info,
    package_versions,
    peak_rss_mb,
    timed,
)
from sc_fm_bench.configs.schema import BenchmarkConfig, PredictorSpec
from sc_fm_bench.data.harmonize import (
    COUNTS_LAYER,
    PERTURBATION_COL,
    RAW_PERTURBATION_COL,
    TOTAL_COUNTS_COL,
    load_dataset,
)
from sc_fm_bench.data.labels import CONTROL_LABEL, is_combo, label_genes
from sc_fm_bench.data.preprocess import (
    normalize_log1p,
    pseudobulk,
    select_hvgs,
    select_top_mean_genes,
)
from sc_fm_bench.logging import get_logger
from sc_fm_bench.metrics.ahlmann_eltze import ahlmann_eltze_metrics
from sc_fm_bench.metrics.celleval import real_de_table, run_cell_eval
from sc_fm_bench.metrics.de_recovery import de_recovery_at_matched_size, real_de_sets
from sc_fm_bench.metrics.perturbation import per_perturbation_metrics, top_k_de_genes
from sc_fm_bench.metrics.statistics import (
    DEFAULT_N_RESAMPLES,
    DEFAULT_RNG_SEED,
    gene_bootstrap_mean,
    paired_bootstrap,
    seed_range,
    stratified_bootstrap_mean,
)
from sc_fm_bench.metrics.systema import (
    centroid_accuracy,
    pearson_delta_reference,
    perturbed_centroid_reference,
)
from sc_fm_bench.models.cells import synthesize_cells
from sc_fm_bench.models.predictors import PREDICTORS, get_predictor
from sc_fm_bench.results.schema import ALL_SUBGROUP, BenchmarkResult, ComputeRecord
from sc_fm_bench.tasks.split_ahlmann_eltze import AE_COMPAT, ahlmann_eltze_split
from sc_fm_bench.tasks.split_gears import (
    EXCLUDED,
    GEARS_COMPAT,
    GearsCompat,
    PerturbationSplit,
    fit_seen_counts,
    simulation_split,
)

logger = get_logger(__name__)

SPLIT_COL = "split"
SUBGROUP_COL = "subgroup"
# Number of target genes with a single perturbation in the fit set (0/1/2).
FIT_SEEN_COL = "fit_seen"
# Per-perturbation label columns (not metrics) of the result parquet files.
LABEL_COLUMNS = (SUBGROUP_COL, FIT_SEEN_COL)
BY_SUBGROUP = "subgroup"
BY_FIT_SEEN = "fit_seen"
GROUPINGS = (BY_SUBGROUP, BY_FIT_SEEN)
PREPARED_H5AD = "prepared.h5ad"
SPLIT_JSON = "split.json"
HEADLINE_METRICS = (
    "pearson_delta",
    "pearson_delta_top20de",
    "de_overlap_at_k",
    "de_average_precision",
)
# Source combo separators: scPerturb "A_B", GEARS "A+B" / "A+ctrl" (the
# Ahlmann-Eltze notebook splits on the same pattern, "[+_]").
RAW_SEPARATOR_PATTERN = re.compile(r"[+_]")
RAW_CONTROL_TOKEN = "ctrl"
AE_SPLIT = "ahlmann_eltze_double"
# Config fields added after results were recorded: left out of the hash while
# at their defaults so that existing configs keep their hash.
HASH_OPTIONAL_DEFAULTS: dict[str, object] = {
    "gene_selection": "hvg",
    "ahlmann_eltze_metrics": False,
    "ahlmann_eltze_n_genes": 1000,
}
ALL_COMMON_SUBGROUP = "all_common"
CELL_EVAL_KEEP = frozenset({"results.csv", "agg_results.csv"})
RUN_ID_TIME_FORMAT = "%Y%m%dT%H%M%SZ"
CONFIG_HASH_LENGTH = 8
REAL_DE_CACHE = "cell_eval_real_de.csv"
DE_FDR = 0.05
# de_recovery_at_matched_size column -> per-perturbation metric name.
DE_RECOVERY_METRICS = {
    "n_real_de": "de_n_real",
    "overlap_at_k": "de_overlap_at_k",
    "average_precision": "de_average_precision",
}
CELL_EVAL_REPORT_METRICS = (
    "de_nsig_counts_real",
    "de_nsig_counts_pred",
    "overlap_at_N",
    "precision_at_N",
    "de_sig_genes_recall",
    "pr_auc",
    "pearson_edistance",
    "discrimination_score_l1",
)
# cell-eval metrics computed from the real cells only.
CELL_EVAL_REAL_ONLY = frozenset({"de_nsig_counts_real"})
CELL_EVAL_PRED_DE_PREFIXES = ("overlap_at_", "precision_at_", "de_")
CELL_EVAL_PRED_DE_METRICS = frozenset({"pr_auc", "roc_auc"})
NOT_COMPARABLE = "n/c"


@dataclass
class PreparedData:
    """Everything needed to fit and score predictors for one split.

    Parameters
    ----------
    dataset
        Dataset key.
    split_seed
        GEARS split seed.
    split
        Perturbation split in package labels.
    adata
        HVG-subset cells (``X`` log-normalised) with ``obs`` columns
        ``perturbation``, ``split`` and ``subgroup``.
    train_means
        Pseudobulks of the perturbations predictors are fitted on (GEARS train,
        plus val when ``fit_on="train_val"``; control excluded). Also the
        Systema perturbed-centroid reference.
    control_mean
        Mean of control cells.
    test_truth
        Pseudobulks of test perturbations.
    top_de
        Evaluation-only top-k DE genes per test perturbation.
    real_de
        Real DE genes (FDR < :data:`DE_FDR`) per test perturbation, filled
        lazily by :func:`real_de_genes`; ``None`` until computed.
    real_de_note
        Why ``real_de`` could not be computed, if it failed.
    split_type
        ``config.split.type`` the split was made with.
    """

    dataset: str
    split_seed: int
    split: PerturbationSplit
    adata: ad.AnnData
    train_means: pd.DataFrame
    control_mean: pd.Series
    test_truth: pd.DataFrame
    top_de: dict[str, list[str]]
    real_de: dict[str, list[str]] | None = None
    real_de_note: str | None = None
    split_type: str = "gears_simulation"

    @property
    def genes(self) -> list[str]:
        """Return the selected genes in column order."""
        return [str(gene) for gene in self.adata.var_names]

    @property
    def test_labels(self) -> list[str]:
        """Return the test perturbations (sorted)."""
        return list(self.split.test)


class ExternalCompute(BaseModel):
    """Compute sidecar supplied with external (foundation-model) predictions.

    ``cell_level_model`` must be set to ``False`` when the submitted cells
    were synthesised from a mean prediction rather than generated by the
    model. ``cpu_hours`` and ``package_versions`` describe the model's own
    environment and are copied to the result as given; so are
    ``training_seed`` (the RNG seed of training) and ``train_git_commit``
    (commit of this repository the model runner was run from). See
    ``docs/PREDICTION_CONTRACT.md``.
    """

    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    model_revision: str | None = None
    seed: int = 0
    training_seed: int | None = None
    train_git_commit: str | None = None
    gpu_hours: float | None = Field(default=None, ge=0)
    cpu_hours: float | None = Field(default=None, ge=0)
    n_parameters: int | None = Field(default=None, ge=0)
    finetune_budget: dict[str, float | int | str | None] = Field(default_factory=dict)
    cell_level_model: bool = True
    device: str | None = None
    fit_seconds: float | None = Field(default=None, ge=0)
    predict_seconds: float | None = Field(default=None, ge=0)
    peak_memory_mb: float | None = Field(default=None, ge=0)
    package_versions: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def split_seed_for(config: BenchmarkConfig, run_seed: int) -> int:
    """Return the GEARS split seed used for ``run_seed``.

    Parameters
    ----------
    config
        Benchmark configuration.
    run_seed
        Run seed.

    Returns
    -------
    int
        ``run_seed`` if ``split.vary_with_seed`` else ``split.seed``.
    """
    return run_seed if config.split.vary_with_seed else config.split.seed


def prepared_dir(config: BenchmarkConfig, split_seed: int) -> Path:
    """Return the cache directory of prepared data for one split.

    Parameters
    ----------
    config
        Benchmark configuration.
    split_seed
        GEARS split seed.

    Returns
    -------
    pathlib.Path
        Directory under ``config.prepared_dir``.
    """
    split = config.split
    if split.type == AE_SPLIT:
        name = f"{split.type}_seed{split_seed}"
    else:
        name = (
            f"{split.type}_seed{split_seed}_genes{split.train_gene_set_size}"
            f"_combo{split.combo_seen2_train_frac}"
        )
    if config.gene_selection == "hvg":
        name += f"_hvg{config.n_hvg}"
    else:
        name += f"_topmean{config.n_hvg}"
    if gears_compat_for(config) is not None:
        name += "_aecompat" if split.type == AE_SPLIT else "_gearscompat"
    return config.prepared_dir / config.dataset / name


def real_de_cache_path(config: BenchmarkConfig, split_seed: int) -> Path:
    """Return the cache file of the real-cell DE table for one split.

    The table depends only on the real control and test cells of the split
    and the selected genes, never on the predictor, so it lives with the
    prepared data instead of a run directory (where
    :func:`prune_cell_eval_dir` would delete it).

    Parameters
    ----------
    config
        Benchmark configuration.
    split_seed
        GEARS split seed.

    Returns
    -------
    pathlib.Path
        ``prepared_dir(config, split_seed) / REAL_DE_CACHE``.
    """
    return prepared_dir(config, split_seed) / REAL_DE_CACHE


def gears_compat_for(config: BenchmarkConfig) -> GearsCompat | None:
    """Return the GEARS label adjustments applied to ``config.dataset``.

    Parameters
    ----------
    config
        Benchmark configuration.

    Returns
    -------
    GearsCompat or None
        The dataset's :data:`GEARS_COMPAT` entry (or :data:`AE_COMPAT` entry
        for the Ahlmann-Eltze split) when ``split.gears_compat`` is true,
        else ``None``.
    """
    if not config.split.gears_compat:
        return None
    table = AE_COMPAT if config.split.type == AE_SPLIT else GEARS_COMPAT
    return table.get(config.dataset)


def config_hash(config: BenchmarkConfig) -> str:
    """Return a short, stable hash of the scientific configuration.

    Output and cache locations and the cell-eval artifact flag are ignored,
    so moving a run does not change its hash; fields in
    :data:`HASH_OPTIONAL_DEFAULTS` are ignored while at their default, so
    configs written before they existed keep their hash.

    Parameters
    ----------
    config
        Benchmark configuration.

    Returns
    -------
    str
        First characters of the SHA-256 of the canonical JSON dump.
    """
    payload = config.model_dump(
        mode="json",
        exclude={"output_dir", "prepared_dir", "keep_celleval_artifacts"},
    )
    for key, default in HASH_OPTIONAL_DEFAULTS.items():
        if payload.get(key) == default:
            payload.pop(key)
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:CONFIG_HASH_LENGTH]


def new_run_id(config: BenchmarkConfig, now: datetime | None = None) -> str:
    """Return a fresh run id ``<UTC timestamp>_<config hash>``.

    A numeric suffix is added if that directory already exists, so runs never
    overwrite each other.

    Parameters
    ----------
    config
        Benchmark configuration.
    now
        Timestamp to use (defaults to the current UTC time).

    Returns
    -------
    str
        Run id; results go to ``output_dir/<dataset>/<run id>/<predictor>/``.
    """
    stamp = (now or datetime.now(UTC)).strftime(RUN_ID_TIME_FORMAT)
    base = f"{stamp}_{config_hash(config)}"
    run_id, suffix = base, 1
    while (config.output_dir / config.dataset / run_id).exists():
        suffix += 1
        run_id = f"{base}-{suffix}"
    return run_id


def _orientation(obs: pd.DataFrame) -> dict[str, list[str]]:
    if RAW_PERTURBATION_COL not in obs:
        return {}
    pairs = obs[[PERTURBATION_COL, RAW_PERTURBATION_COL]].drop_duplicates()
    return {
        str(label): [
            gene
            for gene in RAW_SEPARATOR_PATTERN.split(str(raw))
            if gene and gene != RAW_CONTROL_TOKEN
        ]
        for label, raw in pairs.itertuples(index=False)
        if is_combo(str(label))
    }


def make_split(
    config: BenchmarkConfig, labels: Sequence[str], seed: int, obs: pd.DataFrame
) -> PerturbationSplit:
    """Split the perturbations of one dataset as ``config.split.type`` says.

    Parameters
    ----------
    config
        Benchmark configuration.
    labels
        Unique package labels.
    seed
        Split seed.
    obs
        Cell metadata (source combo orientation).

    Returns
    -------
    PerturbationSplit
        GEARS simulation split or Ahlmann-Eltze double-perturbation split.
    """
    if config.split.type == AE_SPLIT:
        return ahlmann_eltze_split(
            labels,
            seed=seed,
            orientation=_orientation(obs),
            compat=gears_compat_for(config),
        )
    return simulation_split(
        labels,
        seed=seed,
        train_gene_set_size=config.split.train_gene_set_size,
        combo_seen2_train_frac=config.split.combo_seen2_train_frac,
        orientation=_orientation(obs),
        compat=gears_compat_for(config),
    )


def _split_from_json(payload: Mapping[str, Any]) -> PerturbationSplit:
    return PerturbationSplit(
        train=list(payload["train"]),
        val=list(payload["val"]),
        test=list(payload["test"]),
        test_subgroup=dict(payload["test_subgroup"]),
        val_subgroup=dict(payload["val_subgroup"]),
        excluded=list(payload.get("excluded", [])),
    )


def _finish(
    adata: ad.AnnData, split: PerturbationSplit, config: BenchmarkConfig, seed: int
) -> PreparedData:
    labels = adata.obs[PERTURBATION_COL].astype(str).to_numpy()
    genes = [str(gene) for gene in adata.var_names]
    means = pseudobulk(adata.X, labels, genes)
    fit_labels = split.train + (split.val if config.fit_on == "train_val" else [])
    train = sorted(label for label in fit_labels if label != CONTROL_LABEL)
    eval_mask = np.isin(labels, [CONTROL_LABEL, *split.test])
    top_de = top_k_de_genes(
        adata.X[eval_mask],
        labels[eval_mask],
        genes,
        control_label=CONTROL_LABEL,
        k=config.n_top_de,
    )
    return PreparedData(
        dataset=config.dataset,
        split_seed=seed,
        split=split,
        adata=adata,
        train_means=means.loc[train],
        control_mean=pd.Series(
            means.loc[CONTROL_LABEL].to_numpy(dtype=float),
            index=pd.Index(genes),
            name="control_mean",
        ),
        test_truth=means.loc[split.test],
        top_de=top_de,
        split_type=config.split.type,
    )


def load_raw(config: BenchmarkConfig) -> ad.AnnData:
    """Load the harmonised dataset with raw counts in ``.X``.

    Only the selected genes are ever log-normalised (see :func:`prepare`),
    which keeps peak memory near the size of the raw count matrix.

    Parameters
    ----------
    config
        Benchmark configuration.

    Returns
    -------
    anndata.AnnData
        Output of ``load_dataset(config.dataset, normalize=False)``.
    """
    return load_dataset(config.dataset, normalize=False)


def prepare(
    config: BenchmarkConfig,
    split_seed: int | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
    raw: ad.AnnData | None = None,
) -> PreparedData:
    """Load, harmonise, split, select genes and pseudobulk one dataset.

    Parameters
    ----------
    config
        Benchmark configuration.
    split_seed
        GEARS split seed; defaults to ``config.split.seed``.
    use_cache
        Re-use ``prepared.h5ad``/``split.json`` from :func:`prepared_dir`.
    write_cache
        Write those files after preparing (they are the hand-off to external
        model environments).
    raw
        Dataset from :func:`load_raw`, to share one load across split seeds;
        loaded here when omitted. Only its ``obs`` split columns are modified.

    Returns
    -------
    PreparedData
        Prepared split.
    """
    seed = config.split.seed if split_seed is None else split_seed
    directory = prepared_dir(config, seed)
    if use_cache and (directory / PREPARED_H5AD).is_file():
        logger.info("Loading prepared data from %s", directory)
        payload = json.loads((directory / SPLIT_JSON).read_text(encoding="utf-8"))
        cached = ad.read_h5ad(directory / PREPARED_H5AD)
        return _finish(cached, _split_from_json(payload), config, seed)
    full = load_raw(config) if raw is None else raw
    labels = full.obs[PERTURBATION_COL].astype(str)
    split = make_split(config, labels.unique().tolist(), seed, full.obs)
    if split.excluded:
        logger.info(
            "Excluding %d perturbations absent from the reference data: %s",
            len(split.excluded),
            split.excluded,
        )
    assignment = split.assignment()
    subgroups = {**split.val_subgroup, **split.test_subgroup}
    full.obs[SPLIT_COL] = labels.map(assignment).astype(str).to_numpy()
    full.obs[SUBGROUP_COL] = labels.map(subgroups).fillna("").astype(str).to_numpy()
    train_mask = (full.obs[SPLIT_COL] == "train").to_numpy()
    keep_cells = (full.obs[SPLIT_COL] != EXCLUDED).to_numpy()
    targets = {
        gene
        for label in labels.unique()
        if label not in split.excluded
        for gene in label_genes(label)
    }
    # Pass a row mask instead of slicing and normalise on the fly: neither a
    # row-subset copy nor a log-normalised copy of all genes is created.
    # Datasets distributed log-normalised (no counts) are used as they are.
    x_is_counts = bool(full.uns.get("x_is_counts", True))
    totals = (
        full.obs[TOTAL_COUNTS_COL].to_numpy(dtype=np.float64) if x_is_counts else None
    )
    if config.gene_selection == "top_control_mean":
        selector = select_top_mean_genes
        select_mask = (labels == CONTROL_LABEL).to_numpy()
    else:
        selector = select_hvgs
        select_mask = train_mask
    genes = selector(
        full.X,
        full.var_names.tolist(),
        config.n_hvg,
        sorted(targets),
        row_mask=select_mask,
        counts_totals=totals,
    )
    cells = np.flatnonzero(keep_cells)
    gene_index = full.var_names.get_indexer(genes)
    subset = sp.csr_matrix(full.X[:, gene_index], dtype=np.float32)[cells]
    obs = full.obs.iloc[cells].copy()
    var = full.var.iloc[gene_index].copy()
    del full, raw
    if totals is not None:
        adata = ad.AnnData(
            X=normalize_log1p(subset, totals=totals[cells]),
            obs=obs,
            var=var,
            layers={COUNTS_LAYER: subset},
        )
    else:
        adata = ad.AnnData(X=subset, obs=obs, var=var)
    adata.uns["dataset"] = config.dataset
    adata.uns["split_seed"] = seed
    prepared = _finish(adata, split, config, seed)
    if write_cache:
        write_prepared(prepared, directory)
    return prepared


def write_prepared(prepared: PreparedData, directory: Path) -> None:
    """Write prepared cells and split definition for external models.

    Parameters
    ----------
    prepared
        Prepared split.
    directory
        Output directory (created if missing).
    """
    directory.mkdir(parents=True, exist_ok=True)
    source = prepared.adata
    obs = source.obs.copy()
    for column in obs.columns:
        if obs[column].dtype == object:
            obs[column] = obs[column].astype(str)
    # Shallow wrapper: matrices are written as they are, not copied.
    adata = ad.AnnData(
        X=source.X,
        obs=obs,
        var=source.var.copy(),
        layers=dict(source.layers),
        uns=dict(source.uns),
    )
    adata.write_h5ad(directory / PREPARED_H5AD, compression="gzip")
    payload = {
        "dataset": prepared.dataset,
        "split_type": prepared.split_type,
        "split_seed": prepared.split_seed,
        "train": prepared.split.train,
        "val": prepared.split.val,
        "test": prepared.split.test,
        "test_subgroup": prepared.split.test_subgroup,
        "val_subgroup": prepared.split.val_subgroup,
        "excluded": prepared.split.excluded,
        "genes": prepared.genes,
        "top_de": prepared.top_de,
    }
    (directory / SPLIT_JSON).write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    logger.info("Wrote prepared data to %s", directory)


def export_split(config: BenchmarkConfig, seed: int, out: Path) -> Path:
    """Write the prepared cells and split of one run seed to ``out``.

    The hand-off for external models that need a single split: the split seed
    follows :func:`split_seed_for`, the data are prepared (or loaded from
    :func:`prepared_dir`) exactly as for the baselines, and
    ``prepared.h5ad`` plus ``split.json`` are copied to ``out``.

    Parameters
    ----------
    config
        Benchmark configuration.
    seed
        Run seed.
    out
        Output directory (created if missing).

    Returns
    -------
    pathlib.Path
        ``out``.
    """
    split_seed = split_seed_for(config, seed)
    source = prepared_dir(config, split_seed)
    if not (source / PREPARED_H5AD).is_file():
        prepare(config, split_seed, use_cache=False, write_cache=True)
    out.mkdir(parents=True, exist_ok=True)
    if source.resolve() != out.resolve():
        for name in (PREPARED_H5AD, SPLIT_JSON):
            shutil.copyfile(source / name, out / name)
    logger.info("Exported split seed %d (run seed %d) to %s", split_seed, seed, out)
    return out


def score_predictions(
    prepared: PreparedData,
    pred_means: pd.DataFrame,
    real_de: Mapping[str, Sequence[str]] | None = None,
    ae_n_genes: int | None = None,
) -> pd.DataFrame:
    """Compute per-perturbation metrics for predicted test pseudobulks.

    Parameters
    ----------
    prepared
        Prepared split.
    pred_means
        Predicted means (test perturbations x genes).
    real_de
        Real DE genes per test perturbation (:func:`real_de_genes`); when
        given, DE recovery at matched size is added.
    ae_n_genes
        When given, the Ahlmann-Eltze et al. ``ae_l2`` and
        ``ae_pearson_delta`` on the ``ae_n_genes`` most expressed control
        genes are added (:func:`ahlmann_eltze_metrics`).

    Returns
    -------
    pandas.DataFrame
        One row per test perturbation with ``subgroup`` (the split's label,
        e.g. GEARS' ``combo_seen2``), ``fit_seen`` (how many of its target
        genes have a single perturbation among the perturbations predictors
        are fitted on, see
        :func:`~sc_fm_bench.tasks.split_gears.fit_seen_counts`) and metric
        columns: control-referenced delta metrics, Systema perturbed-centroid Pearson
        deltas, centroid accuracy and, with ``real_de``, ``de_n_real``,
        ``de_overlap_at_k`` and ``de_average_precision``.
    """
    pred = pred_means.loc[prepared.test_labels, prepared.genes]
    truth = prepared.test_truth.loc[prepared.test_labels, prepared.genes]
    delta = per_perturbation_metrics(
        pred, truth, prepared.control_mean, prepared.top_de
    )
    reference = perturbed_centroid_reference(prepared.train_means)
    systema = pearson_delta_reference(pred, truth, reference, prepared.top_de)
    accuracy = centroid_accuracy(pred, truth)
    parts = [delta, systema, accuracy.rename("centroid_accuracy")]
    if real_de is not None:
        recovery = de_recovery_at_matched_size(pred, prepared.control_mean, real_de)
        parts.append(recovery.rename(columns=DE_RECOVERY_METRICS))
    if ae_n_genes is not None:
        parts.append(
            ahlmann_eltze_metrics(pred, truth, prepared.control_mean, ae_n_genes)
        )
    frame = pd.concat(parts, axis=1)
    frame.insert(
        0, SUBGROUP_COL, [prepared.split.test_subgroup[p] for p in frame.index]
    )
    seen = fit_seen_counts(prepared.split, [str(x) for x in prepared.train_means.index])
    frame.insert(1, FIT_SEEN_COL, [seen[p] for p in frame.index])
    return frame


def aggregate_by_subgroup(
    frame: pd.DataFrame,
) -> tuple[
    dict[str, dict[str, float | None]], dict[str, int], dict[str, dict[str, int]]
]:
    """Average per-perturbation metrics overall and per subgroup.

    NaN values are skipped by the mean; a metric that is NaN for every
    perturbation of a group is reported as ``None``. Because skipping changes
    the averaged set, the number of defined values is returned as well.

    Parameters
    ----------
    frame
        Output of :func:`score_predictions`.

    Returns
    -------
    tuple
        ``(metrics, counts, n_defined)``: ``metrics[subgroup][metric]``,
        number of perturbations per subgroup, and number of non-NaN values
        per subgroup and metric.
    """
    numeric = frame.drop(columns=list(LABEL_COLUMNS), errors="ignore")
    groups: dict[str, pd.DataFrame] = {ALL_SUBGROUP: numeric}
    for name, block in numeric.groupby(frame[SUBGROUP_COL]):
        groups[str(name)] = block
    metrics: dict[str, dict[str, float | None]] = {}
    counts: dict[str, int] = {}
    n_defined: dict[str, dict[str, int]] = {}
    for name, block in groups.items():
        n_defined[name] = {str(k): int(v) for k, v in block.notna().sum().items()}
        means = block.mean(axis=0, skipna=True)
        metrics[name] = {
            str(key): (float(value) if np.isfinite(value) else None)
            for key, value in means.items()
        }
        counts[name] = len(block)
    return metrics, counts, n_defined


def _cell_eval_summary(agg: pd.DataFrame) -> dict[str, float | None]:
    frame = agg
    if "statistic" in frame.columns:
        frame = frame.set_index("statistic")
        if "mean" not in frame.index:
            return {}
        row = frame.loc["mean"]
    elif len(frame) == 1:
        row = frame.iloc[0]
    else:
        return {}
    summary: dict[str, float | None] = {}
    for key, value in row.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        summary[str(key)] = number if np.isfinite(number) else None
    return summary


def _real_eval_cells(prepared: PreparedData) -> ad.AnnData:
    labels = prepared.adata.obs[PERTURBATION_COL].astype(str)
    mask = labels.isin([CONTROL_LABEL, *prepared.test_labels]).to_numpy()
    real = prepared.adata[mask]
    return ad.AnnData(
        X=sp.csr_matrix(real.X, dtype=np.float32),
        obs=pd.DataFrame(
            {PERTURBATION_COL: labels[mask].to_numpy()}, index=real.obs_names
        ),
        var=pd.DataFrame(index=real.var_names),
    )


def _control_cells(prepared: PreparedData) -> sp.csr_matrix:
    labels = prepared.adata.obs[PERTURBATION_COL].astype(str).to_numpy()
    return sp.csr_matrix(prepared.adata.X[labels == CONTROL_LABEL])


def prune_cell_eval_dir(outdir: Path, keep: frozenset[str] = CELL_EVAL_KEEP) -> int:
    """Delete cell-eval outputs the report does not need.

    cell-eval writes per-perturbation (``results.csv``) and aggregated
    (``agg_results.csv``) tables plus full differential-expression tables
    (``pred_de.csv``, ``real_de.csv``, tens of MB per run). Only ``keep`` is
    retained.

    Parameters
    ----------
    outdir
        cell-eval output directory.
    keep
        File names to keep.

    Returns
    -------
    int
        Number of bytes freed.
    """
    freed = 0
    if not outdir.is_dir():
        return freed
    for path in outdir.iterdir():
        if path.is_file() and path.name not in keep:
            freed += path.stat().st_size
            path.unlink()
    logger.info("Pruned %.1f MB of cell-eval artifacts in %s", freed / 1e6, outdir)
    return freed


def real_de_genes(
    prepared: PreparedData, config: BenchmarkConfig
) -> tuple[dict[str, list[str]] | None, list[str]]:
    """Return the real DE genes per test perturbation, computing them once.

    The real-cell DE table (control plus test cells, pdex as in cell-eval) is
    read from or written to :func:`real_de_cache_path`, thresholded at FDR <
    :data:`DE_FDR` and memoised on ``prepared``. Failures (e.g. pdex missing)
    are returned as notes instead of raised.

    Parameters
    ----------
    prepared
        Prepared split.
    config
        Benchmark configuration.

    Returns
    -------
    tuple
        ``(real_de, notes)``; ``real_de`` is ``None`` when DE recovery is
        disabled or failed.
    """
    if not config.run_de_recovery:
        return None, []
    if prepared.real_de is None and prepared.real_de_note is None:
        try:
            table = real_de_table(
                _real_eval_cells(prepared),
                cache=real_de_cache_path(config, prepared.split_seed),
                pert_col=PERTURBATION_COL,
                control_label=CONTROL_LABEL,
                num_threads=config.cell_eval_threads,
            )
            prepared.real_de = real_de_sets(table, fdr=DE_FDR)
        except Exception as error:
            logger.exception("Real DE for DE recovery failed")
            prepared.real_de_note = (
                f"DE recovery failed: {type(error).__name__}: {error}"
            )
    if prepared.real_de_note is not None:
        return None, [prepared.real_de_note]
    return prepared.real_de, []


def _cell_eval(
    adata_pred: ad.AnnData,
    prepared: PreparedData,
    outdir: Path,
    config: BenchmarkConfig,
) -> tuple[dict[str, float | None], list[str]]:
    try:
        _, agg = run_cell_eval(
            adata_pred,
            _real_eval_cells(prepared),
            outdir,
            pert_col=PERTURBATION_COL,
            control_label=CONTROL_LABEL,
            num_threads=config.cell_eval_threads,
            real_de_cache=real_de_cache_path(config, prepared.split_seed),
            densify=True,
        )
    except Exception as error:
        logger.exception("cell-eval failed")
        return {}, [f"cell-eval failed: {type(error).__name__}: {error}"]
    finally:
        if not config.keep_celleval_artifacts:
            prune_cell_eval_dir(outdir)
    return _cell_eval_summary(agg), []


def _ae_n_genes(config: BenchmarkConfig) -> int | None:
    if not config.ahlmann_eltze_metrics:
        return None
    return config.ahlmann_eltze_n_genes


def _predictor_kwargs(spec: PredictorSpec, seed: int) -> dict[str, Any]:
    kwargs = dict(spec.kwargs)
    predictor_cls = PREDICTORS.get(spec.name)
    if predictor_cls is not None:
        parameters = inspect.signature(predictor_cls.__init__).parameters
        for name in ("seed", "random_state"):
            if name in parameters and name not in kwargs:
                kwargs[name] = seed
    return kwargs


def _run_dir(config: BenchmarkConfig, run_id: str, predictor: str) -> Path:
    return config.output_dir / config.dataset / run_id / predictor


def _write_result(
    result: BenchmarkResult, frame: pd.DataFrame, directory: Path
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"seed{result.seed}_split{result.split_seed}"
    parquet = directory / f"{stem}_per_perturbation.parquet"
    frame.to_parquet(parquet)
    result.per_perturbation_path = str(parquet)
    path = directory / f"{stem}.json"
    path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s", path)
    return path


def run_predictor(
    config: BenchmarkConfig,
    prepared: PreparedData,
    spec: PredictorSpec,
    seed: int,
    config_path: str | None = None,
    run_id: str | None = None,
    prepare_cpu_seconds: float | None = None,
) -> BenchmarkResult:
    """Fit, predict and score one in-package predictor for one seed.

    Parameters
    ----------
    config
        Benchmark configuration.
    prepared
        Prepared split.
    spec
        Predictor name and keyword arguments.
    seed
        Run seed (synthetic cells, stochastic predictors).
    config_path
        Path recorded in the result for provenance.
    run_id
        Run id (see :func:`new_run_id`); a new one is created when omitted.
    prepare_cpu_seconds
        Process CPU time spent preparing ``prepared``, recorded as is.

    Returns
    -------
    BenchmarkResult
        Result, also written to
        ``output_dir/<dataset>/<run_id>/<predictor>/``.
    """
    run_id = run_id or new_run_id(config)
    np.random.seed(seed)
    predictor = get_predictor(spec.name, **_predictor_kwargs(spec, seed))
    with timed() as fit_time:
        predictor.fit(prepared.train_means, prepared.control_mean)
    with timed() as predict_time:
        pred = predictor.predict(prepared.test_labels)
    real_de, notes = real_de_genes(prepared, config)
    frame = score_predictions(prepared, pred, real_de, _ae_n_genes(config))
    metrics, counts, n_defined = aggregate_by_subgroup(frame)
    directory = _run_dir(config, run_id, spec.name)
    cell_eval: dict[str, float | None] = {}
    if config.run_cell_eval:
        rng = np.random.default_rng(seed)
        cells = synthesize_cells(
            pred,
            _control_cells(prepared),
            prepared.control_mean,
            config.n_cells_per_perturbation,
            rng,
        )
        outdir = directory / f"seed{seed}_split{prepared.split_seed}_cell_eval"
        cell_eval, failures = _cell_eval(cells, prepared, outdir, config)
        notes.extend(failures)
    env = environment_info()
    compute = ComputeRecord(
        fit_seconds=fit_time.seconds,
        predict_seconds=predict_time.seconds,
        peak_rss_mb=peak_rss_mb(),
        device=detect_device(),
        gpu_hours=0.0,
        cpu_hours=(fit_time.cpu_seconds + predict_time.cpu_seconds) / SECONDS_PER_HOUR,
        fit_cpu_seconds=fit_time.cpu_seconds,
        predict_cpu_seconds=predict_time.cpu_seconds,
        prepare_cpu_seconds=prepare_cpu_seconds,
        n_parameters=None,
        python_version=str(env["python_version"]),
        platform=str(env["platform"]),
        git_commit=env["git_commit"],
        package_versions=package_versions(),
    )
    result = BenchmarkResult(
        dataset=config.dataset,
        predictor=spec.name,
        source="baseline",
        cell_level_model=predictor.cell_level,
        run_id=run_id,
        config_hash=config_hash(config),
        fit_on=config.fit_on,
        seed=seed,
        split_seed=prepared.split_seed,
        split_type=config.split.type,
        n_genes=len(prepared.genes),
        config_path=config_path,
        metrics=metrics,
        n_perturbations=counts,
        n_defined=n_defined,
        cell_eval=cell_eval,
        compute=compute,
        notes=notes,
    )
    _write_result(result, frame, directory)
    return result


def run_benchmark(
    config: BenchmarkConfig, config_path: str | None = None
) -> list[BenchmarkResult]:
    """Run every configured predictor for every seed.

    Parameters
    ----------
    config
        Benchmark configuration.
    config_path
        Path recorded in results.

    Returns
    -------
    list[BenchmarkResult]
        One result per (seed, predictor), all under one new run id.
    """
    start = time.perf_counter()
    run_id = new_run_id(config)
    logger.info("Run id %s", run_id)
    by_split: dict[int, list[int]] = {}
    for seed in config.seeds:
        by_split.setdefault(split_seed_for(config, seed), []).append(seed)
    results: list[BenchmarkResult] = []
    for split_seed, seeds in by_split.items():
        # One split in memory at a time.
        with timed() as prepare_time:
            prepared = prepare(config, split_seed)
        for seed in seeds:
            for spec in config.predictors:
                logger.info(
                    "Running %s (seed %d, split %d)", spec.name, seed, split_seed
                )
                results.append(
                    run_predictor(
                        config,
                        prepared,
                        spec,
                        seed,
                        config_path,
                        run_id,
                        prepare_cpu_seconds=prepare_time.cpu_seconds,
                    )
                )
        del prepared
    logger.info("Benchmark finished in %.1f s", time.perf_counter() - start)
    return results


def pseudobulk_predictions(
    adata_pred: ad.AnnData, prepared: PreparedData
) -> pd.DataFrame:
    """Validate a prediction AnnData and average it per test perturbation.

    Parameters
    ----------
    adata_pred
        Cell-level predictions (see ``docs/PREDICTION_CONTRACT.md``).
    prepared
        Prepared split.

    Returns
    -------
    pandas.DataFrame
        Predicted means for every test perturbation, columns in prepared gene
        order.

    Raises
    ------
    ValueError
        On missing ``obs["perturbation"]``, missing genes or missing test
        perturbations.
    """
    if PERTURBATION_COL not in adata_pred.obs:
        raise ValueError(f"Predictions need obs[{PERTURBATION_COL!r}]")
    missing_genes = set(prepared.genes) - set(map(str, adata_pred.var_names))
    if missing_genes:
        raise ValueError(f"Predictions miss {len(missing_genes)} prepared genes")
    labels = adata_pred.obs[PERTURBATION_COL].astype(str)
    missing = sorted(set(prepared.test_labels) - set(labels))
    if missing:
        raise ValueError(
            f"Predictions miss {len(missing)} test perturbations, e.g. {missing[:5]}"
        )
    extra = sorted(set(labels) - set(prepared.test_labels) - {CONTROL_LABEL})
    if extra:
        logger.info("Ignoring %d non-test perturbations in predictions", len(extra))
    aligned = adata_pred[:, prepared.genes]
    mask = labels.isin(prepared.test_labels).to_numpy()
    means = pseudobulk(aligned.X[mask], labels[mask].to_numpy(), prepared.genes)
    return means.loc[prepared.test_labels]


def _external_eval_cells(
    adata_pred: ad.AnnData, prepared: PreparedData, n_control: int, seed: int
) -> ad.AnnData:
    labels = adata_pred.obs[PERTURBATION_COL].astype(str)
    keep = labels.isin([CONTROL_LABEL, *prepared.test_labels]).to_numpy()
    matrix = sp.csr_matrix(adata_pred[:, prepared.genes].X[keep], dtype=np.float32)
    kept_labels = labels[keep].to_numpy()
    if CONTROL_LABEL not in set(kept_labels):
        control = _control_cells(prepared)
        rows = np.random.default_rng(seed).integers(0, control.shape[0], n_control)
        matrix = sp.vstack([control[rows], matrix], format="csr")
        kept_labels = np.concatenate([[CONTROL_LABEL] * n_control, kept_labels])
    return ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(
            {PERTURBATION_COL: kept_labels},
            index=pd.Index([f"pred_{i}" for i in range(len(kept_labels))]),
        ),
        var=pd.DataFrame(index=pd.Index(prepared.genes)),
    )


def load_predicted_means(path: Path, prepared: PreparedData) -> pd.DataFrame:
    """Read and validate predicted means of a mean-only external model.

    Parameters
    ----------
    path
        Parquet file, index = perturbation labels, columns = genes.
    prepared
        Prepared split.

    Returns
    -------
    pandas.DataFrame
        Means for every test perturbation, columns in prepared gene order.

    Raises
    ------
    ValueError
        On missing genes or test perturbations, or non-finite values.
    """
    means = pd.read_parquet(path)
    means.index = means.index.astype(str)
    means.columns = means.columns.astype(str)
    missing_genes = set(prepared.genes) - set(means.columns)
    if missing_genes:
        raise ValueError(f"Predicted means miss {len(missing_genes)} prepared genes")
    missing = sorted(set(prepared.test_labels) - set(means.index))
    if missing:
        raise ValueError(
            f"Predicted means miss {len(missing)} test perturbations, "
            f"e.g. {missing[:5]}"
        )
    aligned = means.loc[prepared.test_labels, prepared.genes].astype(float)
    if not np.isfinite(aligned.to_numpy()).all():
        raise ValueError("Predicted means contain non-finite values")
    return aligned


def evaluate_external(
    config: BenchmarkConfig,
    predictions: Path,
    compute_path: Path,
    name: str,
    config_path: str | None = None,
    means: Path | None = None,
) -> BenchmarkResult:
    """Score external cell-level predictions with the same metrics.

    Pseudobulk metrics (delta, Systema, DE recovery) are computed on the
    per-perturbation mean of the predicted cells, or, when ``means`` is
    given, on those predicted means: a mean-only model is then scored on its
    means exactly like the in-package baselines, and its cells (synthesised
    from the means) are used for cell-eval only. Synthesis clips cells at
    zero, which shifts the cell mean of lowly expressed genes away from the
    predicted mean, so scoring the cells would penalise a mean-only model
    relative to the baselines.

    Parameters
    ----------
    config
        Benchmark configuration (dataset, split, genes).
    predictions
        Prediction ``.h5ad`` following ``docs/PREDICTION_CONTRACT.md``.
    compute_path
        Compute sidecar JSON (:class:`ExternalCompute`).
    name
        Model name used in the results directory.
    config_path
        Path recorded in the result.
    means
        Optional parquet of predicted means (see :func:`load_predicted_means`);
        only allowed with ``cell_level_model: false`` in the sidecar.

    Returns
    -------
    BenchmarkResult
        Result, also written to ``output_dir/<dataset>/<run_id>/<name>/``.
    """
    sidecar = ExternalCompute.model_validate_json(
        compute_path.read_text(encoding="utf-8")
    )
    split_seed = split_seed_for(config, sidecar.seed)
    prepared = prepare(config, split_seed)
    adata_pred = ad.read_h5ad(predictions)
    pred = pseudobulk_predictions(adata_pred, prepared)
    if means is not None:
        if sidecar.cell_level_model:
            raise ValueError("Predicted means need cell_level_model: false")
        pred = load_predicted_means(means, prepared)
    real_de, de_notes = real_de_genes(prepared, config)
    frame = score_predictions(prepared, pred, real_de, _ae_n_genes(config))
    metrics, counts, n_defined = aggregate_by_subgroup(frame)
    run_id = new_run_id(config)
    directory = _run_dir(config, run_id, name)
    notes = [*sidecar.notes, *de_notes]
    cell_eval: dict[str, float | None] = {}
    if config.run_cell_eval:
        cells = _external_eval_cells(
            adata_pred, prepared, config.n_cells_per_perturbation, sidecar.seed
        )
        outdir = directory / f"seed{sidecar.seed}_split{split_seed}_cell_eval"
        cell_eval, failures = _cell_eval(cells, prepared, outdir, config)
        notes.extend(failures)
    env = environment_info()
    compute = ComputeRecord(
        fit_seconds=sidecar.fit_seconds,
        predict_seconds=sidecar.predict_seconds,
        peak_rss_mb=sidecar.peak_memory_mb,
        device=sidecar.device or "unknown",
        gpu_hours=sidecar.gpu_hours,
        cpu_hours=sidecar.cpu_hours,
        n_parameters=sidecar.n_parameters,
        finetune_budget=sidecar.finetune_budget,
        python_version=str(env["python_version"]),
        platform=str(env["platform"]),
        git_commit=env["git_commit"],
        package_versions=package_versions(),
        model_package_versions=sidecar.package_versions,
        extra={
            "model": sidecar.model,
            "model_revision": sidecar.model_revision,
            "training_seed": sidecar.training_seed,
            "train_git_commit": sidecar.train_git_commit,
            "predictions_file": predictions.name,
            "scored_on": "predicted_means" if means is not None else "cell_pseudobulk",
        },
    )
    result = BenchmarkResult(
        dataset=config.dataset,
        predictor=name,
        source="external",
        cell_level_model=sidecar.cell_level_model,
        run_id=run_id,
        config_hash=config_hash(config),
        fit_on=config.fit_on,
        seed=sidecar.seed,
        split_seed=split_seed,
        split_type=config.split.type,
        n_genes=len(prepared.genes),
        config_path=config_path,
        metrics=metrics,
        n_perturbations=counts,
        n_defined=n_defined,
        cell_eval=cell_eval,
        compute=compute,
        notes=notes,
    )
    _write_result(result, frame, directory)
    return result


def load_results(results_dir: Path) -> list[BenchmarkResult]:
    """Load every valid result JSON below ``results_dir``.

    Parameters
    ----------
    results_dir
        Directory searched recursively.

    Returns
    -------
    list[BenchmarkResult]
        Parsed results; files that are not result artifacts are skipped.
    """
    results: list[BenchmarkResult] = []
    for path in sorted(results_dir.rglob("*.json")):
        try:
            result = BenchmarkResult.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except ValueError:
            logger.debug("Skipping non-result JSON %s", path)
            continue
        if result.per_perturbation_path:
            # The parquet always sits next to its JSON; re-anchor the path so
            # moved or copied result trees still resolve.
            local = path.parent / Path(result.per_perturbation_path).name
            result.per_perturbation_path = str(local)
        results.append(result)
    return results


UNKNOWN_FIT_ON = "unknown"
ResultKey = tuple[str, str, str, str, str, str, int, int]


def fit_on_of(result: BenchmarkResult) -> str:
    """Return the fit set of a result (``"unknown"`` for old artifacts).

    Parameters
    ----------
    result
        Result artifact.

    Returns
    -------
    str
        ``result.fit_on`` or :data:`UNKNOWN_FIT_ON`.
    """
    return result.fit_on or UNKNOWN_FIT_ON


def _result_key(result: BenchmarkResult) -> ResultKey:
    return (
        result.dataset,
        result.predictor,
        result.source,
        result.split_type,
        fit_on_of(result),
        result.config_hash or "",
        result.seed,
        result.split_seed,
    )


def latest_results(results: Sequence[BenchmarkResult]) -> list[BenchmarkResult]:
    """Keep only the newest run of each configuration, predictor, seed and split.

    Re-running a configuration writes a new run directory instead of
    overwriting; this keeps repeated runs from being counted as extra seeds.
    The key includes the split type, the fit set (``fit_on``) and the config
    hash, so runs of different configurations are never treated as
    repetitions of each other (see :func:`select_results`).

    Parameters
    ----------
    results
        Result artifacts, possibly from several runs.

    Returns
    -------
    list[BenchmarkResult]
        One result per key, the one with the largest ``run_id`` (timestamps
        sort chronologically; results without a run id count as oldest).
    """
    best: dict[ResultKey, BenchmarkResult] = {}
    for result in results:
        key = _result_key(result)
        current = best.get(key)
        if current is None or (result.run_id or "") >= (current.run_id or ""):
            best[key] = result
    dropped = len(results) - len(best)
    if dropped:
        logger.warning("Ignoring %d results superseded by newer runs", dropped)
    return list(best.values())


class MixedResultsError(ValueError):
    """Results from incompatible settings were passed to one report."""


def select_results(
    results: Sequence[BenchmarkResult], allow_mixed: bool = False
) -> list[BenchmarkResult]:
    """Reduce results to one per (setting, predictor, seed, split), or refuse.

    A setting is a (split type, fit set) pair. Results of different settings
    are not comparable (different test sets, or baselines fitted on different
    perturbations), and the same predictor found in several configurations
    of one setting would be counted as extra seeds. Both are errors unless
    ``allow_mixed`` is set; then settings are kept apart in every table
    (rows are grouped by split type and fit set) and, for a predictor found
    in several configurations of one setting, the newest run is kept.

    Parameters
    ----------
    results
        Result artifacts, possibly from several runs.
    allow_mixed
        Accept several settings and duplicated configurations.

    Returns
    -------
    list[BenchmarkResult]
        Newest result per (dataset, setting, predictor, source, seed, split).

    Raises
    ------
    MixedResultsError
        If the results mix settings or configurations and ``allow_mixed`` is
        false.
    """
    latest = latest_results(results)
    settings = sorted({(r.split_type, fit_on_of(r)) for r in latest})
    if len(settings) > 1 and not allow_mixed:
        listed = ", ".join(f"split {s} fit_on {f}" for s, f in settings)
        raise MixedResultsError(
            f"Results mix {len(settings)} settings ({listed}); pass the run "
            "directories of one setting, or --allow-mixed to report them as "
            "separate tables."
        )
    groups: dict[tuple[Any, ...], list[BenchmarkResult]] = {}
    for result in latest:
        key = (
            result.dataset,
            result.split_type,
            fit_on_of(result),
            result.predictor,
            result.source,
            result.seed,
            result.split_seed,
        )
        groups.setdefault(key, []).append(result)
    duplicated = {key: group for key, group in groups.items() if len(group) > 1}
    if duplicated and not allow_mixed:
        names = sorted({str(key[3]) for key in duplicated})
        hashes = sorted(
            {r.config_hash or "none" for g in duplicated.values() for r in g}
        )
        raise MixedResultsError(
            f"Predictors {names} were found in several configurations (config "
            f"hashes {hashes}); pass only the run directories to report, or "
            "--allow-mixed to keep the newest run of each."
        )
    out: list[BenchmarkResult] = []
    for group in groups.values():
        newest = max(group, key=lambda r: r.run_id or "")
        if len(group) > 1:
            logger.warning(
                "%s seed %d: keeping run %s of %d configurations",
                newest.predictor,
                newest.seed,
                newest.run_id,
                len(group),
            )
        out.append(newest)
    return out


def _split_group(result: BenchmarkResult) -> tuple[str, str, str, int]:
    """Key of the results that share one test set (``all_common`` is per key)."""
    return (result.dataset, result.split_type, fit_on_of(result), result.split_seed)


def _common_labels(
    present: Sequence[int], frames: Mapping[int, pd.DataFrame]
) -> tuple[set[str], dict[int, dict[str, set[str]]], dict[str, list[str]]]:
    """Shared perturbations, defined sets and ``all_common`` labels per metric.

    Returns ``(shared, defined, common)``: perturbations scored by every
    result, per result and metric the defined perturbations among them, and
    per metric the perturbations defined for every result that has at least
    one defined value.
    """
    shared = set.intersection(*(set(frames[i].index) for i in present))
    columns = sorted(
        {c for i in present for c in frames[i].columns if c not in LABEL_COLUMNS}
    )
    defined = {
        i: {
            c: set(frames[i].index[frames[i][c].notna()]) & shared
            for c in columns
            if c in frames[i]
        }
        for i in present
    }
    common: dict[str, list[str]] = {}
    for column in columns:
        sets = [defined[i][column] for i in present if defined[i].get(column)]
        common[column] = sorted(set.intersection(*sets)) if sets else []
    return shared, defined, common


def _common_block(
    indices: Sequence[int],
    frames: Mapping[int, pd.DataFrame],
    results: list[BenchmarkResult],
) -> None:
    present = [i for i in indices if i in frames]
    if not present:
        return
    shared, defined, common = _common_labels(present, frames)
    for i in present:
        metrics: dict[str, float | None] = {}
        n_defined: dict[str, int] = {}
        for column in common:
            labels = common[column] if defined[i].get(column) else []
            n_defined[column] = len(labels)
            value = frames[i].loc[labels, column].mean() if labels else np.nan
            metrics[column] = float(value) if np.isfinite(value) else None
        result = results[i]
        results[i] = result.model_copy(
            update={
                "metrics": {**result.metrics, ALL_COMMON_SUBGROUP: metrics},
                "n_perturbations": {
                    **result.n_perturbations,
                    ALL_COMMON_SUBGROUP: len(shared),
                },
                "n_defined": {**result.n_defined, ALL_COMMON_SUBGROUP: n_defined},
            }
        )


def add_common_subgroup(results: Sequence[BenchmarkResult]) -> list[BenchmarkResult]:
    """Add an ``all_common`` subgroup averaged over a shared perturbation set.

    ``all`` averages each metric over the perturbations where it is defined,
    which can differ between predictors. ``all_common`` restricts, per
    (dataset, split type, fit set, split seed) and metric, to the
    perturbations where
    *every* predictor with at least one defined value has a defined value, so
    predictors are compared on the same set. A predictor with no defined
    value (e.g. Pearson correlation of the constant ``no_change`` prediction)
    stays ``None`` and does not shrink the set. Results whose per-perturbation
    parquet is missing are returned unchanged.

    Parameters
    ----------
    results
        Result artifacts.

    Returns
    -------
    list[BenchmarkResult]
        Copies with ``metrics``, ``n_perturbations`` and ``n_defined`` extended
        by ``"all_common"`` (``n_defined`` is the size of the common set).
    """
    out = list(results)
    frames: dict[int, pd.DataFrame] = {}
    groups: dict[tuple[str, str, str, int], list[int]] = {}
    for i, result in enumerate(out):
        path = result.per_perturbation_path
        if path and Path(path).is_file():
            frames[i] = pd.read_parquet(path)
        else:
            logger.warning(
                "No per-perturbation file for %s seed %d", result.predictor, result.seed
            )
        groups.setdefault(_split_group(result), []).append(i)
    for indices in groups.values():
        _common_block(indices, frames, out)
    return out


INTERVAL_PERTURBATION = "perturbation"
INTERVAL_SEED_RANGE = "seed_range"
INTERVALS = (INTERVAL_PERTURBATION, INTERVAL_SEED_RANGE)
INTERVAL_LABELS = {
    INTERVAL_PERTURBATION: (
        "[95% CI: bootstrap over perturbations, stratified by split seed, "
        "mean of per-seed means]"
    ),
    INTERVAL_SEED_RANGE: "[min, max of the per-seed means]",
}
# Metrics where a lower value is better (errors); all others: higher is better.
LOWER_IS_BETTER_PREFIXES = ("mse", "ae_l2")
LONG_COLUMNS = (
    "dataset",
    "split_type",
    "fit_on",
    "predictor",
    "subgroup",
    "metric",
    "seed",
    "split_seed",
    "perturbation",
    "value",
)
SETTING_COLUMNS = ("dataset", "split_type", "fit_on")


def lower_is_better(metric: str) -> bool:
    """Return whether a smaller value of ``metric`` is better.

    Parameters
    ----------
    metric
        Metric name.

    Returns
    -------
    bool
        ``True`` for error metrics (``mse*``, ``ae_l2``).
    """
    return metric.startswith(LOWER_IS_BETTER_PREFIXES)


def available_metrics(results: Sequence[BenchmarkResult]) -> set[str]:
    """Return every metric name found in the results' subgroup means.

    Parameters
    ----------
    results
        Result artifacts.

    Returns
    -------
    set[str]
        Union of the metric names over results and subgroups.
    """
    return {
        metric
        for result in results
        for values in result.metrics.values()
        for metric in values
    }


def check_metrics(results: Sequence[BenchmarkResult], metrics: Sequence[str]) -> None:
    """Raise if a requested metric is absent from every result.

    Parameters
    ----------
    results
        Result artifacts.
    metrics
        Requested metric names.

    Raises
    ------
    ValueError
        Naming the unknown metrics and the available ones.
    """
    if not results:
        return
    known = available_metrics(results)
    unknown = [metric for metric in metrics if metric not in known]
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}; available: {sorted(known)}")


def fit_seen_label(perturbation: str, n_seen: int) -> str:
    """Return the fit-set subgroup of a test perturbation.

    Parameters
    ----------
    perturbation
        Package label (``"A"`` or ``"A+B"``).
    n_seen
        Target genes with a single perturbation in the fit set.

    Returns
    -------
    str
        ``"combo_fit_seen<n>"`` for pairs, ``"single_fit_seen<n>"`` for
        singles.
    """
    kind = "combo" if is_combo(perturbation) else "single"
    return f"{kind}_fit_seen{n_seen}"


def _check_by(by: str) -> None:
    if by not in GROUPINGS:
        raise ValueError(f"by must be one of {GROUPINGS}, got {by!r}")


def _frame_blocks(frame: pd.DataFrame, by: str = BY_SUBGROUP) -> dict[str, pd.Index]:
    """Perturbation labels of ``all`` and of each subgroup of one result.

    With ``by="fit_seen"`` the subgroups are :func:`fit_seen_label` groups;
    a parquet file written before ``fit_seen`` existed yields ``all`` only.
    """
    blocks: dict[str, pd.Index] = {ALL_SUBGROUP: frame.index}
    if by == BY_FIT_SEEN:
        if FIT_SEEN_COL not in frame:
            logger.warning("No %s column: only subgroup 'all' is reported", by)
            return blocks
        labels = pd.Series(
            [
                fit_seen_label(str(label), int(n))
                for label, n in zip(frame.index, frame[FIT_SEEN_COL], strict=True)
            ],
            index=frame.index,
        )
    else:
        labels = frame[SUBGROUP_COL]
    for name, block in frame.groupby(labels):
        blocks[str(name)] = block.index
    return blocks


def per_perturbation_values(
    results: Sequence[BenchmarkResult],
    metrics: Sequence[str],
    allow_mixed: bool = False,
    by: str = BY_SUBGROUP,
) -> pd.DataFrame:
    """Per-perturbation values in long format, per subgroup incl. ``all_common``.

    Uses the results kept by :func:`select_results` and the same
    ``all_common`` sets as :func:`add_common_subgroup`, so the mean of the
    per-seed means of these values equals the reported subgroup means.

    Parameters
    ----------
    results
        Result artifacts with per-perturbation parquet files.
    metrics
        Metric columns to extract.
    allow_mixed
        Passed to :func:`select_results`.
    by
        ``"subgroup"`` (the split's own labels, e.g. GEARS subgroups) or
        ``"fit_seen"`` (:func:`fit_seen_label`: target genes with a single
        in the fit set).

    Returns
    -------
    pandas.DataFrame
        Columns :data:`LONG_COLUMNS`; one row per (result, subgroup, metric,
        perturbation), ``value`` NaN where undefined. Results without a
        parquet file contribute no rows.
    """
    _check_by(by)
    latest = select_results(results, allow_mixed)
    frames: dict[int, pd.DataFrame] = {}
    groups: dict[tuple[str, str, str, int], list[int]] = {}
    for i, result in enumerate(latest):
        path = result.per_perturbation_path
        if path and Path(path).is_file():
            frames[i] = pd.read_parquet(path)
        groups.setdefault(_split_group(result), []).append(i)
    parts: list[pd.DataFrame] = []
    for indices in groups.values():
        present = [i for i in indices if i in frames]
        if not present:
            continue
        _, defined, common = _common_labels(present, frames)
        for i in present:
            result, frame = latest[i], frames[i]
            blocks = _frame_blocks(frame, by)
            for metric in metrics:
                if metric not in frame:
                    continue
                labelled = dict(blocks)
                has_values = bool(defined[i].get(metric))
                labelled[ALL_COMMON_SUBGROUP] = pd.Index(
                    common.get(metric, []) if has_values else []
                )
                for subgroup, index in labelled.items():
                    values = frame.loc[index, metric].to_numpy(dtype=float)
                    parts.append(
                        pd.DataFrame(
                            {
                                "dataset": result.dataset,
                                "split_type": result.split_type,
                                "fit_on": fit_on_of(result),
                                "predictor": result.predictor,
                                "subgroup": subgroup,
                                "metric": metric,
                                "seed": result.seed,
                                "split_seed": result.split_seed,
                                "perturbation": index.astype(str),
                                "value": values,
                            }
                        )
                    )
    if not parts:
        return pd.DataFrame(columns=list(LONG_COLUMNS))
    return pd.concat(parts, ignore_index=True)


def _strata(block: pd.DataFrame, seeds: Sequence[tuple[int, int]]) -> list[np.ndarray]:
    """Per-(seed, split seed) value arrays of one block, empty for absent seeds."""
    by_seed: dict[tuple[int, int], np.ndarray] = {}
    for (seed, split), part in block.groupby(["seed", "split_seed"], sort=True):
        by_seed[(int(str(seed)), int(str(split)))] = part["value"].to_numpy(dtype=float)
    return [by_seed.get(key, np.array([], dtype=float)) for key in seeds]


def summarize(
    results: Sequence[BenchmarkResult],
    metrics: Sequence[str] = HEADLINE_METRICS,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    interval: str = INTERVAL_PERTURBATION,
    seed: int = DEFAULT_RNG_SEED,
    allow_mixed: bool = False,
    by: str = BY_SUBGROUP,
) -> pd.DataFrame:
    """Aggregate results across seeds: mean of per-seed means and an interval.

    Results are first reduced by :func:`select_results`; rows are grouped by
    dataset, split type and fit set, so different settings never share a
    row.

    Parameters
    ----------
    results
        Result artifacts.
    metrics
        Metric names to summarise; a name absent from every result raises.
    n_resamples
        Bootstrap resamples for ``interval="perturbation"``.
    interval
        ``"perturbation"`` (default): 95% percentile interval from a
        bootstrap over perturbations, resampled within each split seed
        (:func:`~sc_fm_bench.metrics.statistics.stratified_bootstrap_mean`;
        needs the per-perturbation parquet files, NaN otherwise). A seed
        without perturbations in a subgroup is an empty stratum: the estimate
        averages the remaining seeds and a warning is logged.
        ``"seed_range"``: min and max of the per-seed means (with 3 seeds, a
        bootstrap over seeds is about this range, not a 95% interval).
    seed
        RNG seed of the bootstrap.
    allow_mixed
        Passed to :func:`select_results`.
    by
        ``"subgroup"`` (default): the subgroups stored in the results (the
        split's labels). ``"fit_seen"``: subgroups by the number of target
        genes with a single in the fit set (:func:`fit_seen_label`),
        computed from the per-perturbation files.

    Returns
    -------
    pandas.DataFrame
        One row per (dataset, split type, fit set, predictor, subgroup,
        metric) with ``mean`` (unweighted mean of per-seed means),
        ``ci_low``, ``ci_high``, ``interval``, ``n_seeds``,
        ``n_perturbations`` / ``n_perturbations_min`` (maximum / minimum over
        seeds), ``n_defined`` (minimum over seeds of perturbations with a
        defined value), and ``n_defined_total`` / ``n_total``: defined and
        all (perturbation, seed) pairs summed over seeds. Splits that vary
        with the seed have different subgroup sizes, so only the totals give
        a consistent defined fraction.

    Raises
    ------
    ValueError
        On an unknown ``interval`` or a metric absent from every result.
    """
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}, got {interval!r}")
    _check_by(by)
    latest = select_results(results, allow_mixed)
    check_metrics(latest, metrics)
    if by == BY_FIT_SEEN:
        long = per_perturbation_values(latest, metrics, allow_mixed=True, by=by)
        summary = _aggregate_seeds(_rows_from_long(long))
        if interval == INTERVAL_SEED_RANGE or summary.empty:
            return summary
        return _add_intervals(summary, long, latest, n_resamples, seed)
    rows: list[dict[str, Any]] = []
    for result in latest:
        for subgroup, subgroup_metrics in result.metrics.items():
            n_subgroup = result.n_perturbations.get(subgroup, 0)
            for metric in metrics:
                known = metric in subgroup_metrics
                rows.append(
                    {
                        "dataset": result.dataset,
                        "split_type": result.split_type,
                        "fit_on": fit_on_of(result),
                        "predictor": result.predictor,
                        "subgroup": subgroup,
                        "metric": metric,
                        "seed": result.seed,
                        "value": subgroup_metrics.get(metric),
                        "n_perturbations": n_subgroup,
                        "n_defined": (
                            result.n_defined.get(subgroup, {}).get(metric, n_subgroup)
                            if known
                            else 0
                        ),
                    }
                )
    summary = _aggregate_seeds(rows)
    if interval == INTERVAL_SEED_RANGE or summary.empty:
        return summary
    long = per_perturbation_values(latest, metrics, allow_mixed=True)
    return _add_intervals(summary, long, latest, n_resamples, seed)


def _rows_from_long(long: pd.DataFrame) -> list[dict[str, Any]]:
    """Per-seed rows (as built from result JSONs) from long-format values."""
    keys = [*SETTING_COLUMNS, "predictor", "subgroup", "metric", "seed"]
    rows: list[dict[str, Any]] = []
    for key, block in long.groupby(keys, sort=True):
        values = block["value"].to_numpy(dtype=float)
        defined = np.isfinite(values)
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "value": float(values[defined].mean()) if defined.any() else None,
                "n_perturbations": int(values.size),
                "n_defined": int(defined.sum()),
            }
        )
    return rows


def _seed_keys(
    results: Sequence[BenchmarkResult],
) -> dict[tuple[str, ...], list[tuple[int, int]]]:
    """(dataset, split type, fit set, predictor) -> sorted (seed, split seed)."""
    keys: dict[tuple[str, ...], set[tuple[int, int]]] = {}
    for result in results:
        key = (
            result.dataset,
            result.split_type,
            fit_on_of(result),
            result.predictor,
        )
        keys.setdefault(key, set()).add((result.seed, result.split_seed))
    return {key: sorted(value) for key, value in keys.items()}


def _add_intervals(
    summary: pd.DataFrame,
    long: pd.DataFrame,
    results: Sequence[BenchmarkResult],
    n_resamples: int,
    seed: int,
) -> pd.DataFrame:
    """Fill ``ci_low``/``ci_high`` with the stratified perturbation bootstrap."""
    seeds = _seed_keys(results)
    keys = [*SETTING_COLUMNS, "predictor", "subgroup", "metric"]
    bounds: dict[tuple[str, ...], tuple[float, float]] = {}
    for key, block in long.groupby(keys, sort=True):
        name = tuple(str(part) for part in key)
        _, low, high = stratified_bootstrap_mean(
            _strata(block, seeds.get(name[:4], [])),
            n_resamples=n_resamples,
            seed=seed,
        )
        bounds[name] = (low, high)
    nan = (float("nan"), float("nan"))
    found = [
        bounds.get(tuple(str(row[k]) for k in keys), nan)
        for _, row in summary.iterrows()
    ]
    summary["ci_low"] = [low for low, _ in found]
    summary["ci_high"] = [high for _, high in found]
    summary["interval"] = INTERVAL_PERTURBATION
    return summary


SUMMARY_COLUMNS = (
    "mean",
    "ci_low",
    "ci_high",
    "interval",
    "n_seeds",
    "n_perturbations",
    "n_perturbations_min",
    "n_defined",
    "n_defined_total",
    "n_total",
)
GROUP_COLUMNS = (*SETTING_COLUMNS, "predictor", "subgroup", "metric")


def _aggregate_seeds(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Reduce per-seed rows to mean, min-max range and defined counts."""
    columns = list(GROUP_COLUMNS)
    extra = ["comparable"] if rows and "comparable" in rows[0] else []
    if not rows:
        return pd.DataFrame(columns=[*columns, *SUMMARY_COLUMNS])
    frame = pd.DataFrame(rows)
    out: list[dict[str, Any]] = []
    for key, block in frame.groupby(columns, sort=True):
        values = block["value"].dropna().to_numpy(dtype=float)
        nan = float("nan")
        low, high = seed_range(values) if values.size >= 2 else (nan, nan)
        row = {
            **dict(zip(columns, key, strict=True)),
            "mean": float(values.mean()) if values.size else float("nan"),
            "ci_low": low,
            "ci_high": high,
            "interval": INTERVAL_SEED_RANGE,
            "n_seeds": int(values.size),
            "n_perturbations": int(block["n_perturbations"].max()),
            "n_perturbations_min": int(block["n_perturbations"].min()),
            "n_defined": int(block["n_defined"].min()),
            "n_defined_total": int(block["n_defined"].sum()),
            "n_total": int(block["n_perturbations"].sum()),
        }
        for name in extra:
            row[name] = bool(block[name].all())
        out.append(row)
    return pd.DataFrame(out)


COMPARISON_COLUMNS = (
    "dataset",
    "split_type",
    "fit_on",
    "subgroup",
    "metric",
    "a",
    "b",
    "n_seeds",
    "n_pairs",
    "mean_a",
    "mean_b",
    "mean_diff",
    "ci_low",
    "ci_high",
    "wins_a",
    "wins_b",
    "ties",
    "lower_is_better",
    "seed_diffs",
    "gene_ci_low",
    "gene_ci_high",
)


def compare_predictors(
    results: Sequence[BenchmarkResult],
    a: str,
    b: str,
    metrics: Sequence[str] = HEADLINE_METRICS,
    subgroups: Sequence[str] | None = None,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_RNG_SEED,
    allow_mixed: bool = False,
    by: str = BY_SUBGROUP,
    gene_bootstrap: bool = False,
) -> pd.DataFrame:
    """Paired comparison of predictor ``a`` against ``b``, per subgroup.

    For every (seed, split seed) and perturbation where both are defined,
    ``a - b`` is computed; the estimate is the mean of per-seed mean
    differences, the 95% interval a bootstrap over perturbations stratified
    by split seed (:func:`~sc_fm_bench.metrics.statistics.paired_bootstrap`),
    and win counts say on how many pairs each is better (lower is better for
    :func:`lower_is_better` metrics). ``all_common`` uses the common set of
    every loaded predictor, as in :func:`summarize`. Pairs are only formed
    within one setting (dataset, split type, fit set). ``seed_diffs`` holds
    the mean difference per split seed. With ``gene_bootstrap``, a
    sensitivity interval that resamples target genes instead of
    perturbations (:func:`~sc_fm_bench.metrics.statistics.gene_bootstrap_mean`)
    fills ``gene_ci_low``/``gene_ci_high``.

    Parameters
    ----------
    results
        Result artifacts (both predictors, same splits).
    a
        Predictor A.
    b
        Predictor B.
    metrics
        Metric names; a name absent from every result raises.
    subgroups
        Subgroups to keep (default: all found).
    n_resamples
        Bootstrap resamples.
    seed
        RNG seed of the bootstrap.
    allow_mixed
        Passed to :func:`select_results`.
    by
        Subgroup definition, as in :func:`summarize`.
    gene_bootstrap
        Also compute the gene-level bootstrap interval.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`COMPARISON_COLUMNS`.

    Raises
    ------
    ValueError
        If ``a`` or ``b`` has no per-perturbation values or a metric is
        unknown.
    """
    selected = select_results(results, allow_mixed)
    check_metrics(selected, metrics)
    long = per_perturbation_values(selected, metrics, allow_mixed=True, by=by)
    for name in (a, b):
        if not (long["predictor"] == name).any():
            raise ValueError(f"No per-perturbation results for predictor {name!r}")
    keys = [
        *SETTING_COLUMNS,
        "subgroup",
        "metric",
        "seed",
        "split_seed",
        "perturbation",
    ]
    left = long[long["predictor"] == a].set_index(keys)["value"]
    right = long[long["predictor"] == b].set_index(keys)["value"]
    paired = pd.concat([left.rename("a"), right.rename("b")], axis=1, join="inner")
    paired = paired.reset_index()
    if subgroups is not None:
        paired = paired[paired["subgroup"].isin(list(subgroups))]
    rows: list[dict[str, Any]] = []
    group_keys = [*SETTING_COLUMNS, "subgroup", "metric"]
    for key, block in paired.groupby(group_keys, sort=True):
        parts = [part for _, part in block.groupby(["seed", "split_seed"], sort=True)]
        metric = str(key[-1])
        lower = lower_is_better(metric)
        comparison = paired_bootstrap(
            [part["a"].to_numpy(dtype=float) for part in parts],
            [part["b"].to_numpy(dtype=float) for part in parts],
            higher_is_better=not lower,
            n_resamples=n_resamples,
            seed=seed,
        )
        gene_low = gene_high = float("nan")
        if gene_bootstrap:
            _, gene_low, gene_high = gene_bootstrap_mean(
                [(part["a"] - part["b"]).to_numpy(dtype=float) for part in parts],
                [
                    [label_genes(str(label)) for label in part["perturbation"]]
                    for part in parts
                ],
                n_resamples=n_resamples,
                seed=seed,
            )
        rows.append(
            {
                **dict(zip(group_keys, key, strict=True)),
                "a": a,
                "b": b,
                "n_seeds": comparison.n_strata,
                "n_pairs": comparison.n_pairs,
                "mean_a": comparison.mean_a,
                "mean_b": comparison.mean_b,
                "mean_diff": comparison.mean_diff,
                "ci_low": comparison.ci_low,
                "ci_high": comparison.ci_high,
                "wins_a": comparison.wins_a,
                "wins_b": comparison.wins_b,
                "ties": comparison.ties,
                "lower_is_better": lower,
                "seed_diffs": comparison.stratum_diffs,
                "gene_ci_low": gene_low,
                "gene_ci_high": gene_high,
            }
        )
    return pd.DataFrame(rows, columns=list(COMPARISON_COLUMNS))


def _setting_title(split_type: object, fit_on: object) -> str:
    """Heading of one setting's table."""
    return f"Split {split_type}, baselines fit on {fit_on}:"


def _by_setting(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Split a summary or comparison into one block per (split type, fit set)."""
    if "split_type" not in frame.columns:
        return [("", frame)]
    return [
        (_setting_title(split_type, fit_on), block)
        for (split_type, fit_on), block in frame.groupby(
            ["split_type", "fit_on"], sort=True
        )
    ]


def format_comparison(comparison: pd.DataFrame) -> str:
    """Render :func:`compare_predictors` output as Markdown tables.

    Parameters
    ----------
    comparison
        Output of :func:`compare_predictors`.

    Returns
    -------
    str
        One table per setting (split type, fit set), one row per (dataset,
        subgroup, metric): ``n`` pairs, both means, ``A - B [95% CI]``, the
        per-seed mean differences, ``A better / B better / ties`` and, when
        computed, the gene-level bootstrap interval.
    """
    if comparison.empty:
        return "No paired values found."
    a, b = comparison["a"].iloc[0], comparison["b"].iloc[0]
    with_genes = bool(np.isfinite(comparison["gene_ci_low"].astype(float)).any())
    header = [
        "dataset",
        "subgroup",
        "metric",
        "n pairs (seeds)",
        a,
        b,
        f"{a} - {b} [95% CI]",
        "per seed",
        f"{a} better / {b} better / ties",
    ]
    if with_genes:
        header.append("95% CI, genes resampled")
    tables: list[str] = []
    for title, block in _by_setting(comparison):
        lines = [title] if title else []
        lines += [
            "| " + " | ".join(header) + " |",
            "|" + "|".join("---" for _ in header) + "|",
        ]
        for row in block.to_dict("records"):
            direction = " (lower better)" if row["lower_is_better"] else ""
            diff = f"{row['mean_diff']:+.3f}"
            if np.isfinite(row["ci_low"]):
                diff += f" [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"
            cells = [
                str(row["dataset"]),
                str(row["subgroup"]),
                f"{row['metric']}{direction}",
                f"{row['n_pairs']} ({row['n_seeds']})",
                f"{row['mean_a']:.3f}",
                f"{row['mean_b']:.3f}",
                diff,
                " / ".join(f"{value:+.3f}" for value in row["seed_diffs"]),
                f"{row['wins_a']} / {row['wins_b']} / {row['ties']}",
            ]
            if with_genes:
                low, high = row["gene_ci_low"], row["gene_ci_high"]
                cells.append(
                    f"[{low:+.3f}, {high:+.3f}]" if np.isfinite(low) else "n/a"
                )
            lines.append("| " + " | ".join(cells) + " |")
        tables.append("\n".join(lines))
    return "\n\n".join(tables)


def is_pred_de_metric(name: str) -> bool:
    """Return whether a cell-eval metric is derived from the predicted cells' DE.

    These metrics (predicted DE counts, overlap and precision at k, DE
    direction/rank agreement, DE p-value PR/ROC AUC) depend on how many genes
    a Wilcoxon test calls DE in the predicted cells. For mean-only predictors
    that number is set by cell synthesis, not by the model.

    Parameters
    ----------
    name
        cell-eval metric name.

    Returns
    -------
    bool
        ``True`` for metrics that are not comparable for mean-only predictors.
    """
    if name in CELL_EVAL_REAL_ONLY:
        return False
    return name in CELL_EVAL_PRED_DE_METRICS or name.startswith(
        CELL_EVAL_PRED_DE_PREFIXES
    )


def summarize_cell_eval(
    results: Sequence[BenchmarkResult],
    metrics: Sequence[str] = CELL_EVAL_REPORT_METRICS,
    allow_mixed: bool = False,
) -> pd.DataFrame:
    """Aggregate cell-eval summaries across seeds: mean and min-max range.

    The result files hold one cell-eval value per seed, so the interval is
    the min-max range of the per-seed values (``interval="seed_range"``).

    cell-eval values are means over all test perturbations (subgroup
    ``"all"``). Metrics for which :func:`is_pred_de_metric` holds are masked
    for results with ``cell_level_model=False`` and flagged as not
    comparable.

    Parameters
    ----------
    results
        Result artifacts (reduced by :func:`select_results` first).
    metrics
        cell-eval metric names to summarise.
    allow_mixed
        Passed to :func:`select_results`.

    Returns
    -------
    pandas.DataFrame
        Columns of :func:`summarize` plus ``comparable`` (bool); empty when
        no result has cell-eval values.
    """
    rows: list[dict[str, Any]] = []
    for result in select_results(results, allow_mixed):
        if not result.cell_eval:
            continue
        n_all = result.n_perturbations.get(ALL_SUBGROUP, 0)
        for metric in metrics:
            comparable = result.cell_level_model or not is_pred_de_metric(metric)
            rows.append(
                {
                    "dataset": result.dataset,
                    "split_type": result.split_type,
                    "fit_on": fit_on_of(result),
                    "predictor": result.predictor,
                    "subgroup": ALL_SUBGROUP,
                    "metric": metric,
                    "value": result.cell_eval.get(metric) if comparable else None,
                    "n_perturbations": n_all,
                    "n_defined": n_all,
                    "comparable": comparable,
                }
            )
    if not rows:
        return pd.DataFrame(columns=[*GROUP_COLUMNS, *SUMMARY_COLUMNS, "comparable"])
    return _aggregate_seeds(rows)


def _defined_counts(row: pd.Series) -> tuple[int, int]:
    """Return (defined, total) counts of a summary row, totals when present."""
    if "n_total" in row.index and pd.notna(row["n_total"]):
        return int(row["n_defined_total"]), int(row["n_total"])
    return int(row["n_defined"]), int(row["n_perturbations"])


def _n_cell(block: pd.DataFrame) -> str:
    """``total (min-max per seed)`` perturbation count of one table row."""
    high = int(block["n_perturbations"].max())
    low = (
        int(block["n_perturbations_min"].min())
        if "n_perturbations_min" in block
        else high
    )
    total = int(block["n_total"].max()) if "n_total" in block else high
    per_seed = str(high) if low == high else f"{low}-{high}"
    return f"{total} ({per_seed})"


def format_table(summary: pd.DataFrame, show_defined: bool = False) -> str:
    """Render a summary as Markdown tables (predictor x subgroup).

    Parameters
    ----------
    summary
        Output of :func:`summarize` or :func:`summarize_cell_eval`.
    show_defined
        Always append ``(k/n)``, not only when some values are undefined.

    Returns
    -------
    str
        One table per setting (split type, fit set), headed by that setting,
        with ``mean [ci_low, ci_high]`` per metric (the interval named by the
        summary's ``interval`` column), followed by ``(k/n)`` when only ``k``
        of ``n`` (perturbation, seed) pairs, summed over seeds, have a
        defined value. ``n (per seed)`` is the number of (perturbation, seed)
        pairs summed over seeds, with the per-seed range in brackets. Metrics
        flagged ``comparable=False`` are shown as :data:`NOT_COMPARABLE`.
    """
    if summary.empty:
        return "No results found."
    metrics = list(dict.fromkeys(summary["metric"]))
    header = ["dataset", "predictor", "subgroup", "n (per seed)", "n_seeds", *metrics]
    tables: list[str] = []
    for title, setting in _by_setting(summary):
        lines = [title] if title else []
        lines += [
            "| " + " | ".join(header) + " |",
            "|" + "|".join("---" for _ in header) + "|",
        ]
        keys = ["dataset", "predictor", "subgroup"]
        for key, block in setting.groupby(keys, sort=True):
            by_metric = block.set_index("metric")
            cells = [str(part) for part in key]
            cells.append(_n_cell(block))
            cells.append(str(int(block["n_seeds"].max())))
            for metric in metrics:
                if metric not in by_metric.index:
                    cells.append("")
                    continue
                row = by_metric.loc[metric]
                if not row.get("comparable", True):
                    cells.append(NOT_COMPARABLE)
                    continue
                text = f"{row['mean']:.3f}"
                if np.isfinite(row["ci_low"]):
                    text += f" [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
                defined, total = _defined_counts(row)
                if 0 < defined < total or (show_defined and total > 0):
                    text += f" ({defined}/{total})"
                cells.append(text)
            lines.append("| " + " | ".join(cells) + " |")
        tables.append("\n".join(lines))
    return "\n\n".join(tables)
