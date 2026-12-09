"""Benchmark runner: prepare data, run baselines, evaluate external predictions.

Pipeline per split seed (:func:`prepare`):

1. load and harmonise the dataset (labels, ``log1p(normalize_total 1e4)``);
2. GEARS ``simulation`` split (:mod:`sc_fm_bench.tasks.split_gears`);
3. HVG selection on training cells only (control + train perturbations),
   forcing perturbation target genes present in ``var``;
4. pseudobulk means; top-k DE genes per test perturbation computed from
   held-out ground truth versus control (evaluation-only weighting, identical
   for every model).

Per run seed and predictor (:func:`run_benchmark`): fit on training
pseudobulks, predict test perturbations, score (delta metrics, Systema
metrics, optional cell-eval) and record compute.
"""

import inspect
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field

from sc_fm_bench.compute import (
    detect_device,
    environment_info,
    package_versions,
    peak_rss_mb,
    timed,
)
from sc_fm_bench.configs.schema import BenchmarkConfig, PredictorSpec
from sc_fm_bench.data.harmonize import (
    PERTURBATION_COL,
    RAW_PERTURBATION_COL,
    load_dataset,
)
from sc_fm_bench.data.labels import CONTROL_LABEL, is_combo, label_genes
from sc_fm_bench.data.preprocess import pseudobulk, select_hvgs
from sc_fm_bench.logging import get_logger
from sc_fm_bench.metrics.celleval import run_cell_eval
from sc_fm_bench.metrics.perturbation import per_perturbation_metrics, top_k_de_genes
from sc_fm_bench.metrics.statistics import bootstrap_ci
from sc_fm_bench.metrics.systema import (
    centroid_accuracy,
    pearson_delta_reference,
    perturbed_centroid_reference,
)
from sc_fm_bench.models.cells import synthesize_cells
from sc_fm_bench.models.predictors import PREDICTORS, get_predictor
from sc_fm_bench.results.schema import ALL_SUBGROUP, BenchmarkResult, ComputeRecord
from sc_fm_bench.tasks.split_gears import PerturbationSplit, simulation_split

logger = get_logger(__name__)

SPLIT_COL = "split"
SUBGROUP_COL = "subgroup"
PREPARED_H5AD = "prepared.h5ad"
SPLIT_JSON = "split.json"
HEADLINE_METRICS = ("pearson_delta", "pearson_delta_top20de")
SCPERTURB_SEPARATOR = "_"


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
        plus val when ``fit_on="train_val"``; control excluded).
    control_mean
        Mean of control cells.
    test_truth
        Pseudobulks of test perturbations.
    top_de
        Evaluation-only top-k DE genes per test perturbation.
    """

    dataset: str
    split_seed: int
    split: PerturbationSplit
    adata: ad.AnnData
    train_means: pd.DataFrame
    control_mean: pd.Series
    test_truth: pd.DataFrame
    top_de: dict[str, list[str]]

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

    See ``docs/PREDICTION_CONTRACT.md``.
    """

    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    model_revision: str | None = None
    seed: int = 0
    gpu_hours: float | None = Field(default=None, ge=0)
    n_parameters: int | None = Field(default=None, ge=0)
    finetune_budget: dict[str, float | int | str | None] = Field(default_factory=dict)
    device: str | None = None
    fit_seconds: float | None = Field(default=None, ge=0)
    predict_seconds: float | None = Field(default=None, ge=0)
    peak_memory_mb: float | None = Field(default=None, ge=0)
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
    name = (
        f"{split.type}_seed{split_seed}_genes{split.train_gene_set_size}"
        f"_combo{split.combo_seen2_train_frac}_hvg{config.n_hvg}"
    )
    return config.prepared_dir / config.dataset / name


def _orientation(obs: pd.DataFrame) -> dict[str, list[str]]:
    if RAW_PERTURBATION_COL not in obs:
        return {}
    pairs = obs[[PERTURBATION_COL, RAW_PERTURBATION_COL]].drop_duplicates()
    return {
        str(label): str(raw).split(SCPERTURB_SEPARATOR)
        for label, raw in pairs.itertuples(index=False)
        if is_combo(str(label))
    }


def _split_from_json(payload: Mapping[str, Any]) -> PerturbationSplit:
    return PerturbationSplit(
        train=list(payload["train"]),
        val=list(payload["val"]),
        test=list(payload["test"]),
        test_subgroup=dict(payload["test_subgroup"]),
        val_subgroup=dict(payload["val_subgroup"]),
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
    )


def prepare(
    config: BenchmarkConfig,
    split_seed: int | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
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
    full = load_dataset(config.dataset)
    labels = full.obs[PERTURBATION_COL].astype(str)
    split = simulation_split(
        labels.unique().tolist(),
        seed=seed,
        train_gene_set_size=config.split.train_gene_set_size,
        combo_seen2_train_frac=config.split.combo_seen2_train_frac,
        orientation=_orientation(full.obs),
    )
    assignment = split.assignment()
    subgroups = {**split.val_subgroup, **split.test_subgroup}
    full.obs[SPLIT_COL] = labels.map(assignment).astype(str).to_numpy()
    full.obs[SUBGROUP_COL] = labels.map(subgroups).fillna("").astype(str).to_numpy()
    train_mask = (full.obs[SPLIT_COL] == "train").to_numpy()
    targets = {gene for label in labels.unique() for gene in label_genes(label)}
    genes = select_hvgs(
        full.X[train_mask], full.var_names.tolist(), config.n_hvg, sorted(targets)
    )
    adata = full[:, genes].copy()
    del full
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
    adata = prepared.adata.copy()
    for column in adata.obs.columns:
        if adata.obs[column].dtype == object:
            adata.obs[column] = adata.obs[column].astype(str)
    adata.write_h5ad(directory / PREPARED_H5AD, compression="gzip")
    payload = {
        "dataset": prepared.dataset,
        "split_type": "gears_simulation",
        "split_seed": prepared.split_seed,
        "train": prepared.split.train,
        "val": prepared.split.val,
        "test": prepared.split.test,
        "test_subgroup": prepared.split.test_subgroup,
        "val_subgroup": prepared.split.val_subgroup,
        "genes": prepared.genes,
        "top_de": prepared.top_de,
    }
    (directory / SPLIT_JSON).write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    logger.info("Wrote prepared data to %s", directory)


def score_predictions(prepared: PreparedData, pred_means: pd.DataFrame) -> pd.DataFrame:
    """Compute per-perturbation metrics for predicted test pseudobulks.

    Parameters
    ----------
    prepared
        Prepared split.
    pred_means
        Predicted means (test perturbations x genes).

    Returns
    -------
    pandas.DataFrame
        One row per test perturbation with ``subgroup`` and metric columns:
        control-referenced delta metrics, Systema perturbed-centroid Pearson
        deltas and centroid accuracy.
    """
    pred = pred_means.loc[prepared.test_labels, prepared.genes]
    truth = prepared.test_truth.loc[prepared.test_labels, prepared.genes]
    delta = per_perturbation_metrics(
        pred, truth, prepared.control_mean, prepared.top_de
    )
    reference = perturbed_centroid_reference(prepared.train_means)
    systema = pearson_delta_reference(pred, truth, reference, prepared.top_de)
    accuracy = centroid_accuracy(pred, truth)
    frame = pd.concat([delta, systema, accuracy.rename("centroid_accuracy")], axis=1)
    frame.insert(
        0, SUBGROUP_COL, [prepared.split.test_subgroup[p] for p in frame.index]
    )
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
    numeric = frame.drop(columns=[SUBGROUP_COL])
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


def _cell_eval(
    adata_pred: ad.AnnData,
    prepared: PreparedData,
    outdir: Path,
    threads: int,
) -> tuple[dict[str, float | None], list[str]]:
    try:
        _, agg = run_cell_eval(
            adata_pred,
            _real_eval_cells(prepared),
            outdir,
            pert_col=PERTURBATION_COL,
            control_label=CONTROL_LABEL,
            num_threads=threads,
        )
    except Exception as error:
        logger.exception("cell-eval failed")
        return {}, [f"cell-eval failed: {type(error).__name__}: {error}"]
    return _cell_eval_summary(agg), []


def _predictor_kwargs(spec: PredictorSpec, seed: int) -> dict[str, Any]:
    kwargs = dict(spec.kwargs)
    predictor_cls = PREDICTORS.get(spec.name)
    if predictor_cls is not None:
        parameters = inspect.signature(predictor_cls.__init__).parameters
        for name in ("seed", "random_state"):
            if name in parameters and name not in kwargs:
                kwargs[name] = seed
    return kwargs


def _run_dir(config: BenchmarkConfig, predictor: str) -> Path:
    return config.output_dir / config.dataset / predictor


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

    Returns
    -------
    BenchmarkResult
        Result, also written to ``output_dir/<dataset>/<predictor>/``.
    """
    np.random.seed(seed)
    predictor = get_predictor(spec.name, **_predictor_kwargs(spec, seed))
    with timed() as fit_time:
        predictor.fit(prepared.train_means, prepared.control_mean)
    with timed() as predict_time:
        pred = predictor.predict(prepared.test_labels)
    frame = score_predictions(prepared, pred)
    metrics, counts, n_defined = aggregate_by_subgroup(frame)
    directory = _run_dir(config, spec.name)
    notes: list[str] = []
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
        cell_eval, notes = _cell_eval(cells, prepared, outdir, config.cell_eval_threads)
    env = environment_info()
    compute = ComputeRecord(
        fit_seconds=fit_time.seconds,
        predict_seconds=predict_time.seconds,
        peak_rss_mb=peak_rss_mb(),
        device=detect_device(),
        gpu_hours=0.0,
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
        One result per (seed, predictor).
    """
    start = time.perf_counter()
    cache: dict[int, PreparedData] = {}
    results: list[BenchmarkResult] = []
    for seed in config.seeds:
        split_seed = split_seed_for(config, seed)
        if split_seed not in cache:
            cache[split_seed] = prepare(config, split_seed)
        for spec in config.predictors:
            logger.info("Running %s (seed %d, split %d)", spec.name, seed, split_seed)
            results.append(
                run_predictor(config, cache[split_seed], spec, seed, config_path)
            )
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


def evaluate_external(
    config: BenchmarkConfig,
    predictions: Path,
    compute_path: Path,
    name: str,
    config_path: str | None = None,
) -> BenchmarkResult:
    """Score external cell-level predictions with the same metrics.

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

    Returns
    -------
    BenchmarkResult
        Result, also written to ``output_dir/<dataset>/<name>/``.
    """
    sidecar = ExternalCompute.model_validate_json(
        compute_path.read_text(encoding="utf-8")
    )
    split_seed = split_seed_for(config, sidecar.seed)
    prepared = prepare(config, split_seed)
    adata_pred = ad.read_h5ad(predictions)
    pred = pseudobulk_predictions(adata_pred, prepared)
    frame = score_predictions(prepared, pred)
    metrics, counts, n_defined = aggregate_by_subgroup(frame)
    directory = _run_dir(config, name)
    notes = list(sidecar.notes)
    cell_eval: dict[str, float | None] = {}
    if config.run_cell_eval:
        cells = _external_eval_cells(
            adata_pred, prepared, config.n_cells_per_perturbation, sidecar.seed
        )
        outdir = directory / f"seed{sidecar.seed}_split{split_seed}_cell_eval"
        cell_eval, failures = _cell_eval(
            cells, prepared, outdir, config.cell_eval_threads
        )
        notes.extend(failures)
    env = environment_info()
    compute = ComputeRecord(
        fit_seconds=sidecar.fit_seconds,
        predict_seconds=sidecar.predict_seconds,
        peak_rss_mb=sidecar.peak_memory_mb,
        device=sidecar.device or "unknown",
        gpu_hours=sidecar.gpu_hours,
        n_parameters=sidecar.n_parameters,
        finetune_budget=sidecar.finetune_budget,
        python_version=str(env["python_version"]),
        platform=str(env["platform"]),
        git_commit=env["git_commit"],
        package_versions=package_versions(),
        extra={
            "model": sidecar.model,
            "model_revision": sidecar.model_revision,
            "predictions_file": predictions.name,
        },
    )
    result = BenchmarkResult(
        dataset=config.dataset,
        predictor=name,
        source="external",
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
            results.append(
                BenchmarkResult.model_validate_json(path.read_text(encoding="utf-8"))
            )
        except ValueError:
            logger.debug("Skipping non-result JSON %s", path)
    return results


def summarize(
    results: Sequence[BenchmarkResult],
    metrics: Sequence[str] = HEADLINE_METRICS,
    n_resamples: int = 1_000,
) -> pd.DataFrame:
    """Aggregate results across seeds with 95% bootstrap CIs.

    Parameters
    ----------
    results
        Result artifacts.
    metrics
        Metric names to summarise.
    n_resamples
        Bootstrap resamples (resampling seeds, not perturbations).

    Returns
    -------
    pandas.DataFrame
        One row per (dataset, predictor, subgroup, metric) with ``mean``,
        ``ci_low``, ``ci_high``, ``n_seeds``, ``n_perturbations`` and
        ``n_defined`` (minimum over seeds of perturbations with a defined
        value).
    """
    rows: list[dict[str, Any]] = []
    for result in results:
        for subgroup, subgroup_metrics in result.metrics.items():
            for metric in metrics:
                rows.append(
                    {
                        "dataset": result.dataset,
                        "predictor": result.predictor,
                        "subgroup": subgroup,
                        "metric": metric,
                        "seed": result.seed,
                        "value": subgroup_metrics.get(metric),
                        "n_perturbations": result.n_perturbations.get(subgroup, 0),
                        "n_defined": result.n_defined.get(subgroup, {}).get(
                            metric, result.n_perturbations.get(subgroup, 0)
                        ),
                    }
                )
    columns = ["dataset", "predictor", "subgroup", "metric"]
    if not rows:
        return pd.DataFrame(
            columns=[
                *columns,
                "mean",
                "ci_low",
                "ci_high",
                "n_seeds",
                "n_perturbations",
                "n_defined",
            ]
        )
    frame = pd.DataFrame(rows)
    out: list[dict[str, Any]] = []
    for key, block in frame.groupby(columns, sort=True):
        values = block["value"].dropna().to_numpy(dtype=float)
        low = high = float("nan")
        if values.size >= 2:
            low, high = bootstrap_ci(values, n_resamples=n_resamples)
        out.append(
            {
                **dict(zip(columns, key, strict=True)),
                "mean": float(values.mean()) if values.size else float("nan"),
                "ci_low": low,
                "ci_high": high,
                "n_seeds": int(values.size),
                "n_perturbations": int(block["n_perturbations"].max()),
                "n_defined": int(block["n_defined"].min()),
            }
        )
    return pd.DataFrame(out)


def format_table(summary: pd.DataFrame) -> str:
    """Render a summary as a Markdown table (predictor x subgroup).

    Parameters
    ----------
    summary
        Output of :func:`summarize`.

    Returns
    -------
    str
        Markdown table with ``mean [ci_low, ci_high]`` per metric, followed
        by ``(k/n)`` when only ``k`` of ``n`` perturbations have a defined
        value.
    """
    if summary.empty:
        return "No results found."
    metrics = list(dict.fromkeys(summary["metric"]))
    header = ["dataset", "predictor", "subgroup", "n_pert", "n_seeds", *metrics]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    keys = ["dataset", "predictor", "subgroup"]
    for key, block in summary.groupby(keys, sort=True):
        by_metric = block.set_index("metric")
        cells = [str(part) for part in key]
        cells.append(str(int(block["n_perturbations"].max())))
        cells.append(str(int(block["n_seeds"].max())))
        for metric in metrics:
            if metric not in by_metric.index:
                cells.append("")
                continue
            row = by_metric.loc[metric]
            text = f"{row['mean']:.3f}"
            if np.isfinite(row["ci_low"]):
                text += f" [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
            if 0 < row["n_defined"] < row["n_perturbations"]:
                text += f" ({row['n_defined']}/{row['n_perturbations']})"
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
