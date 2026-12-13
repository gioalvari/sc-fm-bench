"""Command line interface (``scfmbench``)."""

from pathlib import Path

import typer

from sc_fm_bench.configs import BenchmarkConfig, load_config
from sc_fm_bench.data.download import download_dataset
from sc_fm_bench.data.harmonize import SYNTHETIC_KEY
from sc_fm_bench.data.registry import DATASETS
from sc_fm_bench.logging import get_logger
from sc_fm_bench.metrics.ahlmann_eltze import AE_METRIC_COLUMNS
from sc_fm_bench.metrics.statistics import DEFAULT_N_RESAMPLES
from sc_fm_bench.models.predictors import PREDICTORS
from sc_fm_bench.results import BenchmarkResult
from sc_fm_bench.runner import (
    BY_SUBGROUP,
    CELL_EVAL_REPORT_METRICS,
    GROUPINGS,
    HEADLINE_METRICS,
    INTERVAL_LABELS,
    INTERVAL_PERTURBATION,
    INTERVAL_SEED_RANGE,
    INTERVALS,
    MixedResultsError,
    add_common_subgroup,
    available_metrics,
    compare_predictors,
    evaluate_external,
    export_split,
    format_comparison,
    format_table,
    load_raw,
    load_results,
    prepare,
    prepared_dir,
    run_benchmark,
    select_results,
    split_seed_for,
    summarize,
    summarize_cell_eval,
    write_prepared,
)

app = typer.Typer(
    help="Perturbation-effect prediction benchmark: baselines, external "
    "models, paired comparisons.",
    no_args_is_help=True,
)
logger = get_logger(__name__)


@app.command("list-datasets")
def list_datasets() -> None:
    """List registered datasets."""
    for key, spec in sorted(DATASETS.items()):
        typer.echo(f"{key}\t{spec.filename}\t{spec.size_bytes / 1e6:.0f} MB")
    typer.echo(f"{SYNTHETIC_KEY}\t(in-memory test data)")


@app.command("list-predictors")
def list_predictors() -> None:
    """List in-package baseline predictors."""
    typer.echo("\n".join(sorted(PREDICTORS)))


@app.command()
def download(dataset: str = typer.Argument(..., help="Registry key")) -> None:
    """Download (or verify) a registered dataset into the cache directory."""
    if dataset not in DATASETS:
        raise typer.BadParameter(f"Unknown dataset {dataset!r}")
    typer.echo(str(download_dataset(dataset)))


@app.command("prepare")
def prepare_command(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
) -> None:
    """Harmonise, split and select genes; write the hand-off files."""
    specification = load_config(config)
    seeds = sorted({split_seed_for(specification, s) for s in specification.seeds})
    raw = load_raw(specification)  # loaded once, shared by all split seeds
    for seed in seeds:
        prepared = prepare(
            specification, seed, use_cache=False, write_cache=False, raw=raw
        )
        directory = prepared_dir(specification, seed)
        write_prepared(prepared, directory)
        del prepared  # free before the next split is prepared
        typer.echo(str(directory))


@app.command("export-split")
def export_split_command(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    seed: int = typer.Option(..., help="Run seed (selects the split seed)"),
    out: Path = typer.Option(..., file_okay=False, help="Output directory"),
) -> None:
    """Write prepared.h5ad and split.json of one run seed for an external model."""
    typer.echo(str(export_split(load_config(config), seed, out)))


CELL_EVAL_TABLE_NOTE = (
    "cell-eval (subgroup all). n/c: derived from the predicted cells' DE, "
    "not comparable for mean-only predictors (synthetic cells); use "
    "de_overlap_at_k / de_average_precision instead."
)


def _tables(
    results: list[BenchmarkResult],
    metrics: list[str],
    cell_eval_metrics: list[str] | None,
    show_defined: bool = False,
    interval: str = INTERVAL_PERTURBATION,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    allow_mixed: bool = False,
    by: str = BY_SUBGROUP,
) -> str:
    """Render the per-subgroup table and, if requested, the cell-eval table."""
    summary = summarize(
        results,
        metrics,
        n_resamples=n_resamples,
        interval=interval,
        allow_mixed=allow_mixed,
        by=by,
    )
    text = f"Mean of per-seed means {INTERVAL_LABELS[interval]}"
    if interval == INTERVAL_PERTURBATION:
        text += f", {n_resamples:,} resamples"
    text += "\n" + format_table(summary, show_defined=show_defined)
    if cell_eval_metrics:
        cell_eval = summarize_cell_eval(
            results, cell_eval_metrics, allow_mixed=allow_mixed
        )
        if not cell_eval.empty:
            text += (
                f"\n\n{CELL_EVAL_TABLE_NOTE} Mean of per-seed values "
                f"{INTERVAL_LABELS[INTERVAL_SEED_RANGE]}.\n" + format_table(cell_eval)
            )
    return text


def _headline(config: BenchmarkConfig, results: list[BenchmarkResult]) -> list[str]:
    """Headline metrics present in ``results`` (plus Ahlmann-Eltze metrics).

    DE recovery can be disabled or fail; its metrics are then left out of the
    table printed after a run instead of failing at the end of the run.
    """
    extra = list(AE_METRIC_COLUMNS) if config.ahlmann_eltze_metrics else []
    known = available_metrics(results)
    return [metric for metric in [*extra, *HEADLINE_METRICS] if metric in known]


ALLOW_MIXED_HELP = (
    "Accept results of several settings (split type, fit set) or of the same "
    "predictor in several configurations: settings are shown as separate "
    "tables, and the newest configuration of a duplicated predictor is kept."
)


BY_HELP = (
    "Subgroups: 'subgroup' = the split's labels (GEARS: a gene is seen if its "
    "single is in train or val); 'fit_seen' = number of target genes with a "
    "single among the perturbations the baselines were fitted on."
)
KEEP_CELLEVAL_HELP = (
    "Keep cell-eval's full DE tables (pred_de.csv, real_de.csv); by default "
    "only results.csv and agg_results.csv are kept."
)


@app.command()
def run(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    keep_celleval_artifacts: bool = typer.Option(
        False, "--keep-celleval-artifacts", help=KEEP_CELLEVAL_HELP
    ),
) -> None:
    """Run all configured baselines end-to-end and print the headline table."""
    specification = load_config(config)
    if keep_celleval_artifacts:
        specification.keep_celleval_artifacts = True
    results = run_benchmark(specification, config_path=str(config))
    typer.echo(
        _tables(
            add_common_subgroup(results),
            _headline(specification, results),
            list(CELL_EVAL_REPORT_METRICS),
        )
    )


@app.command()
def evaluate(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    predictions: Path = typer.Option(..., exists=True, dir_okay=False),
    compute: Path = typer.Option(..., exists=True, dir_okay=False),
    name: str = typer.Option(..., help="Model name used in the results directory"),
    means: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Parquet of predicted means (mean-only models, cell_level_model "
        "false): pseudobulk metrics use these, as for the baselines",
    ),
    keep_celleval_artifacts: bool = typer.Option(
        False, "--keep-celleval-artifacts", help=KEEP_CELLEVAL_HELP
    ),
) -> None:
    """Score external cell-level predictions (e.g. a foundation model)."""
    specification = load_config(config)
    if keep_celleval_artifacts:
        specification.keep_celleval_artifacts = True
    result = evaluate_external(
        specification,
        predictions,
        compute,
        name,
        config_path=str(config),
        means=means,
    )
    typer.echo(
        _tables(
            [result],
            _headline(specification, [result]),
            list(CELL_EVAL_REPORT_METRICS),
        )
    )


@app.command()
def report(
    results_dirs: list[Path] = typer.Argument(
        ...,
        exists=True,
        file_okay=False,
        help="Result directories, searched recursively (e.g. a baseline run "
        "and external-model runs)",
    ),
    metric: list[str] = typer.Option(
        list(HEADLINE_METRICS), help="Metrics to show (repeatable)"
    ),
    cell_eval_metric: list[str] = typer.Option(
        list(CELL_EVAL_REPORT_METRICS),
        help="cell-eval metrics to show (repeatable)",
    ),
    cell_eval: bool = typer.Option(
        True, "--cell-eval/--no-cell-eval", help="Show the cell-eval table"
    ),
    show_defined: bool = typer.Option(
        False, "--show-defined", help="Always show (defined/total) counts"
    ),
    interval: str = typer.Option(
        INTERVAL_PERTURBATION,
        help="perturbation: 95% CI from a bootstrap over perturbations "
        "stratified by split seed; seed_range: min-max of per-seed means",
    ),
    n_resamples: int = typer.Option(DEFAULT_N_RESAMPLES, min=1),
    allow_mixed: bool = typer.Option(False, "--allow-mixed", help=ALLOW_MIXED_HELP),
    by: str = typer.Option(BY_SUBGROUP, help=BY_HELP),
) -> None:
    """Summarise result artifacts: mean of per-seed means and an interval.

    The default interval is a 95% percentile interval from a bootstrap over
    perturbations, resampled within each split seed (10,000 resamples, fixed
    RNG seed). Several directories can be given (e.g. a baseline run and
    external-model runs). Only the newest run per (predictor, seed, split) is
    used, so a result found twice is counted once, and an ``all_common`` row
    compares predictors on a shared perturbation set. cell-eval metrics
    derived from predicted-cell DE are shown as ``n/c`` for mean-only
    predictors (``cell_level_model`` false). Results of different split
    types or fit sets, or the same predictor from several configurations,
    are refused unless ``--allow-mixed`` is given (then each setting gets its
    own table).
    """
    if interval not in INTERVALS:
        raise typer.BadParameter(f"--interval must be one of {INTERVALS}")
    if by not in GROUPINGS:
        raise typer.BadParameter(f"--by must be one of {GROUPINGS}")
    results = _load(results_dirs, allow_mixed)
    try:
        text = _tables(
            results,
            metric,
            cell_eval_metric if cell_eval else None,
            show_defined=show_defined,
            interval=interval,
            n_resamples=n_resamples,
            allow_mixed=allow_mixed,
            by=by,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(text)


def _load(results_dirs: list[Path], allow_mixed: bool = False) -> list[BenchmarkResult]:
    """Load result directories, keep one run per key, add all_common."""
    loaded = [r for directory in results_dirs for r in load_results(directory)]
    try:
        return add_common_subgroup(select_results(loaded, allow_mixed))
    except MixedResultsError as error:
        raise typer.BadParameter(str(error)) from error


COMPARE_METRICS = [
    "pearson_delta",
    "pearson_delta_top20de",
    "mse_top20de",
    "de_average_precision",
]


@app.command()
def compare(
    results_dirs: list[Path] = typer.Argument(
        ...,
        exists=True,
        file_okay=False,
        help="Result directories with both predictors (searched recursively)",
    ),
    a: str = typer.Option(..., "--a", help="Predictor A"),
    b: str = typer.Option(..., "--b", help="Predictor B"),
    metric: list[str] = typer.Option(
        COMPARE_METRICS, help="Metrics to compare (repeatable)"
    ),
    subgroup: list[str] | None = typer.Option(
        None, help="Subgroups to show (repeatable; default all)"
    ),
    n_resamples: int = typer.Option(DEFAULT_N_RESAMPLES, min=1),
    allow_mixed: bool = typer.Option(False, "--allow-mixed", help=ALLOW_MIXED_HELP),
    by: str = typer.Option(BY_SUBGROUP, help=BY_HELP),
    gene_bootstrap: bool = typer.Option(
        False,
        "--gene-bootstrap",
        help="Add a sensitivity interval that resamples target genes (a pair "
        "follows both of its genes) instead of perturbations",
    ),
) -> None:
    """Paired comparison A - B per perturbation, per subgroup.

    On the perturbations where both are defined: mean of per-seed mean
    differences, a 95% interval from a bootstrap over perturbations
    stratified by split seed, and win counts (lower is better for MSE/L2).
    """
    try:
        comparison = compare_predictors(
            _load(results_dirs, allow_mixed),
            a,
            b,
            metrics=metric,
            subgroups=subgroup or None,
            n_resamples=n_resamples,
            allow_mixed=allow_mixed,
            by=by,
            gene_bootstrap=gene_bootstrap,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(
        f"Paired difference {a} - {b} per perturbation: mean of per-seed mean "
        f"differences, 95% CI from {n_resamples:,} bootstrap resamples of "
        "perturbations stratified by split seed; per seed: mean difference in "
        "each split seed. Wins: pairs where each predictor is better (ties: "
        "equal values)."
        + (
            " Genes resampled: bootstrap over target genes, a pair weighted by "
            "the product of its genes' multiplicities (sensitivity analysis)."
            if gene_bootstrap
            else ""
        )
        + "\n"
        + format_comparison(comparison)
    )
