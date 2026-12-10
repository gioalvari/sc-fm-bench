"""Command line interface (``scfmbench``)."""

from pathlib import Path

import typer

from sc_fm_bench.configs import BenchmarkConfig, load_config
from sc_fm_bench.data.download import download_dataset
from sc_fm_bench.data.harmonize import SYNTHETIC_KEY
from sc_fm_bench.data.registry import DATASETS
from sc_fm_bench.logging import get_logger
from sc_fm_bench.metrics.ahlmann_eltze import AE_METRIC_COLUMNS
from sc_fm_bench.models.predictors import PREDICTORS
from sc_fm_bench.results import BenchmarkResult
from sc_fm_bench.runner import (
    CELL_EVAL_REPORT_METRICS,
    HEADLINE_METRICS,
    add_common_subgroup,
    evaluate_external,
    export_split,
    format_table,
    latest_results,
    load_raw,
    load_results,
    prepare,
    prepared_dir,
    run_benchmark,
    split_seed_for,
    summarize,
    summarize_cell_eval,
    write_prepared,
)

app = typer.Typer(
    help="Reproducible audit of single-cell foundation models for perturbation "
    "prediction.",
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
) -> str:
    """Render the per-subgroup table and, if requested, the cell-eval table."""
    text = format_table(summarize(results, metrics), show_defined=show_defined)
    if cell_eval_metrics:
        cell_eval = summarize_cell_eval(results, cell_eval_metrics)
        if not cell_eval.empty:
            text += f"\n\n{CELL_EVAL_TABLE_NOTE}\n" + format_table(cell_eval)
    return text


def _headline(config: BenchmarkConfig) -> list[str]:
    """Headline metrics, plus the Ahlmann-Eltze metrics when they are scored."""
    extra = list(AE_METRIC_COLUMNS) if config.ahlmann_eltze_metrics else []
    return [*extra, *HEADLINE_METRICS]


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
            _headline(specification),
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
        _tables([result], _headline(specification), list(CELL_EVAL_REPORT_METRICS))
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
) -> None:
    """Summarise result artifacts: mean and 95% bootstrap CI across seeds.

    Several directories can be given (e.g. a baseline run and external-model
    runs). Only the newest run per (predictor, seed, split) is used, so a
    result found twice is counted once, and an
    ``all_common`` row compares predictors on a shared perturbation set.
    cell-eval metrics derived from predicted-cell DE are shown as ``n/c`` for
    mean-only predictors (``cell_level_model`` false).
    """
    loaded = [r for directory in results_dirs for r in load_results(directory)]
    results = add_common_subgroup(latest_results(loaded))
    typer.echo(
        _tables(
            results,
            metric,
            cell_eval_metric if cell_eval else None,
            show_defined=show_defined,
        )
    )
