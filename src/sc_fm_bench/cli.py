"""Command line interface (``scfmbench``)."""

from pathlib import Path

import typer

from sc_fm_bench.configs import load_config
from sc_fm_bench.data.download import download_dataset
from sc_fm_bench.data.harmonize import SYNTHETIC_KEY
from sc_fm_bench.data.registry import DATASETS
from sc_fm_bench.logging import get_logger
from sc_fm_bench.models.predictors import PREDICTORS
from sc_fm_bench.runner import (
    HEADLINE_METRICS,
    add_common_subgroup,
    evaluate_external,
    format_table,
    latest_results,
    load_raw,
    load_results,
    prepare,
    prepared_dir,
    run_benchmark,
    split_seed_for,
    summarize,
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
    typer.echo(format_table(summarize(add_common_subgroup(results))))


@app.command()
def evaluate(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    predictions: Path = typer.Option(..., exists=True, dir_okay=False),
    compute: Path = typer.Option(..., exists=True, dir_okay=False),
    name: str = typer.Option(..., help="Model name used in the results directory"),
    keep_celleval_artifacts: bool = typer.Option(
        False, "--keep-celleval-artifacts", help=KEEP_CELLEVAL_HELP
    ),
) -> None:
    """Score external cell-level predictions (e.g. a foundation model)."""
    specification = load_config(config)
    if keep_celleval_artifacts:
        specification.keep_celleval_artifacts = True
    result = evaluate_external(
        specification, predictions, compute, name, config_path=str(config)
    )
    typer.echo(format_table(summarize([result])))


@app.command()
def report(
    results_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    metric: list[str] = typer.Option(
        list(HEADLINE_METRICS), help="Metrics to show (repeatable)"
    ),
) -> None:
    """Summarise result artifacts: mean and 95% bootstrap CI across seeds.

    Only the newest run per (predictor, seed, split) is used, and an
    ``all_common`` row compares predictors on a shared perturbation set.
    """
    results = add_common_subgroup(latest_results(load_results(results_dir)))
    typer.echo(format_table(summarize(results, metric)))
