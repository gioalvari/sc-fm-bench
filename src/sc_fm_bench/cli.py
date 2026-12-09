"""Command line interface for configuration-led benchmark execution."""

import json
from pathlib import Path

import typer

from sc_fm_bench.configs import load_config
from sc_fm_bench.logging import get_logger
from sc_fm_bench.metrics.predictions import prediction_scores, read_predictions
from sc_fm_bench.results import BenchmarkResult
from sc_fm_bench.tasks.export import export_annotation_split_file

app = typer.Typer(help="Leakage-aware single-cell foundation-model benchmarking.")
logger = get_logger(__name__)
TASKS = ("annotation", "integration", "perturbation")


@app.command("list-tasks")
def list_tasks() -> None:
    """List supported benchmark tasks."""
    typer.echo("\n".join(TASKS))


@app.command()
def run(config: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Validate a configuration and write a versioned pending-result artifact."""
    specification = load_config(config)
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    for seed in specification.seeds:
        result = BenchmarkResult(
            task=specification.task,
            dataset=specification.dataset,
            model=specification.model,
            seed=seed,
            config_path=str(config),
            metrics={},
            notes=[
                "Execution adapters are intentionally not implemented in the scaffold."
            ],
        )
        output_path = (
            output_dir / f"{specification.task}-{specification.model}-{seed}.json"
        )
        output_path.write_text(
            result.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        logger.info("Wrote pending result artifact: %s", output_path)


@app.command()
def report(result: Path = typer.Argument(..., exists=True, dir_okay=False)) -> None:
    """Render a concise, truthful JSON result summary."""
    artifact = BenchmarkResult.model_validate_json(result.read_text(encoding="utf-8"))
    typer.echo(json.dumps(artifact.model_dump(), indent=2))


@app.command("export-split")
def export_split(
    input_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    output: Path = typer.Argument(...),
    group_key: str = typer.Option("donor_id"),
    obs_id_key: str | None = typer.Option(None),
    n_splits: int = typer.Option(5, min=3),
    test_fold: int = typer.Option(0, min=0),
    validation_fold: int = typer.Option(1, min=0),
) -> None:
    """Export donor/study-disjoint annotation assignments for external trainers."""
    assignments = export_annotation_split_file(
        input_path,
        output,
        group_key=group_key,
        obs_id_key=obs_id_key,
        n_splits=n_splits,
        test_fold=test_fold,
        validation_fold=validation_fold,
    )
    typer.echo(f"Wrote {len(assignments)} split assignments to {output}")


@app.command("score-predictions")
def score_predictions(
    path: Path = typer.Argument(..., exists=True, dir_okay=False),
    n_resamples: int = typer.Option(1_000, min=1),
    seed: int = typer.Option(0),
) -> None:
    """Compute annotation metrics and bootstrap CIs from prediction artifacts."""
    typer.echo(
        json.dumps(
            prediction_scores(read_predictions(str(path)), n_resamples, seed), indent=2
        )
    )
