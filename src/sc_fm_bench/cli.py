"""Command line interface for configuration-led benchmark execution."""

import json
from pathlib import Path

import typer

from sc_fm_bench.configs import load_config
from sc_fm_bench.logging import get_logger
from sc_fm_bench.results import BenchmarkResult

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
