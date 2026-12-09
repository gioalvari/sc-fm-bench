"""Scaling-result aggregation and simple visual reporting."""

from pathlib import Path

import matplotlib.pyplot as plt
import typer

from scfm_finetune.schema import FineTuneMetrics

app = typer.Typer(help="Generate scaling summaries from fine-tune metrics JSON files.")


def generate_scaling_report(metrics_paths: list[Path], output_dir: Path) -> str:
    """Write Markdown and PNG scaling summaries with speedup and efficiency."""
    metrics = [
        FineTuneMetrics.model_validate_json(path.read_text(encoding="utf-8"))
        for path in metrics_paths
    ]
    rates = {
        item.world_size: sum(step.samples_per_second for step in item.steps)
        / len(item.steps)
        for item in metrics
    }
    baseline = rates[1]
    rows = [
        (world_size, rate, rate / baseline, rate / baseline / world_size)
        for world_size, rate in sorted(rates.items())
    ]
    markdown = (
        "| GPUs | samples/s | speedup | efficiency |\n| ---: | ---: | ---: | ---: |\n"
        + "\n".join(
            f"| {world} | {rate:.2f} | {speedup:.2f} | {efficiency:.2%} |"
            for world, rate, speedup, efficiency in rows
        )
        + "\n"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scaling.md").write_text(markdown, encoding="utf-8")
    plt.figure()
    plt.plot(
        [row[0] for row in rows], [row[2] for row in rows], marker="o", label="measured"
    )
    plt.plot(
        [row[0] for row in rows],
        [row[0] for row in rows],
        linestyle="--",
        label="ideal",
    )
    plt.xlabel("GPU world size")
    plt.ylabel("Speedup vs 1 GPU")
    plt.legend()
    plt.savefig(output_dir / "scaling.png", bbox_inches="tight")
    plt.close()
    return markdown


@app.command()
def main(
    metrics: list[Path] = typer.Argument(...),
    output_dir: Path = typer.Option(Path("results/finetune/report")),
) -> None:
    """Render a report from one metrics JSON per requested world size."""
    typer.echo(generate_scaling_report(metrics, output_dir))
