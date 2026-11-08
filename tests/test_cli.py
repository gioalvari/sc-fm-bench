"""Tests for command-line configuration and reporting workflows."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sc_fm_bench.cli import app

runner = CliRunner()


def test_list_tasks_lists_registered_tasks() -> None:
    """The task discovery command exposes all supported task identifiers."""
    result = runner.invoke(app, ["list-tasks"])
    assert result.exit_code == 0
    assert "annotation" in result.output
    assert "integration" in result.output
    assert "perturbation" in result.output


def test_run_and_report_write_pending_versioned_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid config creates result artifacts that the report command can read."""
    config = tmp_path / "run.yaml"
    config.write_text(
        "task: annotation\ndataset: synthetic\nmodel: pca\nseeds: [0, 1, 2]\n"
        "split:\n  group_key: donor_id\n  n_splits: 2\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["run", "--config", str(config)])
    assert result.exit_code == 0
    artifact = Path("results/annotation-pca-0.json")
    assert json.loads(artifact.read_text(encoding="utf-8"))["schema_version"] == "1"
    report = runner.invoke(app, ["report", str(artifact)])
    assert report.exit_code == 0
    assert '"task": "annotation"' in report.output
