"""Tests for the command-line interface."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sc_fm_bench import cli
from sc_fm_bench.cli import app

runner = CliRunner()

SYNTHETIC_YAML = """
schema_version: "2"
dataset: synthetic
predictors: [additive, linear]
seeds: [0, 1, 2]
n_hvg: 40
n_top_de: 5
output_dir: {out}
prepared_dir: {prep}
"""


def write_config(tmp_path: Path) -> Path:
    """Write a synthetic config into ``tmp_path``."""
    path = tmp_path / "config.yaml"
    path.write_text(
        SYNTHETIC_YAML.format(out=tmp_path / "results", prep=tmp_path / "prepared"),
        encoding="utf-8",
    )
    return path


def test_list_commands() -> None:
    """Discovery commands list datasets and predictors."""
    datasets = runner.invoke(app, ["list-datasets"])
    assert datasets.exit_code == 0
    assert "norman2019" in datasets.output and "synthetic" in datasets.output
    predictors = runner.invoke(app, ["list-predictors"])
    assert predictors.exit_code == 0
    for name in ("no_change", "train_mean", "additive", "linear"):
        assert name in predictors.output


def test_prepare_run_report(tmp_path: Path) -> None:
    """prepare writes hand-off files; run and report print the table."""
    config = write_config(tmp_path)
    prepared = runner.invoke(app, ["prepare", "--config", str(config)])
    assert prepared.exit_code == 0, prepared.output
    assert list((tmp_path / "prepared" / "synthetic").glob("*/prepared.h5ad"))
    result = runner.invoke(
        app, ["run", "--config", str(config), "--keep-celleval-artifacts"]
    )
    assert result.exit_code == 0, result.output
    assert "pearson_delta_top20de" in result.output
    assert "| synthetic | linear | all_common |" in result.output
    report = runner.invoke(
        app, ["report", str(tmp_path / "results"), "--metric", "mse"]
    )
    assert report.exit_code == 0
    assert "| synthetic | linear | combo_seen2 |" in report.output
    assert "| synthetic | linear | all_common |" in report.output
    assert "mse" in report.output
    full = runner.invoke(
        app, ["report", str(tmp_path / "results"), "--show-defined", "--no-cell-eval"]
    )
    assert full.exit_code == 0
    assert "de_overlap_at_k" in full.output and "de_average_precision" in full.output
    assert "cell-eval (subgroup all)" not in full.output
    assert "stratified by split seed" in full.output
    ranged = runner.invoke(
        app,
        [
            "report",
            str(tmp_path / "results"),
            "--no-cell-eval",
            "--interval",
            "seed_range",
        ],
    )
    assert ranged.exit_code == 0 and "min, max of the per-seed means" in ranged.output
    bad = runner.invoke(app, ["report", str(tmp_path / "results"), "--interval", "x"])
    assert bad.exit_code != 0
    compared = runner.invoke(
        app,
        [
            "compare",
            str(tmp_path / "results"),
            "--a",
            "additive",
            "--b",
            "linear",
            "--n-resamples",
            "200",
        ],
    )
    assert compared.exit_code == 0, compared.output
    assert "| synthetic | all_common | pearson_delta |" in compared.output
    assert "mse_top20de (lower better)" in compared.output
    assert "per seed" in compared.output
    gene_level = runner.invoke(
        app,
        [
            "compare",
            str(tmp_path / "results"),
            "--a",
            "additive",
            "--b",
            "linear",
            "--metric",
            "pearson_delta",
            "--n-resamples",
            "100",
            "--gene-bootstrap",
            "--by",
            "fit_seen",
        ],
    )
    assert gene_level.exit_code == 0, gene_level.output
    assert "genes resampled" in gene_level.output
    missing = runner.invoke(
        app, ["compare", str(tmp_path / "results"), "--a", "nope", "--b", "linear"]
    )
    assert missing.exit_code != 0
    by_fit = runner.invoke(
        app,
        ["report", str(tmp_path / "results"), "--by", "fit_seen", "--no-cell-eval"],
    )
    assert by_fit.exit_code == 0, by_fit.output
    assert "_fit_seen" in by_fit.output
    bad_by = runner.invoke(app, ["report", str(tmp_path / "results"), "--by", "x"])
    assert bad_by.exit_code != 0
    unknown = runner.invoke(
        app, ["report", str(tmp_path / "results"), "--metric", "pearson_delt"]
    )
    assert unknown.exit_code != 0
    assert "Unknown metrics" in unknown.output
    # A train+val run of the same predictors in the same tree is refused
    # unless --allow-mixed, which shows each fit set in its own table.
    tv = tmp_path / "config_tv.yaml"
    tv.write_text(config.read_text() + "fit_on: train_val\n", encoding="utf-8")
    assert runner.invoke(app, ["run", "--config", str(tv)]).exit_code == 0
    refused = runner.invoke(app, ["report", str(tmp_path / "results")])
    assert refused.exit_code != 0
    assert "settings" in refused.output
    allowed = runner.invoke(
        app, ["report", str(tmp_path / "results"), "--allow-mixed", "--no-cell-eval"]
    )
    assert allowed.exit_code == 0, allowed.output
    assert "baselines fit on train_val" in allowed.output
    assert "baselines fit on train:" in allowed.output


def test_evaluate_command(tmp_path: Path) -> None:
    """evaluate scores an external prediction file."""
    import anndata as ad
    import pandas as pd

    from sc_fm_bench.configs import load_config
    from sc_fm_bench.runner import prepare

    config = write_config(tmp_path)
    prepared = prepare(load_config(config))
    labels = prepared.adata.obs["perturbation"].astype(str)
    keep = labels.isin(prepared.test_labels).to_numpy()
    predictions = tmp_path / "pred.h5ad"
    ad.AnnData(
        X=prepared.adata[keep].X,
        obs=pd.DataFrame({"perturbation": labels[keep].to_numpy()}),
        var=pd.DataFrame(index=prepared.adata.var_names),
    ).write_h5ad(predictions)
    sidecar = tmp_path / "compute.json"
    sidecar.write_text(json.dumps({"gpu_hours": 0.1}))
    result = runner.invoke(
        app,
        [
            "evaluate",
            "--config",
            str(config),
            "--predictions",
            str(predictions),
            "--compute",
            str(sidecar),
            "--name",
            "oracle",
            "--keep-celleval-artifacts",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "| synthetic | oracle | all |" in result.output


def test_export_split_and_combined_report(tmp_path: Path) -> None:
    """External predictions from an exported split are reported with baselines."""
    import anndata as ad
    import pandas as pd

    from sc_fm_bench.configs import load_config
    from sc_fm_bench.runner import load_results

    config = write_config(tmp_path)
    exported = tmp_path / "export"
    out = runner.invoke(
        app,
        [
            "export-split",
            "--config",
            str(config),
            "--seed",
            "0",
            "--out",
            str(exported),
        ],
    )
    assert out.exit_code == 0, out.output
    split = json.loads((exported / "split.json").read_text())
    cells = ad.read_h5ad(exported / "prepared.h5ad")
    assert split["split_seed"] == 1 and list(cells.var_names) == split["genes"]
    # Exporting again reuses the prepared cache.
    again = runner.invoke(
        app,
        [
            "export-split",
            "--config",
            str(config),
            "--seed",
            "0",
            "--out",
            str(exported),
        ],
    )
    assert again.exit_code == 0
    assert runner.invoke(app, ["run", "--config", str(config)]).exit_code == 0
    external = tmp_path / "external.yaml"
    external.write_text(
        config.read_text().replace(str(tmp_path / "results"), str(tmp_path / "ext"))
    )
    labels = cells.obs["perturbation"].astype(str)
    keep = labels.isin(split["test"]).to_numpy()
    predictions = tmp_path / "pred.h5ad"
    ad.AnnData(
        X=cells[keep].X,
        obs=pd.DataFrame({"perturbation": labels[keep].to_numpy()}),
        var=pd.DataFrame(index=cells.var_names),
    ).write_h5ad(predictions)
    sidecar = tmp_path / "compute.json"
    sidecar.write_text(
        json.dumps(
            {
                "seed": 0,
                "cell_level_model": False,
                "cpu_hours": 0.5,
                "package_versions": {"torch": "0.0"},
            }
        )
    )
    evaluated = runner.invoke(
        app,
        [
            "evaluate",
            "--config",
            str(external),
            "--predictions",
            str(predictions),
            "--compute",
            str(sidecar),
            "--name",
            "oracle",
        ],
    )
    assert evaluated.exit_code == 0, evaluated.output
    (result,) = load_results(tmp_path / "ext")
    assert result.compute.cpu_hours == 0.5
    assert result.compute.model_package_versions == {"torch": "0.0"}
    assert not result.cell_level_model
    assert load_config(external).output_dir == tmp_path / "ext"
    results, ext = str(tmp_path / "results"), str(tmp_path / "ext")
    report = runner.invoke(app, ["report", results, ext, results])
    assert report.exit_code == 0, report.output
    assert "| synthetic | oracle | all_common |" in report.output
    oracle_all = [
        line for line in report.output.splitlines() if "| oracle | all |" in line
    ]
    assert oracle_all and oracle_all[0].split("|")[5].strip() == "1"
    linear_all = [
        line for line in report.output.splitlines() if "| linear | all |" in line
    ]
    assert linear_all[0].split("|")[5].strip() == "3"


def test_download_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """download delegates to the downloader and rejects unknown keys."""
    monkeypatch.setattr(cli, "download_dataset", lambda key: tmp_path / key)
    ok = runner.invoke(app, ["download", "norman2019"])
    assert ok.exit_code == 0 and "norman2019" in ok.output
    bad = runner.invoke(app, ["download", "nope"])
    assert bad.exit_code != 0
