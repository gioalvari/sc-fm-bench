"""End-to-end tests of the runner on the synthetic dataset."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sc_fm_bench import runner
from sc_fm_bench.configs import BenchmarkConfig, PredictorSpec


def test_prepare_writes_and_reuses_cache(synthetic_config: BenchmarkConfig) -> None:
    """Prepared data is split, gene-selected and cached for external models."""
    prepared = runner.prepare(synthetic_config)
    directory = runner.prepared_dir(synthetic_config, 1)
    assert (directory / runner.PREPARED_H5AD).is_file()
    payload = json.loads((directory / runner.SPLIT_JSON).read_text())
    assert payload["test"] == prepared.test_labels
    assert len(prepared.genes) == 40
    assert set(prepared.test_truth.index) == set(prepared.split.test)
    assert "control" not in prepared.train_means.index
    assert set(prepared.top_de) == set(prepared.split.test)
    obs = prepared.adata.obs
    assert set(obs.loc[obs["perturbation"] == "control", "split"]) == {"train"}
    cached = runner.prepare(synthetic_config)
    assert cached.genes == prepared.genes
    pd.testing.assert_frame_equal(cached.test_truth, prepared.test_truth)


def test_fit_on_controls_training_pseudobulks(
    synthetic_config: BenchmarkConfig,
) -> None:
    """Validation perturbations are fitted on only with fit_on='train_val'."""
    both = runner.prepare(synthetic_config)
    assert set(both.split.val) <= set(both.train_means.index)
    train_only = runner.prepare(synthetic_config.model_copy(update={"fit_on": "train"}))
    assert not set(train_only.split.val) & set(train_only.train_means.index)
    assert set(train_only.train_means.index) == set(train_only.split.train) - {
        "control"
    }


def test_run_benchmark_writes_results(synthetic_config: BenchmarkConfig) -> None:
    """All predictors x seeds produce JSON + parquet; report aggregates them."""
    results = runner.run_benchmark(synthetic_config, config_path="cfg.yaml")
    assert len(results) == 12
    additive = [r for r in results if r.predictor == "additive"][0]
    assert additive.metrics["all"]["pearson_delta"] is not None
    assert additive.n_perturbations["all"] == sum(
        v for k, v in additive.n_perturbations.items() if k != "all"
    )
    assert additive.compute.fit_seconds is not None
    frame = pd.read_parquet(str(additive.per_perturbation_path))
    assert {"subgroup", "pearson_delta", "centroid_accuracy"} <= set(frame.columns)
    loaded = runner.load_results(synthetic_config.output_dir)
    assert len(loaded) == 12
    summary = runner.summarize(loaded, n_resamples=50)
    row = summary[
        (summary.predictor == "linear")
        & (summary.subgroup == "all")
        & (summary.metric == "pearson_delta")
    ].iloc[0]
    assert row.n_seeds == 3
    assert row.ci_low <= row["mean"] <= row.ci_high
    table = runner.format_table(summary)
    assert "| synthetic | linear | all |" in table
    additive_all = [line for line in table.splitlines() if "| additive | all |" in line]
    assert additive_all and "/26)" in additive_all[0]
    assert additive.n_defined["all"]["pearson_delta"] < 26


def test_vary_with_seed_uses_run_seed_as_split_seed(
    synthetic_config: BenchmarkConfig,
) -> None:
    """With vary_with_seed each run seed defines its own GEARS split."""
    config = synthetic_config.model_copy(
        update={
            "split": synthetic_config.split.model_copy(update={"vary_with_seed": True}),
            "predictors": [PredictorSpec(name="additive")],
        }
    )
    results = runner.run_benchmark(config)
    assert [r.split_seed for r in results] == [0, 1, 2]


def _write_predictions(prepared: runner.PreparedData, path: Path) -> None:
    labels = prepared.adata.obs["perturbation"].astype(str)
    keep = labels.isin(prepared.test_labels).to_numpy()
    real = prepared.adata[keep]
    ad.AnnData(
        X=real.X,
        obs=pd.DataFrame({"perturbation": labels[keep].to_numpy()}),
        var=pd.DataFrame(index=real.var_names),
    ).write_h5ad(path)


def test_evaluate_external_perfect_predictions(
    synthetic_config: BenchmarkConfig, tmp_path: Path
) -> None:
    """Ground truth submitted as predictions scores Pearson delta of one."""
    pytest.importorskip("cell_eval")
    config = synthetic_config.model_copy(update={"run_cell_eval": True})
    prepared = runner.prepare(config)
    predictions = tmp_path / "pred.h5ad"
    _write_predictions(prepared, predictions)
    sidecar = tmp_path / "compute.json"
    sidecar.write_text(
        json.dumps(
            {
                "model": "oracle",
                "seed": 0,
                "gpu_hours": 1.5,
                "n_parameters": 10,
                "finetune_budget": {"epochs": 1},
            }
        )
    )
    result = runner.evaluate_external(config, predictions, sidecar, "oracle")
    assert result.source == "external"
    assert result.compute.gpu_hours == 1.5
    assert result.metrics["all"]["pearson_delta"] == pytest.approx(1.0)
    assert result.metrics["all"]["centroid_accuracy"] == pytest.approx(1.0)
    assert result.cell_eval


def test_external_predictions_are_validated(
    synthetic_config: BenchmarkConfig, tmp_path: Path
) -> None:
    """Missing labels, genes or test perturbations are rejected."""
    prepared = runner.prepare(synthetic_config)
    genes = prepared.genes
    no_col = ad.AnnData(X=np.zeros((1, len(genes))), var=pd.DataFrame(index=genes))
    with pytest.raises(ValueError, match="obs"):
        runner.pseudobulk_predictions(no_col, prepared)
    obs = pd.DataFrame({"perturbation": [prepared.test_labels[0]]})
    few_genes = ad.AnnData(
        X=np.zeros((1, 2)), obs=obs, var=pd.DataFrame(index=genes[:2])
    )
    with pytest.raises(ValueError, match="prepared genes"):
        runner.pseudobulk_predictions(few_genes, prepared)
    partial = ad.AnnData(
        X=np.zeros((1, len(genes))), obs=obs, var=pd.DataFrame(index=genes)
    )
    with pytest.raises(ValueError, match="test perturbations"):
        runner.pseudobulk_predictions(partial, prepared)


def test_cell_eval_failure_is_recorded(
    synthetic_config: BenchmarkConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing cell-eval run is noted instead of aborting the benchmark."""

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "run_cell_eval", fail)
    config = synthetic_config.model_copy(update={"run_cell_eval": True})
    prepared = runner.prepare(config)
    result = runner.run_predictor(config, prepared, PredictorSpec(name="additive"), 0)
    assert result.cell_eval == {}
    assert any("cell-eval failed" in note for note in result.notes)


def test_cell_eval_summary_variants() -> None:
    """Aggregated cell-eval tables are flattened to their mean row."""
    with_stat = pd.DataFrame(
        {"statistic": ["count", "mean"], "a": [3.0, 0.5], "b": ["x", "y"]}
    )
    assert runner._cell_eval_summary(with_stat) == {"a": 0.5}
    assert runner._cell_eval_summary(pd.DataFrame({"statistic": ["count"]})) == {}
    single = pd.DataFrame({"a": [float("nan")]})
    assert runner._cell_eval_summary(single) == {"a": None}
    assert runner._cell_eval_summary(pd.DataFrame({"a": [1.0, 2.0]})) == {}


def test_summarize_handles_empty_and_single_seed(tmp_path: Path) -> None:
    """Empty input yields an empty table; load_results skips foreign JSON."""
    (tmp_path / "other.json").write_text("{}")
    assert runner.load_results(tmp_path) == []
    empty = runner.summarize([])
    assert empty.empty
    assert runner.format_table(empty) == "No results found."
