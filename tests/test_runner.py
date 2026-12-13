"""End-to-end tests of the runner on the synthetic dataset."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sc_fm_bench import compute, runner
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
    both = runner.prepare(synthetic_config.model_copy(update={"fit_on": "train_val"}))
    assert set(both.split.val) <= set(both.train_means.index)
    train_only = runner.prepare(synthetic_config)
    assert synthetic_config.fit_on == "train"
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
    assert additive_all and "/78)" in additive_all[0]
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
                "training_seed": 7,
                "train_git_commit": "abc123-dirty",
                "gpu_hours": 1.5,
                "n_parameters": 10,
                "finetune_budget": {"epochs": 1},
            }
        )
    )
    result = runner.evaluate_external(config, predictions, sidecar, "oracle")
    assert result.source == "external"
    assert result.compute.gpu_hours == 1.5
    assert result.compute.extra["training_seed"] == 7
    assert result.compute.extra["train_git_commit"] == "abc123-dirty"
    assert result.fit_on == config.fit_on
    assert result.metrics["all"]["pearson_delta"] == pytest.approx(1.0)
    assert result.metrics["all"]["centroid_accuracy"] == pytest.approx(1.0)
    assert result.cell_eval
    assert result.cell_level_model
    assert result.metrics["all"]["de_overlap_at_k"] is not None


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


def test_run_benchmark_records_cpu_time(
    synthetic_config: BenchmarkConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fit, predict and preparation CPU time are recorded for baselines."""
    clock = iter(float(tick) for tick in range(10_000))
    monkeypatch.setattr(compute, "process_cpu_seconds", lambda: next(clock))
    config = synthetic_config.model_copy(update={"run_cell_eval": False})
    results = runner.run_benchmark(config)
    for result in results:
        record = result.compute
        # Each timed block reads the fake clock twice: start and end, 1 s apart.
        assert record.fit_cpu_seconds == 1.0
        assert record.predict_cpu_seconds == 1.0
        assert record.prepare_cpu_seconds == 1.0
        assert record.cpu_hours == pytest.approx(2.0 / compute.SECONDS_PER_HOUR)
    reloaded = runner.load_results(config.output_dir)
    assert {r.compute.fit_cpu_seconds for r in reloaded} == {1.0}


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


def test_runs_never_overwrite_and_report_uses_latest(
    synthetic_config: BenchmarkConfig,
) -> None:
    """Each run gets its own directory; summaries keep the newest run only."""
    config = synthetic_config.model_copy(
        update={"predictors": [PredictorSpec(name="additive")]}
    )
    first = runner.run_benchmark(config)
    second = runner.run_benchmark(config)
    assert first[0].run_id != second[0].run_id
    assert first[0].config_hash == second[0].config_hash
    run_dirs = sorted((config.output_dir / "synthetic").iterdir())
    assert len(run_dirs) == 2
    assert (run_dirs[0] / "additive" / "seed0_split1.json").is_file()
    loaded = runner.load_results(config.output_dir)
    assert len(loaded) == 6
    latest = runner.latest_results(loaded)
    assert {r.run_id for r in latest} == {second[0].run_id}
    summary = runner.summarize(loaded, n_resamples=20)
    assert summary["n_seeds"].max() == 3


def test_run_id_and_config_hash(synthetic_config: BenchmarkConfig) -> None:
    """Run ids embed a timestamp and config hash and get a suffix on clashes."""
    from datetime import UTC, datetime

    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    digest = runner.config_hash(synthetic_config)
    run_id = runner.new_run_id(synthetic_config, now)
    assert run_id == f"20260102T030405Z_{digest}"
    (synthetic_config.output_dir / "synthetic" / run_id).mkdir(parents=True)
    assert runner.new_run_id(synthetic_config, now) == f"{run_id}-2"
    moved = synthetic_config.model_copy(update={"output_dir": Path("elsewhere")})
    assert runner.config_hash(moved) == digest
    other = synthetic_config.model_copy(update={"n_hvg": 30})
    assert runner.config_hash(other) != digest


def test_all_common_restricts_to_shared_defined_set(
    synthetic_config: BenchmarkConfig, tmp_path: Path
) -> None:
    """all_common averages every predictor over the same perturbations."""
    results = runner.run_benchmark(synthetic_config)
    moved = tmp_path / "moved"
    import shutil

    shutil.copytree(synthetic_config.output_dir, moved)
    loaded = runner.load_results(moved)
    assert all(str(moved) in str(r.per_perturbation_path) for r in loaded)
    common = runner.add_common_subgroup(loaded)
    metric = "pearson_delta"
    frames = {
        (r.predictor, r.seed): pd.read_parquet(str(r.per_perturbation_path))
        for r in results
    }
    defined = [
        set(f.index[f[metric].notna()])
        for f in frames.values()
        if f[metric].notna().any()
    ]
    shared = sorted(set.intersection(*defined))
    for result in common:
        frame = frames[(result.predictor, result.seed)]
        value = result.metrics["all_common"][metric]
        if frame[metric].notna().any():
            assert value == pytest.approx(frame.loc[shared, metric].mean())
            assert result.n_defined["all_common"][metric] == len(shared)
        else:
            assert value is None
            assert result.n_defined["all_common"][metric] == 0
        assert result.n_perturbations["all_common"] == result.n_perturbations["all"]
    no_change = [r for r in common if r.predictor == "no_change"][0]
    assert no_change.metrics["all_common"]["mse"] is not None
    missing = results[0].model_copy(update={"per_perturbation_path": None})
    assert "all_common" not in runner.add_common_subgroup([missing])[0].metrics


def test_cell_eval_artifacts_are_pruned(
    synthetic_config: BenchmarkConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only results.csv/agg_results.csv survive unless artifacts are kept."""
    seen: list[dict[str, object]] = []

    def fake_cell_eval(
        adata_pred: ad.AnnData, adata_real: ad.AnnData, outdir: Path, **kwargs: object
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        seen.append(kwargs)
        outdir.mkdir(parents=True, exist_ok=True)
        for name in ("results.csv", "agg_results.csv", "pred_de.csv", "real_de.csv"):
            (outdir / name).write_text("x\n")
        agg = pd.DataFrame({"statistic": ["mean"], "overlap_at_N": [0.5]})
        return pd.DataFrame(), agg

    monkeypatch.setattr(runner, "run_cell_eval", fake_cell_eval)
    spec = PredictorSpec(name="additive")
    for keep in (False, True):
        config = synthetic_config.model_copy(
            update={"run_cell_eval": True, "keep_celleval_artifacts": keep}
        )
        prepared = runner.prepare(config)
        result = runner.run_predictor(config, prepared, spec, 0, run_id=f"r{keep}")
        assert result.cell_eval == {"overlap_at_N": 0.5}
        outdir = (
            config.output_dir
            / "synthetic"
            / f"r{keep}"
            / "additive"
            / "seed0_split1_cell_eval"
        )
        names = {p.name for p in outdir.iterdir()}
        expected = {"results.csv", "agg_results.csv"}
        assert names == (
            expected | {"pred_de.csv", "real_de.csv"} if keep else expected
        )
    assert runner.prune_cell_eval_dir(synthetic_config.output_dir / "missing") == 0
    # The real DE cache lives with the prepared data, outside the pruned outdir.
    assert seen[0]["real_de_cache"] == runner.real_de_cache_path(synthetic_config, 1)
    assert seen[0]["densify"] is True


def test_gears_compat_excludes_perturbations(
    synthetic_config: BenchmarkConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Excluded perturbations are dropped from cells, split.json and targets."""
    from sc_fm_bench.tasks.split_gears import GearsCompat

    compat = GearsCompat(excluded_genes=frozenset({"TG00"}))
    monkeypatch.setitem(runner.GEARS_COMPAT, "synthetic", compat)
    prepared = runner.prepare(synthetic_config)
    directory = runner.prepared_dir(synthetic_config, 1)
    assert directory.name.endswith("_gearscompat")
    excluded = prepared.split.excluded
    assert excluded and all("TG00" in label.split("+") for label in excluded)
    labels = set(prepared.adata.obs["perturbation"].astype(str))
    assert not labels & set(excluded)
    payload = json.loads((directory / runner.SPLIT_JSON).read_text())
    assert payload["excluded"] == excluded
    cached = runner.prepare(synthetic_config)
    assert cached.split.excluded == excluded
    off = synthetic_config.model_copy(
        update={
            "split": synthetic_config.split.model_copy(update={"gears_compat": False})
        }
    )
    assert runner.gears_compat_for(off) is None
    assert not runner.prepared_dir(off, 1).name.endswith("_gearscompat")


def test_de_recovery_uses_cached_real_de(
    synthetic_config: BenchmarkConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real DE is computed once per split, cached with prepared data, and scored."""
    pytest.importorskip("pdex")
    calls: list[Path | None] = []
    original = runner.real_de_table

    def counting(adata: ad.AnnData, **kwargs: object) -> pd.DataFrame:
        cache = kwargs.get("cache")
        calls.append(cache if isinstance(cache, Path) else None)
        return original(adata, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(runner, "real_de_table", counting)
    results = runner.run_benchmark(synthetic_config)
    assert len(calls) == 1
    cache = runner.real_de_cache_path(synthetic_config, 1)
    assert calls[0] == cache and cache.is_file()
    assert cache.parent == runner.prepared_dir(synthetic_config, 1)
    by_name = {r.predictor: r for r in results if r.seed == 0}
    assert all(not r.cell_level_model for r in results)
    additive = by_name["additive"].metrics["all"]
    assert 0.0 <= additive["de_overlap_at_k"] <= 1.0
    assert 0.0 <= additive["de_average_precision"] <= 1.0
    assert by_name["no_change"].metrics["all"]["de_overlap_at_k"] is None
    frame = pd.read_parquet(str(by_name["linear"].per_perturbation_path))
    assert {"de_n_real", "de_overlap_at_k", "de_average_precision"} <= set(
        frame.columns
    )
    summary = runner.summarize(results, n_resamples=20)
    assert "de_overlap_at_k" in set(summary["metric"])


def test_de_recovery_failure_and_opt_out(
    synthetic_config: BenchmarkConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A DE failure is noted once per split; run_de_recovery=False skips it."""

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no pdex")

    monkeypatch.setattr(runner, "real_de_table", fail)
    prepared = runner.prepare(synthetic_config)
    spec = PredictorSpec(name="additive")
    for _ in range(2):
        result = runner.run_predictor(synthetic_config, prepared, spec, 0)
        assert any("DE recovery failed" in note for note in result.notes)
        assert "de_overlap_at_k" not in result.metrics["all"]
    off = synthetic_config.model_copy(update={"run_de_recovery": False})
    fresh = runner.prepare(off)
    result = runner.run_predictor(off, fresh, spec, 0)
    assert result.notes == []
    assert "de_overlap_at_k" not in result.metrics["all"]


def test_cell_eval_table_marks_pred_de_metrics(
    synthetic_config: BenchmarkConfig,
) -> None:
    """Predicted-cell DE metrics are n/c for mean-only predictors only."""
    assert runner.is_pred_de_metric("de_nsig_counts_pred")
    assert runner.is_pred_de_metric("overlap_at_N")
    assert runner.is_pred_de_metric("pr_auc")
    assert not runner.is_pred_de_metric("de_nsig_counts_real")
    assert not runner.is_pred_de_metric("pearson_edistance")
    config = synthetic_config.model_copy(
        update={"predictors": [PredictorSpec(name="additive")], "seeds": [0]}
    )
    base = runner.run_benchmark(config)[0]
    values = {"de_nsig_counts_real": 5.0, "de_nsig_counts_pred": 9.0}
    mean_only = base.model_copy(update={"cell_eval": values})
    cells = base.model_copy(
        update={
            "cell_eval": values,
            "predictor": "fm",
            "source": "external",
            "cell_level_model": True,
        }
    )
    metrics = ["de_nsig_counts_real", "de_nsig_counts_pred"]
    summary = runner.summarize_cell_eval([mean_only, cells], metrics)
    table = runner.format_table(summary)
    additive = [line for line in table.splitlines() if "| additive |" in line][0]
    fm = [line for line in table.splitlines() if "| fm |" in line][0]
    assert additive.endswith("| n/c | 5.000 |")
    assert fm.endswith("| 9.000 | 5.000 |")
    assert runner.summarize_cell_eval([base]).empty
    shown = runner.format_table(runner.summarize([base]), show_defined=True)
    assert shown.splitlines()[0].startswith("Split gears_simulation")
    assert "/" in shown.splitlines()[3]


def test_defined_counts_sum_over_seeds_with_varying_splits() -> None:
    """Different split sizes per seed are not mistaken for undefined values."""
    from sc_fm_bench.results import BenchmarkResult, ComputeRecord

    def result(seed: int, n: int, defined: int) -> BenchmarkResult:
        return BenchmarkResult(
            dataset="d",
            predictor="p",
            source="baseline",
            seed=seed,
            split_seed=seed,
            split_type="gears_simulation",
            n_genes=5,
            metrics={"all": {"m": 0.5 + seed / 10}},
            n_perturbations={"all": n},
            n_defined={"all": {"m": defined}},
            compute=ComputeRecord(python_version="3.11", platform="test"),
        )

    full = runner.summarize([result(1, 10, 10), result(2, 12, 12)], ["m"], 10)
    last = runner.format_table(full).splitlines()[-1]
    assert "| 22 (10-12) | 2 |" in last
    assert "(" not in last.split("|")[-2]
    assert "(22/22)" in runner.format_table(full, show_defined=True)
    partial = runner.summarize([result(1, 10, 9), result(2, 12, 12)], ["m"], 10)
    assert "(21/22)" in runner.format_table(partial)


def test_evaluate_external_scores_predicted_means(
    synthetic_config: BenchmarkConfig, tmp_path: Path
) -> None:
    """Mean-only models are scored on their means, like the baselines."""
    from sc_fm_bench.models.cells import synthesize_cells

    prepared = runner.prepare(synthetic_config)
    shift = np.linspace(-0.5, 0.5, len(prepared.genes))
    means = prepared.test_truth.loc[prepared.test_labels, prepared.genes] + shift
    means_path = tmp_path / "means.parquet"
    means.to_parquet(means_path)
    cells = synthesize_cells(
        means,
        runner._control_cells(prepared),
        prepared.control_mean,
        5,
        np.random.default_rng(0),
    )
    predictions = tmp_path / "pred.h5ad"
    cells.write_h5ad(predictions)
    sidecar = tmp_path / "compute.json"
    sidecar.write_text(json.dumps({"seed": 0, "cell_level_model": False}))
    result = runner.evaluate_external(
        synthetic_config, predictions, sidecar, "mean_model", means=means_path
    )
    expected = runner.score_predictions(prepared, means)
    assert result.metrics["all"]["mse"] == pytest.approx(expected["mse"].mean())
    assert result.compute.extra["scored_on"] == "predicted_means"
    on_cells = runner.evaluate_external(synthetic_config, predictions, sidecar, "c")
    assert on_cells.compute.extra["scored_on"] == "cell_pseudobulk"
    assert on_cells.metrics["all"]["mse"] != pytest.approx(expected["mse"].mean())
    cell_level = tmp_path / "cell_level.json"
    cell_level.write_text(json.dumps({"seed": 0}))
    with pytest.raises(ValueError, match="cell_level_model"):
        runner.evaluate_external(
            synthetic_config, predictions, cell_level, "x", means=means_path
        )
    bad = tmp_path / "bad.parquet"
    means.iloc[:, :2].to_parquet(bad)
    with pytest.raises(ValueError, match="genes"):
        runner.load_predicted_means(bad, prepared)
    means.iloc[:1].to_parquet(bad)
    with pytest.raises(ValueError, match="test perturbations"):
        runner.load_predicted_means(bad, prepared)
    nonfinite = means.copy()
    nonfinite.iloc[0, 0] = np.nan
    nonfinite.to_parquet(bad)
    with pytest.raises(ValueError, match="non-finite"):
        runner.load_predicted_means(bad, prepared)


@pytest.fixture()
def ae_config(synthetic_config: BenchmarkConfig) -> BenchmarkConfig:
    """Synthetic config with the Ahlmann-Eltze split and metrics."""
    return BenchmarkConfig.model_validate(
        {
            **synthetic_config.model_dump(),
            "split": {"type": "ahlmann_eltze_double", "vary_with_seed": True},
            "seeds": [1, 2, 3],
            "predictors": ["no_change", "additive"],
            "gene_selection": "top_control_mean",
            "n_hvg": 20,
            "ahlmann_eltze_metrics": True,
            "ahlmann_eltze_n_genes": 20,
            "run_de_recovery": False,
        }
    )


def test_ahlmann_eltze_protocol_end_to_end(ae_config: BenchmarkConfig) -> None:
    """Held-out doubles are scored with the paper's metrics per split seed."""
    results = runner.run_benchmark(ae_config)
    assert {r.split_seed for r in results} == {1, 2, 3}
    for result in results:
        assert result.split_type == "ahlmann_eltze_double"
        assert set(result.n_perturbations) == {"all", "ae_test", "ae_val"}
    by_name = {r.predictor: r for r in results if r.seed == 1}
    additive = by_name["additive"].metrics["all"]
    no_change = by_name["no_change"].metrics["all"]
    assert additive["ae_l2"] is not None and no_change["ae_l2"] is not None
    assert additive["ae_l2"] < no_change["ae_l2"]
    assert no_change["ae_pearson_delta"] is None
    prepared = runner.prepare(ae_config, 1)
    assert prepared.split.val == []
    assert all("+" in label for label in prepared.split.test)
    singles = {label for label in prepared.train_means.index if "+" not in label}
    assert len(singles) == 16
    directory = runner.prepared_dir(ae_config, 1)
    assert directory.name == "ahlmann_eltze_double_seed1_topmean20"
    payload = json.loads((directory / runner.SPLIT_JSON).read_text())
    assert payload["split_type"] == "ahlmann_eltze_double"
    assert set(payload["test_subgroup"].values()) == {"ae_test", "ae_val"}


def test_ahlmann_eltze_compat_and_gene_selection(
    ae_config: BenchmarkConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AE_COMPAT is used for the AE split; top-mean genes come from control."""
    from sc_fm_bench.tasks.split_gears import GearsCompat

    monkeypatch.setitem(
        runner.AE_COMPAT,
        "synthetic",
        GearsCompat(excluded_genes=frozenset({"TG00"})),
    )
    assert runner.gears_compat_for(ae_config) is runner.AE_COMPAT["synthetic"]
    assert runner.prepared_dir(ae_config, 2).name.endswith("_aecompat")
    prepared = runner.prepare(ae_config, 2, use_cache=False, write_cache=False)
    assert "TG00" in prepared.split.excluded
    labels = prepared.adata.obs["perturbation"].astype(str)
    assert not labels.str.contains("TG00").any()
    control = prepared.control_mean
    others = control.drop([g for g in control.index if g.startswith("TG")])
    raw = runner.load_raw(ae_config)
    assert len(prepared.genes) >= 20
    assert set(others.index) <= set(raw.var_names)


def test_prenormalized_dataset_matches_counts(
    synthetic_config: BenchmarkConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A log-normalised (GEARS-format) copy prepares to the same expression."""
    from sc_fm_bench.data.harmonize import harmonize_gears_lognorm
    from sc_fm_bench.data.preprocess import library_sizes, normalize_log1p
    from sc_fm_bench.data.synthetic import make_synthetic_perturbation_data

    config = synthetic_config.model_copy(
        update={"gene_selection": "top_control_mean", "n_hvg": 30}
    )
    expected = runner.prepare(config, use_cache=False, write_cache=False)
    source = make_synthetic_perturbation_data()
    counts = sp.csr_matrix(source.X, dtype=np.float32)
    lognorm = normalize_log1p(counts, totals=library_sizes(counts))

    def gears(label: str) -> str:
        if label == "control":
            return "ctrl"
        genes = label.split("_")
        return "+".join(genes) if len(genes) == 2 else f"{label}+ctrl"

    obs = pd.DataFrame(
        {"condition": [gears(str(x)) for x in source.obs["perturbation"]]},
        index=source.obs_names,
    )
    gears_copy = harmonize_gears_lognorm(
        ad.AnnData(X=lognorm, obs=obs, var=source.var.copy())
    )
    monkeypatch.setattr(runner, "load_raw", lambda _: gears_copy)
    got = runner.prepare(config, use_cache=False, write_cache=False)
    assert got.genes == expected.genes
    assert got.split.test == expected.split.test
    np.testing.assert_allclose(
        got.adata.X.toarray(), expected.adata.X.toarray(), rtol=1e-6
    )
    assert runner.COUNTS_LAYER not in got.adata.layers


def test_new_config_fields_keep_old_hashes(synthetic_config: BenchmarkConfig) -> None:
    """Configs without the new fields hash as before; changing them changes it."""
    import hashlib

    payload = synthetic_config.model_dump(
        mode="json",
        exclude={
            "output_dir",
            "prepared_dir",
            "keep_celleval_artifacts",
            *runner.HASH_OPTIONAL_DEFAULTS,
        },
    )
    old = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    assert runner.config_hash(synthetic_config) == old[: runner.CONFIG_HASH_LENGTH]
    changed = synthetic_config.model_copy(update={"gene_selection": "top_control_mean"})
    assert runner.config_hash(changed) != runner.config_hash(synthetic_config)


def test_score_predictions_adds_ae_metrics(synthetic_config: BenchmarkConfig) -> None:
    """ae_* columns appear only when requested."""
    prepared = runner.prepare(synthetic_config)
    pred = prepared.test_truth
    plain = runner.score_predictions(prepared, pred)
    assert "ae_l2" not in plain.columns
    scored = runner.score_predictions(prepared, pred, ae_n_genes=10)
    assert np.allclose(scored["ae_l2"], 0.0)


def test_perturbation_intervals_match_reported_means(
    synthetic_config: BenchmarkConfig,
) -> None:
    """Long values reproduce every reported mean; intervals bracket them."""
    config = synthetic_config.model_copy(
        update={
            "split": synthetic_config.split.model_copy(update={"vary_with_seed": True})
        }
    )
    results = runner.add_common_subgroup(runner.run_benchmark(config))
    metrics = ["pearson_delta", "mse_top20de"]
    long = runner.per_perturbation_values(results, metrics)
    per_seed = (
        long.dropna(subset=["value"])
        .groupby(["predictor", "subgroup", "metric", "seed"])["value"]
        .mean()
    )
    for result in results:
        for subgroup, values in result.metrics.items():
            for metric in metrics:
                expected = values.get(metric)
                key = (result.predictor, subgroup, metric, result.seed)
                if expected is None:
                    assert key not in per_seed.index
                else:
                    assert per_seed.loc[key] == pytest.approx(expected)
    summary = runner.summarize(results, metrics, n_resamples=200)
    assert set(summary["interval"]) == {runner.INTERVAL_PERTURBATION}
    defined = summary.dropna(subset=["ci_low"])
    assert not defined.empty
    assert (defined["ci_low"] <= defined["mean"] + 1e-12).all()
    assert (defined["mean"] <= defined["ci_high"] + 1e-12).all()
    again = runner.summarize(results, metrics, n_resamples=200)
    pd.testing.assert_frame_equal(summary, again)
    ranged = runner.summarize(results, metrics, interval=runner.INTERVAL_SEED_RANGE)
    assert set(ranged["interval"]) == {runner.INTERVAL_SEED_RANGE}
    with pytest.raises(ValueError, match="interval"):
        runner.summarize(results, metrics, interval="seeds")
    assert runner.per_perturbation_values([], metrics).empty


def test_compare_predictors_paired(synthetic_config: BenchmarkConfig) -> None:
    """Paired differences equal the difference of means on the paired set."""
    results = runner.add_common_subgroup(runner.run_benchmark(synthetic_config))
    table = runner.compare_predictors(
        results,
        "additive",
        "train_mean",
        metrics=["pearson_delta", "mse_top20de"],
        n_resamples=200,
    )
    common = table[
        (table.subgroup == "all_common") & (table.metric == "pearson_delta")
    ].iloc[0]
    assert common.mean_diff == pytest.approx(common.mean_a - common.mean_b)
    assert common.wins_a + common.wins_b + common.ties == common.n_pairs
    assert common.ci_low <= common.mean_diff <= common.ci_high
    mse = table[(table.subgroup == "all") & (table.metric == "mse_top20de")].iloc[0]
    assert bool(mse.lower_is_better)
    same = runner.compare_predictors(
        results, "linear", "linear", metrics=["pearson_delta"], subgroups=["all"]
    )
    assert list(same.subgroup) == ["all"]
    assert same.mean_diff.iloc[0] == 0.0 and same.ties.iloc[0] == same.n_pairs.iloc[0]
    text = runner.format_comparison(table)
    assert "additive - train_mean [95% CI]" in text
    assert runner.format_comparison(table.iloc[0:0]) == "No paired values found."
    with pytest.raises(ValueError, match="nope"):
        runner.compare_predictors(results, "nope", "linear")
    assert runner.lower_is_better("ae_l2") and not runner.lower_is_better("pearson")


def test_report_keeps_settings_apart(
    synthetic_config: BenchmarkConfig, ae_config: BenchmarkConfig
) -> None:
    """Fit sets and split types are never merged into one row (regression).

    A train-only run, a newer train+val run and an Ahlmann-Eltze run in one
    results tree used to be reduced to the newest run per predictor and seed,
    with the Ahlmann-Eltze seeds merged into the same rows.
    """
    predictors = [PredictorSpec(name="additive"), PredictorSpec(name="train_mean")]
    train = synthetic_config.model_copy(update={"predictors": predictors})
    train_val = train.model_copy(update={"fit_on": "train_val"})
    first = runner.run_benchmark(train)
    second = runner.run_benchmark(train_val)
    assert {r.fit_on for r in first} == {"train"}
    assert {r.fit_on for r in second} == {"train_val"}
    alone = runner.summarize(first, ["pearson_delta"], n_resamples=20)
    runner.run_benchmark(ae_config)
    loaded = runner.add_common_subgroup(runner.load_results(train.output_dir))
    with pytest.raises(runner.MixedResultsError, match="3 settings"):
        runner.summarize(loaded, ["pearson_delta"], n_resamples=20)
    with pytest.raises(runner.MixedResultsError):
        runner.compare_predictors(loaded, "additive", "train_mean")
    mixed = runner.summarize(
        loaded, ["pearson_delta"], n_resamples=20, allow_mixed=True
    )
    rows = mixed[(mixed.predictor == "additive") & (mixed.subgroup == "all")]
    assert sorted(zip(rows.split_type, rows.fit_on, strict=True)) == [
        ("ahlmann_eltze_double", "train"),
        ("gears_simulation", "train"),
        ("gears_simulation", "train_val"),
    ]
    assert set(rows.n_seeds) == {3}
    gears_train = rows[
        (rows.split_type == "gears_simulation") & (rows.fit_on == "train")
    ]
    expected = alone[(alone.predictor == "additive") & (alone.subgroup == "all")]
    assert gears_train["mean"].iloc[0] == pytest.approx(expected["mean"].iloc[0])
    table = runner.format_table(mixed)
    assert table.count("Split ") == 3
    assert "Split gears_simulation, baselines fit on train_val:" in table
    compared = runner.compare_predictors(
        loaded, "additive", "train_mean", ["pearson_delta"], allow_mixed=True
    )
    assert set(compared.fit_on) == {"train", "train_val"}
    assert "baselines fit on train_val" in runner.format_comparison(compared)


def test_report_refuses_predictor_from_two_configs(
    synthetic_config: BenchmarkConfig,
) -> None:
    """The same predictor in two configurations is not counted as extra seeds."""
    one = synthetic_config.model_copy(
        update={"predictors": [PredictorSpec(name="additive")]}
    )
    two = synthetic_config.model_copy(
        update={
            "predictors": [
                PredictorSpec(name="additive"),
                PredictorSpec(name="train_mean"),
            ]
        }
    )
    assert runner.config_hash(one) != runner.config_hash(two)
    runner.run_benchmark(one)
    newer = runner.run_benchmark(two)
    loaded = runner.load_results(one.output_dir)
    assert len(runner.latest_results(loaded)) == 9
    with pytest.raises(runner.MixedResultsError, match="several configurations"):
        runner.select_results(loaded)
    kept = runner.select_results(loaded, allow_mixed=True)
    assert len(kept) == 6
    additive = [r for r in kept if r.predictor == "additive"]
    assert len(additive) == 3
    newest = max(r.run_id or "" for r in [*newer, *loaded] if r.predictor == "additive")
    assert {r.run_id for r in additive} == {newest}
    summary = runner.summarize(loaded, ["mse"], n_resamples=20, allow_mixed=True)
    assert summary["n_seeds"].max() == 3


def test_unknown_metric_raises(synthetic_config: BenchmarkConfig) -> None:
    """A metric absent from every result is an error, not an empty row."""
    config = synthetic_config.model_copy(
        update={"predictors": [PredictorSpec(name="additive")], "seeds": [0]}
    )
    results = runner.run_benchmark(config)
    with pytest.raises(ValueError, match="Unknown metrics"):
        runner.summarize(results, ["pearson_delt"])
    with pytest.raises(ValueError, match="Unknown metrics"):
        runner.compare_predictors(results, "additive", "additive", ["nope"])
    runner.check_metrics([], ["anything"])


def test_additive_fallback_is_defined_everywhere(
    synthetic_config: BenchmarkConfig,
) -> None:
    """additive_fallback has a Pearson delta on every test perturbation."""
    config = synthetic_config.model_copy(
        update={
            "predictors": [
                PredictorSpec(name="additive"),
                PredictorSpec(name="additive_fallback"),
            ],
            "seeds": [0],
        }
    )
    by_name = {r.predictor: r for r in runner.run_benchmark(config)}
    fallback = by_name["additive_fallback"]
    assert fallback.n_defined["all"]["pearson_delta"] == fallback.n_perturbations["all"]
    additive = by_name["additive"]
    assert additive.n_defined["all"]["pearson_delta"] < additive.n_perturbations["all"]


def test_fit_seen_labels_follow_the_fit_set(synthetic_config: BenchmarkConfig) -> None:
    """fit_seen counts singles in the fit set; train+val reproduces GEARS labels."""
    seen_in_label = {
        "combo_seen0": 0,
        "combo_seen1": 1,
        "combo_seen2": 2,
        "unseen_single": 0,
    }
    predictors = [
        PredictorSpec(name="additive"),
        PredictorSpec(name="additive_fallback"),
    ]
    for fit_on in ("train", "train_val"):
        config = synthetic_config.model_copy(
            update={"fit_on": fit_on, "predictors": predictors}
        )
        frame = runner.score_predictions(
            runner.prepare(config),
            runner.prepare(config).test_truth,
        )
        expected = frame["subgroup"].map(seen_in_label)
        if fit_on == "train_val":
            assert (frame["fit_seen"] == expected).all()
        else:
            assert (frame["fit_seen"] <= expected).all()
    config = synthetic_config.model_copy(update={"predictors": predictors})
    results = runner.add_common_subgroup(runner.run_benchmark(config))
    summary = runner.summarize(
        results, ["pearson_delta"], n_resamples=50, by=runner.BY_FIT_SEEN
    )
    groups = set(summary["subgroup"])
    assert {"all", "all_common"} <= groups
    assert groups - {"all", "all_common"} <= {
        "combo_fit_seen0",
        "combo_fit_seen1",
        "combo_fit_seen2",
        "single_fit_seen0",
    }
    both = summary[summary.subgroup == "combo_fit_seen2"].set_index("predictor")
    assert both.loc["additive", "mean"] == pytest.approx(
        both.loc["additive_fallback", "mean"]
    )
    by_label = runner.summarize(results, ["pearson_delta"], n_resamples=50)
    same = ["predictor", "subgroup", "mean"]
    pd.testing.assert_frame_equal(
        summary[summary.subgroup == "all"][same].reset_index(drop=True),
        by_label[by_label.subgroup == "all"][same].reset_index(drop=True),
    )
    compared = runner.compare_predictors(
        results,
        "additive_fallback",
        "additive",
        ["pearson_delta"],
        by=runner.BY_FIT_SEEN,
    )
    assert "combo_fit_seen2" in set(compared.subgroup)
    genes = runner.compare_predictors(
        results,
        "additive_fallback",
        "additive",
        ["mse"],
        subgroups=["all"],
        n_resamples=100,
        gene_bootstrap=True,
    )
    row = genes.iloc[0]
    assert len(row.seed_diffs) == 3
    assert row.mean_diff == pytest.approx(np.mean(row.seed_diffs))
    assert row.gene_ci_low <= row.mean_diff <= row.gene_ci_high
    text = runner.format_comparison(genes)
    assert "genes resampled" in text and "per seed" in text
    assert "genes resampled" not in runner.format_comparison(compared)
    with pytest.raises(ValueError, match="by must be"):
        runner.summarize(results, ["pearson_delta"], by="genes")
    # Parquet files written before fit_seen existed give subgroup "all" only.
    for result in results:
        path = str(result.per_perturbation_path)
        pd.read_parquet(path).drop(columns="fit_seen").to_parquet(path)
    old = runner.summarize(results, ["pearson_delta"], n_resamples=20, by="fit_seen")
    assert set(old["subgroup"]) == {"all", "all_common"}
