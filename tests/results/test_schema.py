"""Tests for versioned result artifacts."""

from sc_fm_bench.results import BenchmarkResult


def test_result_schema_has_version_and_round_trips() -> None:
    """Versioned result artifacts serialize and validate."""
    result = BenchmarkResult(
        task="annotation",
        dataset="synthetic",
        model="pca",
        seed=0,
        metrics={"macro_f1": 0.5},
        config_path="config.yaml",
    )
    assert (
        BenchmarkResult.model_validate_json(result.model_dump_json()).schema_version
        == "1"
    )
