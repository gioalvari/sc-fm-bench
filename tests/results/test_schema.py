"""Tests for versioned result artifacts."""

from sc_fm_bench.results import BenchmarkResult, ComputeRecord


def test_result_schema_has_version_and_round_trips() -> None:
    """Versioned result artifacts serialise and validate."""
    result = BenchmarkResult(
        dataset="synthetic",
        predictor="additive",
        source="baseline",
        seed=0,
        split_seed=1,
        split_type="gears_simulation",
        n_genes=10,
        metrics={"all": {"pearson_delta": 0.5, "mse": None}},
        n_perturbations={"all": 3},
        compute=ComputeRecord(python_version="3.11", platform="test"),
    )
    parsed = BenchmarkResult.model_validate_json(result.model_dump_json())
    assert parsed.schema_version == "2"
    assert parsed.compute.device == "cpu"
    assert parsed == result
