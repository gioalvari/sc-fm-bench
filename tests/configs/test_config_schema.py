"""Tests for Pydantic configuration validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from sc_fm_bench.configs import BenchmarkConfig, load_config
from sc_fm_bench.configs.schema import DEFAULT_PREDICTORS

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def test_defaults_cover_all_baselines() -> None:
    """Default config runs all four baselines on the GEARS split."""
    config = BenchmarkConfig(dataset="synthetic")
    assert [p.name for p in config.predictors] == DEFAULT_PREDICTORS
    assert config.split.type == "gears_simulation"
    assert config.split.seed == 1
    assert config.n_hvg == 5000


def test_config_requires_three_unique_seeds() -> None:
    """The protocol rejects under-replicated experiments."""
    with pytest.raises(ValidationError, match="three unique seeds"):
        BenchmarkConfig(dataset="synthetic", seeds=[0, 0, 1])


def test_predictors_accept_names_and_kwargs() -> None:
    """Predictors may be given as names or name/kwargs mappings."""
    config = BenchmarkConfig.model_validate(
        {
            "dataset": "synthetic",
            "predictors": ["additive", {"name": "linear", "kwargs": {"x": 1}}],
        }
    )
    assert config.predictors[1].kwargs == {"x": 1}
    with pytest.raises(ValidationError, match="unique"):
        BenchmarkConfig.model_validate(
            {"dataset": "synthetic", "predictors": ["linear", "linear"]}
        )
    with pytest.raises(ValidationError, match="At least one predictor"):
        BenchmarkConfig.model_validate({"dataset": "synthetic", "predictors": []})


def test_unknown_fields_and_split_types_are_rejected() -> None:
    """Old multi-task fields and other split types fail validation."""
    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate({"dataset": "x", "task": "annotation"})
    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate({"dataset": "x", "split": {"type": "random"}})


@pytest.mark.parametrize("name", ["norman2019-baselines.yaml", "synthetic-smoke.yaml"])
def test_shipped_configs_load(name: str) -> None:
    """Every shipped YAML config validates."""
    config = load_config(CONFIG_DIR / name)
    assert len(config.seeds) >= 3
