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


def test_ahlmann_eltze_metrics_need_top_control_mean_genes() -> None:
    """The paper's metrics need a gene set that contains its top genes."""
    base = {"dataset": "x", "ahlmann_eltze_metrics": True}
    with pytest.raises(ValidationError, match="top_control_mean"):
        BenchmarkConfig.model_validate(base)
    with pytest.raises(ValidationError, match="n_hvg"):
        BenchmarkConfig.model_validate(
            {**base, "gene_selection": "top_control_mean", "n_hvg": 999}
        )
    config = BenchmarkConfig.model_validate(
        {
            **base,
            "gene_selection": "top_control_mean",
            "n_hvg": 1000,
            "split": {"type": "ahlmann_eltze_double"},
        }
    )
    assert config.split.type == "ahlmann_eltze_double"


@pytest.mark.parametrize(
    "name",
    [
        "norman2019-baselines.yaml",
        "synthetic-smoke.yaml",
        "norman2019-ahlmann-eltze.yaml",
        "norman2019-ahlmann-eltze-scperturb.yaml",
    ],
)
def test_shipped_configs_load(name: str) -> None:
    """Every shipped YAML config validates."""
    config = load_config(CONFIG_DIR / name)
    assert len(config.seeds) >= 3
