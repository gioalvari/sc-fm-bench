"""Tests for Pydantic configuration validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from sc_fm_bench.configs import BenchmarkConfig, load_config
from sc_fm_bench.configs.schema import SplitConfig


def test_annotation_config_requires_donor_or_study_group() -> None:
    """Cell-level annotation configs are rejected before execution."""
    with pytest.raises(ValidationError, match="donor_id or study_id"):
        BenchmarkConfig(
            task="annotation",
            dataset="test",
            model="pca",
            seeds=[0, 1, 2],
            split=SplitConfig(group_key="cell_id"),
        )


def test_config_requires_three_unique_seeds() -> None:
    """The protocol rejects under-replicated experiments."""
    with pytest.raises(ValidationError, match="three unique seeds"):
        BenchmarkConfig(task="integration", dataset="test", model="pca", seeds=[0, 0])


def test_load_config_reads_yaml(tmp_path: Path) -> None:
    """YAML config files load into their validated model."""
    path = tmp_path / "config.yaml"
    path.write_text("task: integration\ndataset: test\nmodel: pca\n", encoding="utf-8")
    assert load_config(path).task == "integration"
