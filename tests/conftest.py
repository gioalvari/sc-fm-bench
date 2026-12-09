"""Shared fixtures."""

from pathlib import Path

import pytest

from sc_fm_bench.configs import BenchmarkConfig


@pytest.fixture()
def synthetic_config(tmp_path: Path) -> BenchmarkConfig:
    """Return a fast synthetic benchmark configuration writing into ``tmp_path``."""
    return BenchmarkConfig(
        dataset="synthetic",
        seeds=[0, 1, 2],
        n_hvg=40,
        n_top_de=5,
        n_cells_per_perturbation=10,
        output_dir=tmp_path / "results",
        prepared_dir=tmp_path / "prepared",
    )
