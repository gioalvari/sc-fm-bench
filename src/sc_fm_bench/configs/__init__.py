"""Validated YAML benchmark configuration."""

from sc_fm_bench.configs.schema import (
    BenchmarkConfig,
    PredictorSpec,
    SplitConfig,
    load_config,
)

__all__ = ["BenchmarkConfig", "PredictorSpec", "SplitConfig", "load_config"]
