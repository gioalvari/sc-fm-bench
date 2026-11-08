"""Validated experiment configuration models."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SplitConfig(BaseModel):
    """Leakage-sensitive split settings."""

    model_config = ConfigDict(extra="forbid")
    group_key: str = "donor_id"
    n_splits: int = Field(default=5, ge=2)


class BenchmarkConfig(BaseModel):
    """Validated benchmark experiment specification."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1"] = "1"
    task: Literal["annotation", "integration", "perturbation"]
    dataset: str
    model: str
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    split: SplitConfig = Field(default_factory=SplitConfig)
    model_revision: str | None = None

    @model_validator(mode="after")
    def validate_protocol(self) -> "BenchmarkConfig":
        """Require multiple unique seeds and donor/study grouping for annotation."""
        if len(set(self.seeds)) < 3:
            raise ValueError("At least three unique seeds are required.")
        if self.task == "annotation" and self.split.group_key not in {
            "donor_id",
            "study_id",
        }:
            raise ValueError(
                "Annotation must group by donor_id or study_id, never cells."
            )
        return self


def load_config(path: Path) -> BenchmarkConfig:
    """Load and validate a YAML benchmark configuration."""
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return BenchmarkConfig.model_validate(data)
