"""Validated experiment configuration models (perturbation prediction only)."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_PREDICTORS = ["no_change", "train_mean", "additive", "linear"]


class SplitConfig(BaseModel):
    """GEARS ``simulation`` split settings (GEARS defaults)."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["gears_simulation"] = "gears_simulation"
    seed: int = 1
    train_gene_set_size: float = Field(default=0.75, gt=0, lt=1)
    combo_seen2_train_frac: float = Field(default=0.75, gt=0, lt=1)
    vary_with_seed: bool = False


class PredictorSpec(BaseModel):
    """One predictor with optional constructor keyword arguments."""

    model_config = ConfigDict(extra="forbid")
    name: str
    kwargs: dict[str, Any] = Field(default_factory=dict)


class BenchmarkConfig(BaseModel):
    """Validated perturbation-prediction benchmark specification.

    ``seeds`` are run seeds (stochastic predictors, synthetic cells for
    cell-eval). The GEARS split uses ``split.seed`` unless
    ``split.vary_with_seed`` is true, in which case each run seed is also used
    as split seed. ``fit_on`` selects the perturbations whose pseudobulks the
    in-package baselines are fitted on: ``"train_val"`` (default) folds the
    GEARS validation perturbations into training because the baselines have no
    tuned hyperparameters; ``"train"`` uses the GEARS train set only.
    """

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["2"] = "2"
    dataset: str
    split: SplitConfig = Field(default_factory=SplitConfig)
    predictors: list[PredictorSpec] = Field(
        default_factory=lambda: [PredictorSpec(name=n) for n in DEFAULT_PREDICTORS]
    )
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    fit_on: Literal["train", "train_val"] = "train_val"
    n_hvg: int = Field(default=5000, ge=10)
    n_top_de: int = Field(default=20, ge=1)
    n_cells_per_perturbation: int = Field(default=100, ge=1)
    run_cell_eval: bool = False
    cell_eval_threads: int = Field(default=4, ge=1)
    output_dir: Path = Path("results")
    prepared_dir: Path = Path("data") / "prepared"

    @field_validator("predictors", mode="before")
    @classmethod
    def coerce_predictors(cls, value: Any) -> Any:
        """Accept plain predictor names as shorthand for ``{name: ...}``."""
        if isinstance(value, list):
            return [{"name": item} if isinstance(item, str) else item for item in value]
        return value

    @model_validator(mode="after")
    def validate_protocol(self) -> "BenchmarkConfig":
        """Require at least three unique seeds and unique predictor names."""
        if len(set(self.seeds)) < 3:
            raise ValueError("At least three unique seeds are required.")
        names = [spec.name for spec in self.predictors]
        if len(set(names)) != len(names):
            raise ValueError("Predictor names must be unique.")
        if not names:
            raise ValueError("At least one predictor is required.")
        return self


def load_config(path: Path) -> BenchmarkConfig:
    """Load and validate a YAML benchmark configuration.

    Parameters
    ----------
    path
        YAML file.

    Returns
    -------
    BenchmarkConfig
        Validated configuration.
    """
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return BenchmarkConfig.model_validate(data)
