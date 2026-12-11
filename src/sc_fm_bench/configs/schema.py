"""Validated experiment configuration models (perturbation prediction only)."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_PREDICTORS = ["no_change", "train_mean", "additive", "linear"]


SplitType = Literal["gears_simulation", "ahlmann_eltze_double"]
GeneSelection = Literal["hvg", "top_control_mean"]


class SplitConfig(BaseModel):
    """Perturbation split settings.

    ``type="gears_simulation"`` (default) is the GEARS ``simulation`` split
    with GEARS defaults; ``type="ahlmann_eltze_double"`` is the
    double-perturbation split of Ahlmann-Eltze, Huber & Anders (Nat Methods
    2025, :mod:`sc_fm_bench.tasks.split_ahlmann_eltze`), which ignores
    ``train_gene_set_size`` and ``combo_seen2_train_frac``.

    ``gears_compat`` applies the dataset's entry in
    :data:`sc_fm_bench.tasks.split_gears.GEARS_COMPAT` (GEARS split) or
    :data:`sc_fm_bench.tasks.split_ahlmann_eltze.AE_COMPAT` (Ahlmann-Eltze
    split): symbol aliases and exclusions that make the split equal the
    reference split; it is a no-op for datasets without an entry.
    """

    model_config = ConfigDict(extra="forbid")
    type: SplitType = "gears_simulation"
    seed: int = 1
    train_gene_set_size: float = Field(default=0.75, gt=0, lt=1)
    combo_seen2_train_frac: float = Field(default=0.75, gt=0, lt=1)
    vary_with_seed: bool = False
    gears_compat: bool = True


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
    in-package baselines are fitted on: ``"train"`` (default) the GEARS train
    set only, the same set GEARS trains on (it uses val only for epoch
    selection); ``"train_val"`` also folds the validation perturbations into
    training (sensitivity analysis). Every predictor, the additive model's
    single-perturbation lookup and the Systema perturbed centroid use only
    this set.
    ``gene_selection`` picks the evaluated genes on training cells: ``"hvg"``
    (default) the ``n_hvg`` most variable genes, ``"top_control_mean"`` the
    ``n_hvg`` genes with the highest control mean; perturbation targets are
    always added. ``ahlmann_eltze_metrics`` adds the paper's ``ae_l2`` and
    ``ae_pearson_delta`` on the ``ahlmann_eltze_n_genes`` (paper: 1000) most
    expressed control genes (:mod:`sc_fm_bench.metrics.ahlmann_eltze`); it
    requires ``gene_selection="top_control_mean"`` and
    ``n_hvg >= ahlmann_eltze_n_genes`` so that those genes are the dataset's,
    not only the selected genes'.
    ``keep_celleval_artifacts`` keeps cell-eval's large differential
    expression tables (``pred_de.csv``, ``real_de.csv``); by default only the
    per-perturbation and aggregated tables are kept. ``run_de_recovery``
    scores DE recovery at matched size (real DE at FDR < 0.05 from real cells
    only, needs pdex from the ``eval`` extra) for every predictor.
    """

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["2"] = "2"
    dataset: str
    split: SplitConfig = Field(default_factory=SplitConfig)
    predictors: list[PredictorSpec] = Field(
        default_factory=lambda: [PredictorSpec(name=n) for n in DEFAULT_PREDICTORS]
    )
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    fit_on: Literal["train", "train_val"] = "train"
    n_hvg: int = Field(default=5000, ge=10)
    gene_selection: GeneSelection = "hvg"
    ahlmann_eltze_metrics: bool = False
    ahlmann_eltze_n_genes: int = Field(default=1000, ge=2)
    n_top_de: int = Field(default=20, ge=1)
    n_cells_per_perturbation: int = Field(default=100, ge=1)
    run_cell_eval: bool = False
    run_de_recovery: bool = True
    cell_eval_threads: int = Field(default=4, ge=1)
    keep_celleval_artifacts: bool = False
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
        if self.ahlmann_eltze_metrics and (
            self.gene_selection != "top_control_mean"
            or self.n_hvg < self.ahlmann_eltze_n_genes
        ):
            raise ValueError(
                "ahlmann_eltze_metrics needs gene_selection='top_control_mean' "
                "and n_hvg >= ahlmann_eltze_n_genes."
            )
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
