"""Versioned, serialisable result artifact contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RESULT_SCHEMA_VERSION = "2"
ALL_SUBGROUP = "all"


class ComputeRecord(BaseModel):
    """Compute and environment accounting for one run.

    For in-package baselines, timings and memory are measured by the runner.
    For external (foundation-model) predictions, ``gpu_hours``,
    ``n_parameters`` and the fine-tuning budget come from the user-supplied
    sidecar JSON and are reported as given.
    """

    model_config = ConfigDict(extra="forbid")
    fit_seconds: float | None = None
    predict_seconds: float | None = None
    peak_rss_mb: float | None = None
    device: str = "cpu"
    gpu_hours: float | None = None
    n_parameters: int | None = None
    finetune_budget: dict[str, float | int | str | None] = Field(default_factory=dict)
    python_version: str
    platform: str
    git_commit: str | None = None
    package_versions: dict[str, str] = Field(default_factory=dict)
    extra: dict[str, float | int | str | bool | None] = Field(default_factory=dict)


class BenchmarkResult(BaseModel):
    """One immutable result for a (dataset, split, predictor, seed) run.

    ``metrics`` holds the mean over evaluated test perturbations per subgroup
    (``"all"`` plus GEARS subgroups); ``n_perturbations`` the matching counts
    and ``n_defined`` the number of non-missing values per metric.
    Per-perturbation values live in the parquet file next to the JSON.
    ``run_id`` (``<UTC timestamp>_<config hash>``) names the run directory;
    ``config_hash`` identifies the scientific configuration. Both are
    ``None`` in artifacts written before they were introduced.
    """

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["2"] = "2"
    dataset: str
    predictor: str
    source: Literal["baseline", "external"]
    run_id: str | None = None
    config_hash: str | None = None
    seed: int
    split_seed: int
    split_type: str
    n_genes: int
    config_path: str | None = None
    metrics: dict[str, dict[str, float | None]]
    n_perturbations: dict[str, int]
    n_defined: dict[str, dict[str, int]] = Field(default_factory=dict)
    cell_eval: dict[str, float | None] = Field(default_factory=dict)
    compute: ComputeRecord
    per_perturbation_path: str | None = None
    notes: list[str] = Field(default_factory=list)
