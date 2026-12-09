"""Versioned per-run scaling metric artifacts."""

from pydantic import BaseModel, ConfigDict, Field


class StepMetric(BaseModel):
    """One measured optimizer step on one process rank."""

    model_config = ConfigDict(extra="forbid")
    step: int
    wall_seconds: float
    samples_per_second: float
    tokens_per_second: float
    peak_gpu_memory_bytes: int | None = None


class FineTuneMetrics(BaseModel):
    """Versioned result emitted by the distributed fine-tuning runner."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = "1"
    run_id: str
    world_size: int
    rank: int
    gpu_name: str | None = None
    torch_version: str
    cuda_version: str | None = None
    git_sha: str | None = None
    steps: list[StepMetric] = Field(default_factory=list)
    gpu_name_per_rank: dict[int, str | None] = Field(default_factory=dict)
    peak_gpu_memory_bytes_per_rank: dict[int, int | None] = Field(default_factory=dict)
