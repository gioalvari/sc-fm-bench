"""Versioned, serializable result artifact contracts."""

from pydantic import BaseModel, ConfigDict, Field


class BenchmarkResult(BaseModel):
    """One immutable summary result produced by a configured benchmark run."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = "1"
    task: str
    dataset: str
    model: str
    seed: int
    metrics: dict[str, float | None]
    config_path: str
    notes: list[str] = Field(default_factory=list)
