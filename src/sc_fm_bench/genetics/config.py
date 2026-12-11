"""Typed configuration for phase 2 data assembly (``configs/phase2/*.yaml``)."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class StrongPhenotype(BaseModel):
    """Outcome-blind rule for the strong-phenotype subset."""

    model_config = ConfigDict(extra="forbid")

    energy_test_p_max: float = 0.05
    anderson_darling_min: int = 50


class FinemapSettings(BaseModel):
    """Truth-set construction from the fine-mapping release."""

    model_config = ConfigDict(extra="forbid")

    method: str = "SUSIE"
    pip_min: float = 0.5
    drop_low_confidence: bool = True
    locus_pad_bp: int = 500_000
    coding_consequences: list[str]


class CrossFit(BaseModel):
    """Chromosome-group cross-fitting."""

    model_config = ConfigDict(extra="forbid")

    n_chromosome_groups: int = Field(6, ge=2)


class PowerRule(BaseModel):
    """Thresholds on unique evaluable loci that pick the primary metric."""

    model_config = ConfigDict(extra="forbid")

    locus_top1_min: int = 150
    gene_auprc_min: int = 50


class TraitSpec(BaseModel):
    """One GWAS trait: MAGMA stem, fine-mapping code, group and cluster."""

    model_config = ConfigDict(extra="forbid")

    name: str
    magma: str
    finemap: str | None
    group: str
    cluster: str


class Phase2Config(BaseModel):
    """Phase 2 checkpoint 0 configuration."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path
    out_dir: Path
    strong_phenotype: StrongPhenotype
    finemap: FinemapSettings
    cross_fit: CrossFit
    power_rule: PowerRule
    traits: list[TraitSpec]
    open_targets: dict[str, str]

    @classmethod
    def from_yaml(cls, path: Path) -> "Phase2Config":
        """Load and validate a YAML configuration.

        Parameters
        ----------
        path
            YAML file.

        Returns
        -------
        Phase2Config
            Validated configuration.
        """
        with path.open() as handle:
            return cls.model_validate(yaml.safe_load(handle))


class FeatureSettings(BaseModel):
    """Week 2 feature construction (arms B and C)."""

    model_config = ConfigDict(extra="forbid")

    cis_window_bp: int = 1_000_000
    pca_k: int = Field(50, ge=1)
    pca_k_sensitivity: list[int] = Field(default_factory=lambda: [20, 100])
    pca_oversample: int = 20
    pca_power_iterations: int = 4


class ScoringSettings(BaseModel):
    """Week 2 scoring model (cross-fitted ridge on MAGMA z)."""

    model_config = ConfigDict(extra="forbid")

    ridge_lambda_grid: list[float]
    random_split_folds: int = Field(6, ge=2)


class MetricSettings(BaseModel):
    """Week 2 metrics and bootstrap."""

    model_config = ConfigDict(extra="forbid")

    n_bootstrap: int = Field(2000, ge=10)
    top_fraction: float = Field(0.1, gt=0, lt=1)
    ci_level: float = Field(0.95, gt=0, lt=1)


class GoNoGoSettings(BaseModel):
    """Signed-off go/no-go 1 parameters."""

    model_config = ConfigDict(extra="forbid")

    condition2_traits: list[str]
    condition2_min_pass: int = 2


class Week2Config(BaseModel):
    """Phase 2 week 2 configuration (measured arms and go/no-go 1)."""

    model_config = ConfigDict(extra="forbid")

    checkpoint0_config: Path
    out_dir: Path
    seed: int = 0
    features: FeatureSettings
    scoring: ScoringSettings
    metrics: MetricSettings
    unit_priority: list[str]
    gonogo: GoNoGoSettings

    @classmethod
    def from_yaml(cls, path: Path) -> "Week2Config":
        """Load and validate a YAML configuration.

        Parameters
        ----------
        path
            YAML file.

        Returns
        -------
        Week2Config
            Validated configuration.
        """
        with path.open() as handle:
            return cls.model_validate(yaml.safe_load(handle))
