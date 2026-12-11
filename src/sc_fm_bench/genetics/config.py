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
