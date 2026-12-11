"""Tests for the phase 2 registry, ID mapping, loaders and universe."""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sc_fm_bench.genetics import registry
from sc_fm_bench.genetics.idmap import (
    MappingLossError,
    MappingStep,
    check_loss,
    load_hgnc,
    map_ensembl_to_hgnc,
    map_entrez_to_ensembl,
)
from sc_fm_bench.genetics.magma import (
    list_magma_traits,
    local_gene_density,
    read_magma_genes,
)
from sc_fm_bench.genetics.perturb import (
    add_perturbation_covariates,
    collapse_to_genes,
    parse_obs_name,
    read_bulk_metadata,
)
from sc_fm_bench.genetics.registry import SourceSpec, get_source, verify_source
from sc_fm_bench.genetics.universe import build_universe, chromosome_groups

RawDir = tuple[Path, dict[str, SourceSpec]]


def test_registry_entries_are_complete() -> None:
    """Every registered source has digests, a licence and a positive size."""
    for spec in registry.SOURCES.values():
        assert len(spec.md5) == 32 and len(spec.sha256) == 64
        assert spec.size_bytes > 0 and spec.licence
    assert get_source("hgnc").licence == "CC0-1.0"
    assert "do not redistribute" in get_source("ukbb_finemap_bed").licence
    with pytest.raises(KeyError, match="Unknown source"):
        get_source("nope")


def test_verify_source(synthetic_raw: RawDir) -> None:
    """Verification passes on intact files and fails on missing or altered ones."""
    raw, specs = synthetic_raw
    spec = specs["hgnc"]
    assert verify_source(spec, raw) == raw / spec.filename
    with pytest.raises(FileNotFoundError):
        verify_source(spec, raw / "missing")
    wrong_size = SourceSpec(**{**spec.__dict__, "size_bytes": 1})
    with pytest.raises(ValueError, match="size"):
        verify_source(wrong_size, raw)
    wrong_md5 = SourceSpec(**{**spec.__dict__, "md5": "0" * 32})
    with pytest.raises(ValueError, match="checksum"):
        verify_source(wrong_md5, raw)
    verify_source(wrong_md5, raw, checksum=False)


def test_hgnc_mapping(synthetic_raw: RawDir) -> None:
    """Entrez and Ensembl IDs map through HGNC; symbols rescue outdated IDs."""
    raw, _ = synthetic_raw
    hgnc = load_hgnc(raw / "hgnc_complete_set.txt")
    assert len(hgnc) == 8 and hgnc["entrez_id"].iloc[0] == "101"
    mapping, step = map_entrez_to_ensembl(["101", "102", "999"], hgnc)
    assert mapping.to_dict() == {"101": "ENSG00000000001", "102": "ENSG00000000002"}
    assert step.n_in == 3 and step.n_out == 2
    mapping, step = map_ensembl_to_hgnc(
        ["ENSG00000000001", "ENSGOLD", "ENSGPREV", "ENSGNONE"],
        hgnc,
        ["S1", "S4", "OLDER3", "UNKNOWN"],
    )
    assert mapping["ENSGOLD"] == "ENSG00000000004"
    assert mapping["ENSGPREV"] == "ENSG00000000003"
    assert step.n_rescued == 2 and step.n_out == 3
    mapping, step = map_ensembl_to_hgnc(["ENSG00000000001", "ENSGOLD"], hgnc)
    assert list(mapping) == ["ENSG00000000001"] and step.n_rescued == 0


def test_check_loss() -> None:
    """Losses above the threshold raise; empty steps never do."""
    check_loss(MappingStep("ok", 100, 90))
    check_loss(MappingStep("empty", 0, 0))
    with pytest.raises(MappingLossError, match="lost 20.0%"):
        check_loss(MappingStep("bad", 100, 80))
    assert MappingStep("x", 4, 3).to_dict()["loss_fraction"] == 0.25


@pytest.mark.parametrize(
    ("name", "symbol", "transcript", "ensembl", "control"),
    [
        ("0_A1BG_P1_ENSG00000121410", "A1BG", "P1", "ENSG00000121410", False),
        (
            "10598_ZNF735_NM_001159524_ENSG00000223614",
            "ZNF735",
            "NM_001159524",
            "ENSG00000223614",
            False,
        ),
        ("10269_ZNF286B_P1P2_nan", "ZNF286B", "P1P2", None, False),
        (
            "10747_non-targeting_non-targeting_non-targeting",
            "non-targeting",
            "non-targeting",
            None,
            True,
        ),
    ],
)
def test_parse_obs_name(
    name: str, symbol: str, transcript: str, ensembl: str | None, control: bool
) -> None:
    """Row names are split into symbol, transcript and Ensembl ID."""
    parsed = parse_obs_name(name)
    assert (parsed.symbol, parsed.transcript, parsed.ensembl_id) == (
        symbol,
        transcript,
        ensembl,
    )
    assert parsed.is_control is control


def test_parse_obs_name_rejects_garbage() -> None:
    """Malformed names raise."""
    with pytest.raises(ValueError, match="Unparseable"):
        parse_obs_name("no-underscores")


def test_bulk_metadata_and_collapse(synthetic_raw: RawDir) -> None:
    """One row per gene: P1P2 wins, otherwise the strongest knockdown."""
    raw, _ = synthetic_raw
    obs, var = read_bulk_metadata(raw / "K562_gwps_normalized_bulk_01.h5ad")
    assert len(obs) == 10 and obs["is_control"].sum() == 1
    assert list(var["gene_name"])[:2] == ["S1", "S2"]
    genes = collapse_to_genes(obs)
    assert len(genes) == 7
    assert genes.loc["ENSG00000000002", "row_name"] == "1_S2_P1_ENSG00000000002"
    assert genes.loc["ENSG00000000002", "n_rows"] == 2
    genes = add_perturbation_covariates(genes, 0.05, 50)
    assert genes.loc["ENSG00000000001", "strong_phenotype"]
    assert not genes.loc["ENSG00000000002", "strong_phenotype"]
    np.testing.assert_allclose(genes["knockdown"], 1 - genes["fold_expr"])


def test_collapse_prefers_both_promoters() -> None:
    """A P1P2 row beats a single-promoter row with stronger knockdown."""
    obs = pd.DataFrame(
        {
            "symbol": ["G", "G"],
            "transcript": ["P1", "P1P2"],
            "ensembl_id": ["E1", "E1"],
            "is_control": [False, False],
            "fold_expr": [0.1, 0.5],
            "num_cells_filtered": [10.0, 10.0],
        },
        index=["0_G_P1_E1", "1_G_P1P2_E1"],
    )
    assert collapse_to_genes(obs).loc["E1", "transcript"] == "P1P2"


def test_magma_loaders(synthetic_raw: RawDir) -> None:
    """MAGMA traits are listed and read; unknown traits and bad files raise."""
    raw, _ = synthetic_raw
    zip_path = raw / "MAGMA_outputs.zip"
    assert list_magma_traits(zip_path) == ["UKB.trait_A", "UKB.trait_B"]
    table = read_magma_genes(zip_path, "UKB.trait_A")
    assert table["GENE"].iloc[0] == "101" and table["CHR"].dtype == object
    with pytest.raises(KeyError, match="not found"):
        read_magma_genes(zip_path, "missing")
    bad = raw / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("MAGMA/x.sumstats.gene_trait.genes.out", "GENE CHR\n1 1\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_magma_genes(bad, "x")


def test_local_gene_density() -> None:
    """Neighbours within the window on the same chromosome are counted."""
    frame = pd.DataFrame(
        {
            "CHR": ["1", "1", "1", "2"],
            "START": [0, 500, 5000, 0],
            "STOP": [100, 600, 5100, 100],
        }
    )
    assert local_gene_density(frame, window_bp=1000).tolist() == [1, 1, 0, 0]


def test_chromosome_groups_balanced() -> None:
    """Greedy assignment balances gene counts and is deterministic."""
    genes = pd.DataFrame({"chromosome": ["1"] * 5 + ["2"] * 3 + ["3"] * 2})
    assert chromosome_groups(genes, 2) == {"1": 0, "2": 1, "3": 1}


def test_build_universe(synthetic_raw: RawDir) -> None:
    """Universe = targets ∩ readout ∩ MAGMA with covariates and folds."""
    raw, _ = synthetic_raw
    hgnc = load_hgnc(raw / "hgnc_complete_set.txt")
    obs, var = read_bulk_metadata(raw / "K562_gwps_normalized_bulk_01.h5ad")
    targets = add_perturbation_covariates(collapse_to_genes(obs), 0.05, 50)
    ess_obs, _ = read_bulk_metadata(raw / "K562_essential_normalized_bulk_01.h5ad")
    magma = read_magma_genes(raw / "MAGMA_outputs.zip", "UKB.trait_A")
    universe = build_universe(targets, var, magma, hgnc, collapse_to_genes(ess_obs), 2)
    genes = universe.genes
    assert list(genes.index) == [f"ENSG{i:011d}" for i in range(1, 7)]
    assert genes["essential"].sum() == 1 and genes["strong_phenotype"].sum() == 3
    assert set(genes["cv_group"]) == {0, 1}
    assert genes.loc["ENSG00000000003", "symbol"] == "S3"
    names = [s.name for s in universe.steps]
    assert names[-1] == "∩ MAGMA genes" and universe.steps[0].n_rescued == 1
    lossy = magma.assign(GENE=["999"] * 7 + ["101"])
    with pytest.raises(MappingLossError):
        build_universe(targets, var, lossy, hgnc, targets, 2)
