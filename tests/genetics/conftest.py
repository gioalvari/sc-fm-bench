"""Synthetic phase 2 inputs shared by the genetics tests (no network)."""

import gzip
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import BinaryIO

import anndata
import numpy as np
import pandas as pd
import pytest

from sc_fm_bench.genetics import checkpoint, registry
from sc_fm_bench.genetics.config import Phase2Config
from sc_fm_bench.genetics.finemap import FINEMAP_COLUMNS
from sc_fm_bench.genetics.registry import SourceSpec, file_digests

N_GENES = 8
# Gene i: symbol S{i}, Entrez 10{i}, Ensembl ENSG{i:011d}, chr1 at i * 100 kb
# for i <= 5, chr2 otherwise.


def ensg(i: int) -> str:
    """Return the synthetic Ensembl ID of gene ``i``."""
    return f"ENSG{i:011d}"


def gene_chrom(i: int) -> str:
    """Return the synthetic chromosome of gene ``i``."""
    return "1" if i <= 5 else "2"


def gene_start(i: int) -> int:
    """Return the synthetic GRCh37 start of gene ``i``."""
    return i * 100_000


def write_hgnc(path: Path) -> None:
    """Write a small HGNC complete set with one withdrawn and one renamed gene."""
    rows = [
        {
            "hgnc_id": f"HGNC:{i}",
            "symbol": f"S{i}",
            "status": "Approved",
            "locus_group": "protein-coding gene",
            "alias_symbol": f"ALIAS{i}" if i == 2 else "",
            "prev_symbol": "OLD3|OLDER3" if i == 3 else "",
            "entrez_id": f"10{i}",
            "ensembl_gene_id": ensg(i),
            "location": f"{gene_chrom(i)}q11.2",
        }
        for i in range(1, N_GENES + 1)
    ]
    rows.append(
        {
            "hgnc_id": "HGNC:99",
            "symbol": "WD1",
            "status": "Entry Withdrawn",
            "locus_group": "",
            "alias_symbol": "",
            "prev_symbol": "",
            "entrez_id": "",
            "ensembl_gene_id": "",
            "location": "",
        }
    )
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def bulk_obs(names: list[str]) -> pd.DataFrame:
    """Return pseudobulk metadata for ``names`` with deterministic values."""
    n = len(names)
    return pd.DataFrame(
        {
            "num_cells_filtered": np.arange(n, dtype=float) + 50,
            "control_expr": np.linspace(0.1, 2.0, n),
            "fold_expr": np.linspace(0.05, 0.9, n),
            "core_control": [("non-targeting" in name) for name in names],
            "energy_test_p_value": [0.001 if i % 2 == 0 else 0.5 for i in range(n)],
            "anderson_darling_counts": [100 if i % 2 == 0 else 3 for i in range(n)],
            "mann_whitney_counts": np.zeros(n, dtype=int),
        },
        index=pd.Index(names, name="gene_transcript"),
    )


def write_bulk(path: Path, names: list[str], readout: list[int]) -> None:
    """Write a pseudobulk ``.h5ad`` with the given rows and readout genes."""
    var = pd.DataFrame(
        {"gene_name": [f"S{i}" for i in readout]},
        index=pd.Index([ensg(i) for i in readout], name="gene_id"),
    )
    rng = np.random.default_rng(len(names))
    matrix = rng.standard_normal((len(names), len(readout))).astype(np.float32)
    matrix[0, -1] = np.inf  # z-score undefined (control SD 0) in real data
    adata = anndata.AnnData(X=matrix, obs=bulk_obs(names), var=var)
    adata.write_h5ad(path)


GWPS_ROWS = [
    f"0_S1_P1P2_{ensg(1)}",
    f"1_S2_P1_{ensg(2)}",
    f"2_S2_P2_{ensg(2)}",
    "3_S3_P1P2_ENSG99999999999",  # outdated ID, rescued by symbol
    "4_non-targeting_non-targeting_non-targeting",
    "5_S9_P1P2_nan",
    f"6_S4_NM_000111_{ensg(4)}",
    f"7_S5_P1P2_{ensg(5)}",
    f"8_S6_P1P2_{ensg(6)}",
    f"9_S7_P1P2_{ensg(7)}",
]


def magma_table(n_snps: int) -> str:
    """Return a MAGMA ``.genes.out`` text for the synthetic genes."""
    header = "GENE CHR START STOP NSNPS NPARAM N ZSTAT P\n"
    lines = [
        f"10{i} {gene_chrom(i)} {gene_start(i)} {gene_start(i) + 20_000} "
        f"{n_snps} 2 1000 {i * 0.5} 0.1\n"
        for i in range(1, N_GENES + 1)
    ]
    return header + "".join(lines)


def write_magma_zip(path: Path) -> None:
    """Write a MAGMA archive with two traits and a macOS resource-fork entry."""
    with zipfile.ZipFile(path, "w") as archive:
        for stem in ("UKB.trait_A", "UKB.trait_B"):
            name = f"MAGMA/{stem}.sumstats.gene_trait.genes.out"
            archive.writestr(name, magma_table(5))
        archive.writestr("__MACOSX/MAGMA/._x.sumstats.gene_trait.genes.out", "x")
        archive.writestr("MAGMA/UKB.trait_A.sumstats.gene_trait.genes.raw", "x")


def finemap_row(
    trait: str, pos: int, pip: float, cs_id: int, method: str = "SUSIE"
) -> list[object]:
    """Return one fine-mapping release row."""
    values: dict[str, object] = dict.fromkeys(FINEMAP_COLUMNS, 0)
    chrom = "chr1"
    values |= {
        "chromosome": chrom,
        "start": pos - 1,
        "end": pos,
        "variant": f"{chrom}:{pos}:A:G",
        "rsid": "rs1",
        "allele1": "A",
        "allele2": "G",
        "minorallele": "G",
        "cohort": "UKBB",
        "model_marginal": "BOLT",
        "method": method,
        "trait": trait,
        "region": "chr1:1-2000000",
        "pip": pip,
        "cs_id": cs_id,
        "LD_HWE": "FALSE",
        "LD_SV": "FALSE",
    }
    return [values[c] for c in FINEMAP_COLUMNS]


def write_finemap(path: Path) -> None:
    """Write a headerless gzipped fine-mapping table."""
    rows = [
        finemap_row("TA", 110_000, 0.9, 1),  # coding in S1 -> positive
        finemap_row("TA", 112_000, 0.05, 1),
        finemap_row("TA", 110_000, 0.8, 1, method="FINEMAP"),
        finemap_row("TB", 210_000, 0.7, -1),  # high PIP, no CS, coding in S2
        finemap_row("TB", 1_500_000, 0.01, -1),  # dropped by filter
        finemap_row("OTHER", 110_000, 0.9, 1),  # trait not selected
    ]
    frame = pd.DataFrame(rows, columns=FINEMAP_COLUMNS)
    with gzip.open(path, "wt") as handle:
        frame.to_csv(handle, sep="\t", header=False, index=False)


def write_traits(path: Path) -> None:
    """Write the release trait table."""
    pd.DataFrame(
        {
            "cohort": ["UKBB", "UKBB"],
            "trait": ["TA", "TB"],
            "description": ["a", "b"],
            "definition": ["1", "2"],
            "n": [1000, 900],
            "n_cases": ["NA", "NA"],
            "n_controls": ["NA", "NA"],
        }
    ).to_csv(path, sep="\t", index=False)


def write_gold(path: Path) -> None:
    """Write a minimal Open Targets gold-standard table."""
    pd.DataFrame(
        {
            "gold_standard_info.gene_id": [ensg(1), ensg(8), ensg(2)],
            "sentinel_variant.locus_GRCh37.chromosome": ["1", "2", "1"],
            "sentinel_variant.locus_GRCh37.position": [110_000, 810_000, 210_000],
            "trait_info.standard_trait_name": ["platelet count", None, "LDL"],
            "trait_info.reported_trait_name": ["Platelets", "Red cell", "ldl"],
            "gold_standard_info.highest_confidence": ["High", "Low", "High"],
        }
    ).to_csv(path, sep="\t", index=False)


FILES = {
    "gwps_bulk": "K562_gwps_normalized_bulk_01.h5ad",
    "essential_bulk": "K562_essential_normalized_bulk_01.h5ad",
    "magma_outputs": "MAGMA_outputs.zip",
    "perturbscape_trs": "Perturbscape_TRS_pathways.txt",
    "ot_gold_standards": "ot_gwas_gold_standards.191108.tsv",
    "hgnc": "hgnc_complete_set.txt",
    "ukbb_finemap_bed": "release1.1/UKBB_94traits_release1.bed.gz",
    "ukbb_finemap_traits": "release1.1/UKBB_94traits_release1.traits",
}


def build_raw_dir(raw: Path) -> dict[str, SourceSpec]:
    """Write every synthetic input under ``raw`` and return matching specs."""
    (raw / "release1.1").mkdir(parents=True)
    write_bulk(raw / FILES["gwps_bulk"], GWPS_ROWS, [1, 2, 3, 4, 5, 6, 8])
    write_bulk(
        raw / FILES["essential_bulk"],
        [f"{i}_S{i}_P1P2_{ensg(i)}" for i in range(1, 7)]
        + ["9_non-targeting_non-targeting_non-targeting"],
        [1, 2, 3, 4, 5, 6, 8],
    )
    write_magma_zip(raw / FILES["magma_outputs"])
    (raw / FILES["perturbscape_trs"]).write_text("pathway\tscore\n")
    write_gold(raw / FILES["ot_gold_standards"])
    write_hgnc(raw / FILES["hgnc"])
    write_finemap(raw / FILES["ukbb_finemap_bed"])
    write_traits(raw / FILES["ukbb_finemap_traits"])
    specs: dict[str, SourceSpec] = {}
    for key, name in FILES.items():
        md5, sha = file_digests(raw / name)
        specs[key] = SourceSpec(
            key=key,
            filename=name,
            url="synthetic",
            size_bytes=(raw / name).stat().st_size,
            md5=md5,
            sha256=sha,
            licence="CC0-1.0",
            description="synthetic",
        )
    return specs


class FakeResponse(io.BytesIO):
    """In-memory HTTP response usable as a context manager."""


def fake_vep_opener(calls: list[urllib.request.Request]) -> checkpoint.JsonOpener:
    """Return a VEP opener: variants at 110 kb hit S1, at 210 kb hit S2."""

    def opener(request: urllib.request.Request) -> BinaryIO:
        calls.append(request)
        data = request.data
        assert isinstance(data, bytes)
        inputs = json.loads(data)["variants"]
        payload = []
        for item in inputs:
            pos = int(item.split()[1])
            gene = {110_000: 1, 210_000: 2}.get(pos)
            consequences = []
            if gene is not None:
                consequences = [
                    {
                        "gene_id": ensg(gene),
                        "hgnc_id": gene,
                        "gene_symbol": f"S{gene}",
                        "biotype": "protein_coding",
                        "consequence_terms": ["missense_variant"],
                        "canonical": 1,
                    },
                    {
                        "gene_id": ensg(gene),
                        "consequence_terms": ["stop_gained"],
                        "canonical": 0,
                    },
                ]
            payload.append({"input": item, "transcript_consequences": consequences})
        return FakeResponse(json.dumps(payload).encode())

    return opener


@pytest.fixture()
def vep_opener() -> tuple[checkpoint.JsonOpener, list[urllib.request.Request]]:
    """Return a fake VEP opener and the list recording its requests."""
    calls: list[urllib.request.Request] = []
    return fake_vep_opener(calls), calls


@pytest.fixture()
def synthetic_raw(tmp_path: Path) -> tuple[Path, dict[str, SourceSpec]]:
    """Write the synthetic raw inputs and return the directory and specs."""
    raw = tmp_path / "raw"
    return raw, build_raw_dir(raw)


@pytest.fixture()
def synthetic_phase2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Phase2Config:
    """Build a synthetic raw directory, patch the registry, return a config."""
    specs = build_raw_dir(tmp_path / "raw")
    monkeypatch.setattr(registry, "SOURCES", specs)
    monkeypatch.setattr(checkpoint, "SOURCES", specs)
    return Phase2Config.model_validate(
        {
            "raw_dir": tmp_path / "raw",
            "out_dir": tmp_path / "out",
            "strong_phenotype": {"energy_test_p_max": 0.05, "anderson_darling_min": 50},
            "finemap": {
                "method": "SUSIE",
                "pip_min": 0.5,
                "drop_low_confidence": True,
                "locus_pad_bp": 150_000,
                "coding_consequences": ["missense_variant", "stop_gained"],
            },
            "cross_fit": {"n_chromosome_groups": 2},
            "power_rule": {"locus_top1_min": 150, "gene_auprc_min": 50},
            "traits": [
                {
                    "name": "A",
                    "magma": "UKB.trait_A",
                    "finemap": "TA",
                    "group": "erythroid_megakaryocyte",
                    "cluster": "erythroid",
                },
                {
                    "name": "B",
                    "magma": "UKB.trait_B",
                    "finemap": "TB",
                    "group": "non_blood",
                    "cluster": "lipid",
                },
                {
                    "name": "C",
                    "magma": "UKB.trait_B",
                    "finemap": None,
                    "group": "non_blood",
                    "cluster": "lipid",
                },
            ],
            "open_targets": {"erythroid_megakaryocyte": "platelet|red cell"},
        }
    )
