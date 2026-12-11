"""Tests for the fine-mapping truth set, Open Targets summary and checkpoint 0."""

import gzip
import json
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from sc_fm_bench.genetics import checkpoint
from sc_fm_bench.genetics.config import Phase2Config, PowerRule
from sc_fm_bench.genetics.finemap import (
    annotate_vep,
    build_truth,
    coding_hits,
    define_loci,
    evaluable_loci,
    filter_finemap,
    high_pip_variants,
    read_finemap_sample_sizes,
    unique_loci,
    vep_input,
)
from sc_fm_bench.genetics.idmap import load_hgnc
from sc_fm_bench.genetics.opentargets import gold_standard_summary, load_gold_standards
from sc_fm_bench.genetics.registry import SourceSpec

RawDir = tuple[Path, dict[str, SourceSpec]]
Vep = tuple[checkpoint.JsonOpener, list[urllib.request.Request]]
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_filter_and_high_pip(synthetic_raw: RawDir, tmp_path: Path) -> None:
    """Selected traits and informative rows are kept and cached."""
    raw, _ = synthetic_raw
    cache = tmp_path / "fm.parquet"
    bed = raw / "release1.1/UKBB_94traits_release1.bed.gz"
    frame = filter_finemap(bed, ["TA", "TB"], cache, chunksize=2)
    assert len(frame) == 4 and set(frame["trait"]) == {"TA", "TB"}
    assert frame["chromosome"].iloc[0] == "1" and frame["LD_HWE"].dtype == bool
    assert len(filter_finemap(bed, ["nothing"], cache)) == 4  # cached
    high = high_pip_variants(frame, "SUSIE", 0.5, drop_low_confidence=True)
    assert sorted(high["variant"]) == ["chr1:110000:A:G", "chr1:210000:A:G"]
    flagged = frame.assign(LD_SV=True)
    assert high_pip_variants(flagged, "SUSIE", 0.5, True).empty
    assert len(high_pip_variants(flagged, "SUSIE", 0.5, False)) == 2
    sizes = read_finemap_sample_sizes(raw / "release1.1/UKBB_94traits_release1.traits")
    assert sizes == {"TA": 1000, "TB": 900}


def test_vep_annotation_and_cache(tmp_path: Path, vep_opener: Vep) -> None:
    """VEP is called once per new variant; canonical transcripts are kept."""
    opener, calls = vep_opener
    cache = tmp_path / "vep.jsonl.gz"
    variants = ["chr1:110000:A:G", "chr1:210000:A:G", "chr1:5:A:G"]
    annotated = annotate_vep(variants, cache, opener, batch_size=2)
    assert len(calls) == 2
    assert set(annotated["variant"]) == {"chr1:110000:A:G", "chr1:210000:A:G"}
    assert annotated["consequences"].tolist() == ["missense_variant"] * 2
    again = annotate_vep(variants + ["chr1:110000:A:G"], cache, opener)
    assert len(calls) == 2 and len(again) == 2
    with gzip.open(cache, "rt") as handle:
        assert len(handle.readlines()) == 3
    assert vep_input("chr1:759600:AGT:A") == "1 759600 . AGT A . . ."


def test_coding_hits_maps_and_drops_ambiguous(synthetic_raw: RawDir) -> None:
    """HGNC IDs map to current Ensembl IDs; multi-gene variants are dropped."""
    raw, _ = synthetic_raw
    hgnc = load_hgnc(raw / "hgnc_complete_set.txt")
    annotations = pd.DataFrame(
        {
            "variant": ["v1", "v2", "v2", "v3", "v4"],
            "gene_id": ["ENSGX", "ENSGA", "ENSGB", "ENSGC", "ENSGD"],
            "hgnc_id": [1, None, None, 2, 3],
            "gene_symbol": ["S1", "A", "B", "S2", "S3"],
            "biotype": ["protein_coding"] * 5,
            "consequences": [
                "missense_variant|splice_region_variant",
                "stop_gained",
                "missense_variant",
                "synonymous_variant",
                None,
            ],
        }
    )
    hits = coding_hits(annotations, ["missense_variant", "stop_gained"], hgnc)
    assert hits.to_dict("records") == [
        {"variant": "v1", "ensembl_id": "ENSG00000000001"}
    ]


def test_loci_truth_and_dedupe() -> None:
    """Credible sets are padded and merged; truth labels genes in each locus."""
    finemap = pd.DataFrame(
        {
            "trait": ["T", "T", "T", "T", "U"],
            "chromosome": ["1", "1", "1", "1", "1"],
            "end": [1_000, 3_000, 50_000, 900_000, 1_000],
            "method": ["SUSIE"] * 5,
            "region": ["r"] * 5,
            "pip": [0.9, 0.1, 0.7, 0.2, 0.9],
            "cs_id": [1, 1, -1, -1, 1],
        }
    )
    loci = define_loci(finemap, "SUSIE", 0.5, pad_bp=10_000)
    assert loci[["trait", "lo", "hi"]].values.tolist() == [
        ["T", 0, 13_000],
        ["T", 40_000, 60_000],
        ["U", 0, 11_000],
    ]
    genes = pd.DataFrame(
        {
            "chromosome": ["1", "1", "1", "2"],
            "start": [500, 8_000, 45_000, 500],
            "stop": [1_500, 9_000, 46_000, 1_500],
        },
        index=["G1", "G2", "G3", "G4"],
    )
    positives = pd.DataFrame(
        {
            "trait": ["T", "T", "U"],
            "chromosome": ["1", "1", "1"],
            "pos": [1_000, 50_000, 1_000],
            "ensembl_id": ["G1", "G3", "G1"],
        }
    )
    truth = build_truth(loci, positives, genes)
    assert truth.groupby("locus_id")["label"].sum().tolist() == [1, 1, 1]
    evaluable = evaluable_loci(truth)
    assert evaluable["locus_id"].tolist() == ["T:1:0-13000", "U:1:0-11000"]
    assert evaluable["positives"].iloc[0] == frozenset({"G1"})
    same = unique_loci(evaluable, {"T": "c", "U": "c"})
    assert same["unit_id"].nunique() == 1
    apart = unique_loci(evaluable, {"T": "c", "U": "d"})
    assert apart["unit_id"].nunique() == 2
    empty = evaluable_loci(truth.iloc[0:0])
    assert empty.empty and "positives" in empty.columns


def test_gold_standard_summary(synthetic_raw: RawDir) -> None:
    """Gold-standard genes are counted per group and restricted to the universe."""
    raw, _ = synthetic_raw
    hgnc = load_hgnc(raw / "hgnc_complete_set.txt")
    gold = load_gold_standards(raw / "ot_gwas_gold_standards.191108.tsv")
    genes = pd.DataFrame(
        {
            "chromosome": ["1", "1"],
            "start": [100_000, 200_000],
            "stop": [120_000, 220_000],
        },
        index=["ENSG00000000001", "ENSG00000000002"],
    )
    summary = gold_standard_summary(
        gold, {"blood": "platelet|red cell", "none": "zzz"}, genes, hgnc, 150_000
    )
    assert summary["blood"] == {
        "rows": 2,
        "genes": 2,
        "genes_in_universe": 1,
        "evaluable_loci": 1,
    }
    assert summary["none"]["rows"] == 0


@pytest.mark.parametrize(
    ("n_units", "expected"),
    [
        (200, checkpoint.METRIC_LOCUS),
        (150, checkpoint.METRIC_LOCUS),
        (60, checkpoint.METRIC_GENE),
        (10, checkpoint.METRIC_MAGMA),
    ],
)
def test_power_rule(n_units: int, expected: str) -> None:
    """The pre-registered thresholds select the primary metric."""
    assert checkpoint.recommend_primary_metric(n_units, PowerRule()) == expected


def test_run_checkpoint0_end_to_end(
    synthetic_phase2: Phase2Config, vep_opener: Vep
) -> None:
    """Checkpoint 0 runs on synthetic inputs and writes its outputs."""
    opener, _ = vep_opener
    report = checkpoint.run_checkpoint0(synthetic_phase2, vep_opener=opener)
    out = synthetic_phase2.out_dir
    assert json.loads((out / "checkpoint0.json").read_text()) == report
    assert report["universe"]["size"] == 6
    assert report["universe"]["strong_phenotype"] == 3
    rows = {row["trait"]: row for row in report["per_trait"]}
    assert rows["A"]["evaluable_loci"] == 1 and rows["A"]["finemap_n"] == 1000
    assert rows["B"]["positive_genes_in_universe"] == 1
    assert "finemap_loci" not in rows["C"]
    assert report["unique_loci_per_cluster"] == {"erythroid": 1, "lipid": 1}
    assert report["unique_loci_blood_pooled"] == 1
    assert report["recommended_primary_metric"] == checkpoint.METRIC_MAGMA
    assert report["open_targets"]["erythroid_megakaryocyte"]["evaluable_loci"] == 1
    truth = pd.read_parquet(out / "truth_finemap.parquet")
    assert set(truth["trait_name"]) == {"A", "B"}
    assert (out / "universe.parquet").exists()


def test_main_and_shipped_config(
    synthetic_phase2: Phase2Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI parses arguments and the shipped YAML config validates."""
    shipped = Phase2Config.from_yaml(REPO_ROOT / "configs/phase2/checkpoint0.yaml")
    assert len(shipped.traits) == 13 and shipped.finemap.pip_min == 0.5
    seen: list[tuple[Phase2Config, bool]] = []

    def fake_run(config: Phase2Config, *, verify_checksums: bool) -> dict[str, object]:
        seen.append((config, verify_checksums))
        return {}

    monkeypatch.setattr(checkpoint, "run_checkpoint0", fake_run)
    path = tmp_path / "cfg.yaml"
    path.write_text(synthetic_phase2.model_dump_json())
    checkpoint.main(["--config", str(path), "--skip-checksums"])
    assert seen[0][1] is False and seen[0][0].traits[0].name == "A"


@pytest.mark.network
def test_vep_live(tmp_path: Path) -> None:
    """The live GRCh37 VEP endpoint flags a known LDLR missense variant."""
    annotated = annotate_vep(["chr19:11227602:C:T"], tmp_path / "vep.jsonl.gz")
    ldlr = annotated[annotated["gene_symbol"] == "LDLR"]
    assert not ldlr.empty
