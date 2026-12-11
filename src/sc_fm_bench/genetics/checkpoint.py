"""Phase 2 checkpoint 0: assemble data, build the universe and truth, count power.

Run with ``python -m sc_fm_bench.genetics.checkpoint --config
configs/phase2/checkpoint0.yaml``. Writes ``checkpoint0.json``, the universe
table and the truth tables under the configured ``out_dir``. No model is fitted
and no predicted profile is read here.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from sc_fm_bench.genetics.config import Phase2Config, PowerRule
from sc_fm_bench.genetics.finemap import (
    JsonOpener,
    annotate_vep,
    build_truth,
    coding_hits,
    define_loci,
    evaluable_loci,
    filter_finemap,
    high_pip_variants,
    read_finemap_sample_sizes,
    unique_loci,
)
from sc_fm_bench.genetics.idmap import load_hgnc
from sc_fm_bench.genetics.magma import read_magma_genes
from sc_fm_bench.genetics.opentargets import gold_standard_summary, load_gold_standards
from sc_fm_bench.genetics.perturb import (
    add_perturbation_covariates,
    collapse_to_genes,
    read_bulk_metadata,
)
from sc_fm_bench.genetics.registry import SOURCES, source_path, verify_source
from sc_fm_bench.genetics.universe import build_universe
from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

BLOOD_GROUPS = ("erythroid_megakaryocyte", "lymphoid_myeloid")
METRIC_LOCUS = "locus top-1 / top-2 accuracy"
METRIC_GENE = "gene-level AUPRC + top-decile enrichment (CMH pooled)"
METRIC_MAGMA = "held-out-chromosome prediction of covariate-residualised MAGMA z"


def recommend_primary_metric(n_units: int, rule: PowerRule) -> str:
    """Apply the pre-registered power rule.

    Parameters
    ----------
    n_units
        Unique evaluable loci after deduplicating correlated traits.
    rule
        Thresholds.

    Returns
    -------
    str
        The primary metric.
    """
    if n_units >= rule.locus_top1_min:
        return METRIC_LOCUS
    if n_units >= rule.gene_auprc_min:
        return METRIC_GENE
    return METRIC_MAGMA


def _bulk_summary(obs: pd.DataFrame, genes: pd.DataFrame) -> dict[str, int]:
    """Return row and gene counts for a pseudobulk table."""
    targeting = obs[~obs["is_control"]]
    return {
        "rows": len(obs),
        "control_rows": int(obs["is_control"].sum()),
        "targeting_rows": len(targeting),
        "targeting_rows_without_ensembl": int(targeting["ensembl_id"].isna().sum()),
        "unique_target_genes": len(genes),
        "genes_with_multiple_rows": int((genes["n_rows"] > 1).sum()),
        "strong_phenotype_genes": int(genes["strong_phenotype"].sum()),
    }


def _positives(high_pip: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """Join high-PIP variants with their coding gene hits."""
    merged = high_pip.merge(hits, on="variant", how="inner")
    return merged.rename(columns={"end": "pos"})[
        ["trait", "chromosome", "pos", "variant", "ensembl_id"]
    ]


def run_checkpoint0(
    config: Phase2Config,
    *,
    verify_checksums: bool = True,
    vep_opener: JsonOpener | None = None,
) -> dict[str, Any]:
    """Run checkpoint 0 end to end and write its outputs.

    Parameters
    ----------
    config
        Phase 2 configuration.
    verify_checksums
        Verify MD5/SHA-256 of every registered input (sizes are always checked).
    vep_opener
        Optional HTTP opener for the VEP REST API (tests inject a fake).

    Returns
    -------
    dict
        The checkpoint 0 report (also written to ``checkpoint0.json``).
    """
    raw, out = config.raw_dir, config.out_dir
    interim = out / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    for spec in SOURCES.values():
        if spec.key != "ukbb_finemap_tarball":
            verify_source(spec, raw, checksum=verify_checksums)

    hgnc = load_hgnc(source_path("hgnc", raw))
    strong = config.strong_phenotype
    gwps_obs, gwps_var = read_bulk_metadata(source_path("gwps_bulk", raw))
    gwps = add_perturbation_covariates(
        collapse_to_genes(gwps_obs),
        strong.energy_test_p_max,
        strong.anderson_darling_min,
    )
    ess_obs, _ = read_bulk_metadata(source_path("essential_bulk", raw))
    essential = add_perturbation_covariates(
        collapse_to_genes(ess_obs),
        strong.energy_test_p_max,
        strong.anderson_darling_min,
    )

    magma_zip = source_path("magma_outputs", raw)
    magma = {t.name: read_magma_genes(magma_zip, t.magma) for t in config.traits}
    reference = magma[config.traits[0].name]
    universe = build_universe(
        gwps, gwps_var, reference, hgnc, essential, config.cross_fit.n_chromosome_groups
    )
    genes = universe.genes
    genes.to_parquet(out / "universe.parquet")
    entrez_in_u = set(genes["entrez_id"])

    fm_cfg = config.finemap
    fm_traits = [t for t in config.traits if t.finemap is not None]
    finemap = filter_finemap(
        source_path("ukbb_finemap_bed", raw),
        [str(t.finemap) for t in fm_traits],
        interim / "finemap_selected.parquet",
    )
    high_pip = high_pip_variants(
        finemap, fm_cfg.method, fm_cfg.pip_min, fm_cfg.drop_low_confidence
    )
    annotations = annotate_vep(
        high_pip["variant"], interim / "vep_grch37_canonical.jsonl.gz", vep_opener
    )
    hits = coding_hits(annotations, fm_cfg.coding_consequences, hgnc)
    positives = _positives(high_pip, hits)
    loci = define_loci(finemap, fm_cfg.method, fm_cfg.pip_min, fm_cfg.locus_pad_bp)
    truth = build_truth(loci, positives, genes)
    evaluable = evaluable_loci(truth)
    code_to_name = {str(t.finemap): t.name for t in fm_traits}
    truth.assign(trait_name=truth["trait"].map(code_to_name)).to_parquet(
        out / "truth_finemap.parquet", index=False
    )

    cluster_of = {str(t.finemap): t.cluster for t in fm_traits}
    group_of = {str(t.finemap): t.group for t in fm_traits}
    per_cluster = unique_loci(evaluable, cluster_of)
    finemap_n = read_finemap_sample_sizes(source_path("ukbb_finemap_traits", raw))
    strong_ids = set(genes.index[genes["strong_phenotype"]])
    per_trait: list[dict[str, Any]] = []
    for trait in config.traits:
        table = magma[trait.name]
        row: dict[str, Any] = {
            "trait": trait.name,
            "magma_stem": trait.magma,
            "finemap_trait": trait.finemap,
            "group": trait.group,
            "cluster": trait.cluster,
            "magma_median_n": int(table["N"].median()),
            "magma_genes": len(table),
            "magma_genes_in_universe": int(table["GENE"].isin(entrez_in_u).sum()),
        }
        if trait.finemap is not None:
            code = trait.finemap
            pos_t = positives[positives["trait"] == code]
            truth_t = truth[truth["trait"] == code]
            pos_u = set(truth_t.loc[truth_t["label"] == 1, "ensembl_id"])
            row |= {
                "finemap_n": finemap_n.get(code),
                "finemap_loci": int((loci["trait"] == code).sum()),
                "high_pip_variants": int((high_pip["trait"] == code).sum()),
                "coding_high_pip_variants": int(pos_t["variant"].nunique()),
                "positive_genes_any": int(pos_t["ensembl_id"].nunique()),
                "positive_genes_in_universe": len(pos_u),
                "positive_genes_in_strong_subset": len(pos_u & strong_ids),
                "loci_with_positive_in_universe": int(
                    truth_t.loc[truth_t["label"] == 1, "locus_id"].nunique()
                ),
                "evaluable_loci": int((evaluable["trait"] == code).sum()),
            }
        per_trait.append(row)

    clusters: dict[str, int] = {}
    for cluster, frame in per_cluster.groupby(per_cluster["trait"].map(cluster_of)):
        clusters[str(cluster)] = int(frame["unit_id"].nunique())
    groups: dict[str, int] = {}
    for group in sorted(set(group_of.values())):
        sub = evaluable[evaluable["trait"].map(group_of) == group]
        groups[group] = int(
            unique_loci(sub, dict.fromkeys(cluster_of, group))["unit_id"].nunique()
        )
    blood = evaluable[evaluable["trait"].map(group_of).isin(BLOOD_GROUPS)]
    blood_units = int(
        unique_loci(blood, dict.fromkeys(cluster_of, "blood"))["unit_id"].nunique()
    )
    gold = load_gold_standards(source_path("ot_gold_standards", raw))
    ot = gold_standard_summary(
        gold, config.open_targets, genes, hgnc, fm_cfg.locus_pad_bp
    )
    in_essential = genes["essential"]
    report: dict[str, Any] = {
        "status": "checkpoint 0 (data assembly only; no model fitted)",
        "date": date.today().isoformat(),
        "sources": {
            k: {
                "filename": s.filename,
                "size_bytes": s.size_bytes,
                "md5": s.md5,
                "licence": s.licence,
            }
            for k, s in SOURCES.items()
        },
        "gwps": _bulk_summary(gwps_obs, gwps) | {"readout_genes": len(gwps_var)},
        "essential": _bulk_summary(ess_obs, essential),
        "universe": {
            "size": len(genes),
            "steps": [s.to_dict() for s in universe.steps],
            "strong_phenotype": int(genes["strong_phenotype"].sum()),
            "strong_phenotype_fraction": round(
                float(genes["strong_phenotype"].mean()), 4
            ),
            "in_essential_screen": int(in_essential.sum()),
            "strong_and_in_essential_screen": int(
                (genes["strong_phenotype"] & in_essential).sum()
            ),
            "cv_groups": {
                str(g): sorted(map(str, frame["chromosome"].unique()), key=_chrom_key)
                for g, frame in genes.groupby("cv_group")
            },
            "cv_group_sizes": genes["cv_group"].value_counts().sort_index().tolist(),
        },
        "finemap": {
            "method": fm_cfg.method,
            "pip_min": fm_cfg.pip_min,
            "high_pip_unique_variants": int(high_pip["variant"].nunique()),
            "variants_with_canonical_transcript": int(annotations["variant"].nunique()),
            "coding_variant_gene_pairs": len(hits),
        },
        "per_trait": per_trait,
        "unique_loci_per_cluster": clusters,
        "unique_loci_per_group": groups,
        "unique_loci_blood_pooled": blood_units,
        "open_targets": ot,
        "recommended_primary_metric": recommend_primary_metric(
            blood_units, config.power_rule
        ),
    }
    (out / "checkpoint0.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Wrote %s", out / "checkpoint0.json")
    return report


def _chrom_key(chrom: str) -> tuple[int, str]:
    """Sort key placing numeric chromosomes first in numeric order."""
    return (int(chrom), "") if chrom.isdigit() else (100, chrom)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point.

    Parameters
    ----------
    argv
        Arguments (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args(argv)
    config = Phase2Config.from_yaml(args.config)
    run_checkpoint0(config, verify_checksums=not args.skip_checksums)


if __name__ == "__main__":  # pragma: no cover
    main()
