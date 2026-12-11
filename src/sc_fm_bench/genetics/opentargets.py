"""Open Targets Genetics gold-standard genes (secondary truth set)."""

from pathlib import Path

import pandas as pd

from sc_fm_bench.genetics.idmap import map_ensembl_to_hgnc
from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

GENE_COL = "gold_standard_info.gene_id"
CHROM_COL = "sentinel_variant.locus_GRCh37.chromosome"
POS_COL = "sentinel_variant.locus_GRCh37.position"
TRAIT_COLS = ["trait_info.standard_trait_name", "trait_info.reported_trait_name"]


def load_gold_standards(path: Path) -> pd.DataFrame:
    """Read the gold-standard table with the columns used here.

    Parameters
    ----------
    path
        ``gwas_gold_standards.191108.tsv``.

    Returns
    -------
    pandas.DataFrame
        Columns ``ensembl_id``, ``chromosome``, ``pos``, ``trait_text`` and
        ``confidence``.
    """
    raw = pd.read_csv(path, sep="\t", dtype={CHROM_COL: str})
    trait_text = (
        raw[TRAIT_COLS[0]].fillna("") + " | " + raw[TRAIT_COLS[1]].fillna("")
    ).str.lower()
    return pd.DataFrame(
        {
            "ensembl_id": raw[GENE_COL].astype(str),
            "chromosome": raw[CHROM_COL].astype(str),
            "pos": pd.to_numeric(raw[POS_COL], errors="coerce"),
            "trait_text": trait_text,
            "confidence": raw["gold_standard_info.highest_confidence"],
        }
    )


def gold_standard_summary(
    gold: pd.DataFrame,
    patterns: dict[str, str],
    genes: pd.DataFrame,
    hgnc: pd.DataFrame,
    pad_bp: int,
) -> dict[str, dict[str, int]]:
    """Count gold-standard genes and evaluable loci per trait group.

    A locus is the sentinel variant padded by ``pad_bp``; it is evaluable when
    its gene is in the universe and at least one other universe gene overlaps
    the window. Loci with the same gene and chromosome are counted once.

    Parameters
    ----------
    gold
        Output of :func:`load_gold_standards`.
    patterns
        Trait group -> case-insensitive regex on the trait text.
    genes
        Universe gene table (``chromosome``, ``start``, ``stop``).
    hgnc
        Output of :func:`sc_fm_bench.genetics.idmap.load_hgnc`.
    pad_bp
        Half-width of the sentinel window.

    Returns
    -------
    dict
        Group -> counts (``rows``, ``genes``, ``genes_in_universe``,
        ``evaluable_loci``).
    """
    mapping, _ = map_ensembl_to_hgnc(gold["ensembl_id"], hgnc, name="OT")
    gold = gold.assign(hgnc_ensembl=gold["ensembl_id"].map(mapping))
    universe = set(genes.index)
    out: dict[str, dict[str, int]] = {}
    for group, pattern in patterns.items():
        rows = gold[gold["trait_text"].str.contains(pattern, regex=True)]
        in_u = rows[rows["hgnc_ensembl"].isin(universe)].dropna(subset=["pos"])
        in_u = in_u.drop_duplicates(["hgnc_ensembl", "chromosome"])
        evaluable = 0
        for chrom, pos in zip(in_u["chromosome"], in_u["pos"], strict=True):
            lo, hi = float(pos) - pad_bp, float(pos) + pad_bp
            overlap = genes[
                (genes["chromosome"] == chrom)
                & (genes["stop"] >= lo)
                & (genes["start"] <= hi)
            ]
            evaluable += int(len(overlap) > 1)
        out[group] = {
            "rows": len(rows),
            "genes": int(rows["ensembl_id"].nunique()),
            "genes_in_universe": int(in_u["hgnc_ensembl"].nunique()),
            "evaluable_loci": evaluable,
        }
        logger.info("Open Targets %s: %s", group, out[group])
    return out
