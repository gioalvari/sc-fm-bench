"""Fine-mapping truth set (UK Biobank 94-trait release, SuSiE / FINEMAP).

Weeks et al.-style construction: a gene is a positive for a trait when a
fine-mapped variant with PIP above a threshold has a protein-altering
consequence on the gene's canonical transcript (Ensembl VEP, GRCh37). Loci
are 95% credible sets (and high-PIP variants) padded by a fixed window and
merged; every other universe gene overlapping a locus is a negative.
"""

import gzip
import json
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

FINEMAP_COLUMNS = [
    "chromosome",
    "start",
    "end",
    "variant",
    "rsid",
    "allele1",
    "allele2",
    "minorallele",
    "cohort",
    "model_marginal",
    "method",
    "trait",
    "region",
    "maf",
    "beta_marginal",
    "se_marginal",
    "chisq_marginal",
    "pip",
    "cs_id",
    "beta_posterior",
    "sd_posterior",
    "LD_HWE",
    "LD_SV",
]
KEEP_COLUMNS = ["chromosome", "end", "variant", "method", "trait", "region", "pip"]
KEEP_COLUMNS += ["cs_id", "LD_HWE", "LD_SV"]
VEP_URL = "https://grch37.rest.ensembl.org/vep/homo_sapiens/region?canonical=1"
VEP_BATCH = 200
VEP_TIMEOUT_SECONDS = 120

JsonOpener = Callable[[urllib.request.Request], BinaryIO]


def normalise_chrom(values: pd.Series) -> pd.Series:
    """Return chromosome labels as strings without a ``chr`` prefix.

    Parameters
    ----------
    values
        Chromosome labels such as ``"chr1"``, ``1`` or ``"X"``.

    Returns
    -------
    pandas.Series
        Labels such as ``"1"`` or ``"X"``.
    """
    return values.astype(str).str.removeprefix("chr")


def filter_finemap(
    bed_gz: Path,
    traits: Iterable[str],
    out_path: Path,
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    """Stream the release table, keeping selected traits and informative rows.

    Kept rows are variants in a 95% credible set or with PIP > 0.1, for both
    fine-mapping methods. The filtered table is cached as Parquet.

    Parameters
    ----------
    bed_gz
        ``UKBB_94traits_release1.bed.gz`` (headerless, tab-separated).
    traits
        Fine-mapping trait codes to keep.
    out_path
        Parquet cache path; returned directly when it already exists.
    chunksize
        Rows per streamed chunk.

    Returns
    -------
    pandas.DataFrame
        Filtered rows with :data:`KEEP_COLUMNS` and a normalised chromosome.
    """
    if out_path.exists():
        return pd.read_parquet(out_path)
    wanted = set(traits)
    parts: list[pd.DataFrame] = []
    reader = pd.read_csv(
        bed_gz,
        sep="\t",
        header=None,
        names=FINEMAP_COLUMNS,
        usecols=KEEP_COLUMNS,
        chunksize=chunksize,
        dtype={"chromosome": str, "trait": str, "method": str, "cs_id": int},
    )
    for i, chunk in enumerate(reader):
        keep = chunk["trait"].isin(wanted) & (
            (chunk["cs_id"] != -1) | (chunk["pip"] > 0.1)
        )
        parts.append(chunk.loc[keep])
        if i % 10 == 0:
            logger.info(
                "Fine-mapping chunk %d: kept %d rows so far", i, sum(map(len, parts))
            )
    frame = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=KEEP_COLUMNS)
    )
    frame["chromosome"] = normalise_chrom(frame["chromosome"])
    for flag in ("LD_HWE", "LD_SV"):
        frame[flag] = frame[flag].astype(str).str.upper() == "TRUE"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    logger.info("Cached %d fine-mapping rows to %s", len(frame), out_path)
    return frame


def read_finemap_sample_sizes(path: Path) -> dict[str, int]:
    """Read GWAS sample sizes from the release trait table.

    Parameters
    ----------
    path
        ``UKBB_94traits_release1.traits`` (tab-separated, with header).

    Returns
    -------
    dict of str to int
        Trait code -> sample size.
    """
    table = pd.read_csv(path, sep="\t", usecols=["trait", "n"])
    return {str(t): int(n) for t, n in zip(table["trait"], table["n"], strict=True)}


def high_pip_variants(
    finemap: pd.DataFrame, method: str, pip_min: float, drop_low_confidence: bool
) -> pd.DataFrame:
    """Return fine-mapped variants above a PIP threshold for one method.

    Parameters
    ----------
    finemap
        Output of :func:`filter_finemap`.
    method
        ``"SUSIE"`` or ``"FINEMAP"``.
    pip_min
        Strict PIP threshold.
    drop_low_confidence
        Drop variants flagged ``LD_HWE`` or ``LD_SV``.

    Returns
    -------
    pandas.DataFrame
        Matching rows (one per trait and variant).
    """
    keep = (finemap["method"] == method) & (finemap["pip"] > pip_min)
    if drop_low_confidence:
        keep &= ~(finemap["LD_HWE"] | finemap["LD_SV"])
    return finemap.loc[keep].drop_duplicates(["trait", "variant"])


def vep_input(variant: str) -> str:
    """Convert a ``chr:pos:ref:alt`` identifier to a VEP region string.

    Parameters
    ----------
    variant
        Identifier such as ``"chr1:759600:AGT:A"``.

    Returns
    -------
    str
        VCF-like VEP input, for example ``"1 759600 . AGT A . . ."``.
    """
    chrom, pos, ref, alt = variant.split(":")
    return f"{chrom.removeprefix('chr')} {pos} . {ref} {alt} . . ."


def _default_opener(request: urllib.request.Request) -> BinaryIO:
    """Open ``request`` with the standard library (HTTPS, verified TLS)."""
    response: BinaryIO = urllib.request.urlopen(request, timeout=VEP_TIMEOUT_SECONDS)
    return response


def annotate_vep(
    variants: Iterable[str],
    cache_path: Path,
    opener: JsonOpener | None = None,
    url: str = VEP_URL,
    batch_size: int = VEP_BATCH,
) -> pd.DataFrame:
    """Annotate variants with canonical-transcript consequences via Ensembl VEP.

    Results are cached as gzipped JSON lines keyed by variant, so only new
    variants hit the REST API.

    Parameters
    ----------
    variants
        ``chr:pos:ref:alt`` identifiers (GRCh37).
    cache_path
        ``.jsonl.gz`` cache file.
    opener
        Callable performing the HTTP request (injectable for tests).
    url
        VEP region endpoint.
    batch_size
        Variants per POST request (REST limit is 200).

    Returns
    -------
    pandas.DataFrame
        One row per variant and canonical transcript with ``variant``,
        ``gene_id``, ``hgnc_id``, ``gene_symbol``, ``biotype`` and
        ``consequences`` (``|``-joined terms).
    """
    open_fn = opener or _default_opener
    cache: dict[str, list[dict[str, Any]]] = {}
    if cache_path.exists():
        with gzip.open(cache_path, "rt") as handle:
            for line in handle:
                record = json.loads(line)
                cache[record["variant"]] = record["transcripts"]
    todo = [v for v in dict.fromkeys(variants) if v not in cache]
    if todo:
        logger.info(
            "VEP: annotating %d new variants (%d cached)", len(todo), len(cache)
        )
    new_records: list[dict[str, Any]] = []
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        by_input = {vep_input(v): v for v in batch}
        body = json.dumps({"variants": list(by_input)}).encode()
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with open_fn(request) as response:
            payload = json.loads(response.read())
        for item in payload:
            variant = by_input.get(item.get("input", ""))
            if variant is None:
                continue
            transcripts = [
                {
                    "gene_id": tc.get("gene_id"),
                    "hgnc_id": tc.get("hgnc_id"),
                    "gene_symbol": tc.get("gene_symbol"),
                    "biotype": tc.get("biotype"),
                    "consequences": "|".join(tc.get("consequence_terms", [])),
                }
                for tc in item.get("transcript_consequences", [])
                if tc.get("canonical") == 1
            ]
            cache[variant] = transcripts
            new_records.append({"variant": variant, "transcripts": transcripts})
        for variant in batch:
            if variant not in cache:
                cache[variant] = []
                new_records.append({"variant": variant, "transcripts": []})
    if new_records:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache_path, "at") as handle:
            for record in new_records:
                handle.write(json.dumps(record) + "\n")
    rows = [
        {"variant": variant, **tc}
        for variant, transcripts in cache.items()
        for tc in transcripts
    ]
    columns = [
        "variant",
        "gene_id",
        "hgnc_id",
        "gene_symbol",
        "biotype",
        "consequences",
    ]
    return pd.DataFrame(rows, columns=columns)


def coding_hits(
    annotations: pd.DataFrame, coding_terms: Iterable[str], hgnc: pd.DataFrame
) -> pd.DataFrame:
    """Return variant -> gene pairs with a protein-altering canonical consequence.

    Genes are mapped to HGNC Ensembl IDs through the HGNC ID reported by VEP,
    falling back to the VEP Ensembl ID. Variants hitting more than one gene
    are dropped as ambiguous.

    Parameters
    ----------
    annotations
        Output of :func:`annotate_vep`.
    coding_terms
        Sequence Ontology terms counted as coding.
    hgnc
        Output of :func:`sc_fm_bench.genetics.idmap.load_hgnc`.

    Returns
    -------
    pandas.DataFrame
        Columns ``variant`` and ``ensembl_id``.
    """
    terms = set(coding_terms)
    hits = annotations[
        annotations["consequences"]
        .fillna("")
        .map(lambda c: bool(terms & set(c.split("|"))))
    ].copy()
    by_hgnc = hgnc.dropna(subset=["ensembl_gene_id"]).set_index("hgnc_id")[
        "ensembl_gene_id"
    ]
    hgnc_key = "HGNC:" + hits["hgnc_id"].astype("Int64").astype(str)
    hits["ensembl_id"] = hgnc_key.map(by_hgnc).fillna(hits["gene_id"])
    hits = hits.drop_duplicates(["variant", "ensembl_id"])
    n_genes = hits.groupby("variant")["ensembl_id"].transform("nunique")
    return hits.loc[n_genes == 1, ["variant", "ensembl_id"]].reset_index(drop=True)


def define_loci(
    finemap: pd.DataFrame, method: str, pip_min: float, pad_bp: int
) -> pd.DataFrame:
    """Build per-trait loci from credible sets and high-PIP variants.

    Each 95% credible set (and each variant with PIP > ``pip_min`` outside a
    credible set) spans ``[min pos, max pos]``; spans are padded by ``pad_bp``
    and overlapping windows are merged within each trait and chromosome.

    Parameters
    ----------
    finemap
        Output of :func:`filter_finemap`.
    method
        Fine-mapping method to use.
    pip_min
        PIP threshold for stand-alone variants.
    pad_bp
        Padding on each side in base pairs.

    Returns
    -------
    pandas.DataFrame
        Columns ``trait``, ``chromosome``, ``lo``, ``hi`` and ``locus_id``.
    """
    rows = finemap[finemap["method"] == method]
    in_cs = rows[rows["cs_id"] != -1]
    spans = (
        in_cs.groupby(["trait", "chromosome", "region", "cs_id"])["end"]
        .agg(["min", "max"])
        .reset_index()
    )
    solo = rows[(rows["cs_id"] == -1) & (rows["pip"] > pip_min)]
    solo_spans = solo.assign(min=solo["end"], max=solo["end"])
    spans = pd.concat(
        [
            spans[["trait", "chromosome", "min", "max"]],
            solo_spans[["trait", "chromosome", "min", "max"]],
        ],
        ignore_index=True,
    )
    spans["lo"] = (spans["min"] - pad_bp).clip(lower=0)
    spans["hi"] = spans["max"] + pad_bp
    loci: list[dict[str, object]] = []
    for (trait, chrom), group in spans.sort_values("lo").groupby(
        ["trait", "chromosome"]
    ):
        current_lo: int | None = None
        current_hi = 0
        for lo, hi in zip(group["lo"], group["hi"], strict=True):
            if current_lo is not None and lo <= current_hi:
                current_hi = max(current_hi, int(hi))
                continue
            if current_lo is not None:
                loci.append(
                    {
                        "trait": trait,
                        "chromosome": chrom,
                        "lo": current_lo,
                        "hi": current_hi,
                    }
                )
            current_lo, current_hi = int(lo), int(hi)
        if current_lo is not None:
            loci.append(
                {
                    "trait": trait,
                    "chromosome": chrom,
                    "lo": current_lo,
                    "hi": current_hi,
                }
            )
    out = pd.DataFrame(loci, columns=["trait", "chromosome", "lo", "hi"])
    out["locus_id"] = (
        out["trait"]
        + ":"
        + out["chromosome"]
        + ":"
        + out["lo"].astype(str)
        + "-"
        + out["hi"].astype(str)
    )
    return out


def build_truth(
    loci: pd.DataFrame,
    positives: pd.DataFrame,
    genes: pd.DataFrame,
) -> pd.DataFrame:
    """Label universe genes overlapping each locus.

    Parameters
    ----------
    loci
        Output of :func:`define_loci`.
    positives
        Columns ``trait``, ``chromosome``, ``pos`` and ``ensembl_id`` (one row
        per coding high-PIP variant and hit gene).
    genes
        Universe gene table indexed by Ensembl ID with ``chromosome``,
        ``start`` and ``stop`` (GRCh37).

    Returns
    -------
    pandas.DataFrame
        Columns ``trait``, ``locus_id``, ``chromosome``, ``ensembl_id``,
        ``label`` (1 positive, 0 negative) and ``n_positive_any`` (positives
        in the locus including genes outside the universe).
    """
    records: list[dict[str, object]] = []
    gene_tab = genes[["chromosome", "start", "stop"]].reset_index(names="ensembl_id")
    for locus in loci.itertuples(index=False):
        in_locus = positives[
            (positives["trait"] == locus.trait)
            & (positives["chromosome"] == locus.chromosome)
            & (positives["pos"] >= locus.lo)
            & (positives["pos"] <= locus.hi)
        ]
        if in_locus.empty:
            continue
        pos_genes = set(in_locus["ensembl_id"])
        overlap = gene_tab[
            (gene_tab["chromosome"] == locus.chromosome)
            & (gene_tab["stop"] >= locus.lo)
            & (gene_tab["start"] <= locus.hi)
        ]
        for gene in overlap["ensembl_id"]:
            records.append(
                {
                    "trait": locus.trait,
                    "locus_id": locus.locus_id,
                    "chromosome": locus.chromosome,
                    "ensembl_id": gene,
                    "label": int(gene in pos_genes),
                    "n_positive_any": len(pos_genes),
                }
            )
    columns = [
        "trait",
        "locus_id",
        "chromosome",
        "ensembl_id",
        "label",
        "n_positive_any",
    ]
    return pd.DataFrame(records, columns=columns)


def evaluable_loci(truth: pd.DataFrame) -> pd.DataFrame:
    """Summarise loci with >= 1 positive and >= 1 negative universe gene.

    Parameters
    ----------
    truth
        Output of :func:`build_truth`.

    Returns
    -------
    pandas.DataFrame
        One row per evaluable locus with ``trait``, ``locus_id``,
        ``chromosome``, ``n_genes``, ``n_pos`` and ``positives`` (frozenset).
    """
    if truth.empty:
        return pd.DataFrame(
            columns=["trait", "locus_id", "chromosome", "n_genes", "n_pos", "positives"]
        )
    grouped = truth.groupby(["trait", "locus_id", "chromosome"])
    summary = grouped.agg(
        n_genes=("label", "size"), n_pos=("label", "sum")
    ).reset_index()
    positive_rows = truth[truth["label"] == 1]
    pos = {
        str(locus): frozenset(map(str, frame["ensembl_id"]))
        for locus, frame in positive_rows.groupby("locus_id")
    }
    summary["positives"] = pd.Series(
        [pos.get(str(locus)) for locus in summary["locus_id"]],
        index=summary.index,
        dtype=object,
    )
    keep = (summary["n_pos"] >= 1) & (summary["n_genes"] > summary["n_pos"])
    return summary.loc[keep].reset_index(drop=True)


def unique_loci(loci: pd.DataFrame, trait_cluster: dict[str, str]) -> pd.DataFrame:
    """Deduplicate evaluable loci across correlated traits.

    Two loci from traits in the same cluster are the same unit when they are
    on the same chromosome and share a positive gene; units are the connected
    components of that relation.

    Parameters
    ----------
    loci
        Output of :func:`evaluable_loci` (any set of traits).
    trait_cluster
        Trait code -> correlated-trait cluster label. Pass a constant mapping
        to deduplicate across all traits.

    Returns
    -------
    pandas.DataFrame
        Copy of ``loci`` with a ``unit_id`` column.
    """
    out = loci.reset_index(drop=True).copy()
    parent = list(range(len(out)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[tuple[str, str, str], int] = {}
    rows = zip(out["trait"], out["chromosome"], out["positives"], strict=True)
    for i, (trait, chrom, positives) in enumerate(rows):
        cluster = trait_cluster.get(str(trait), str(trait))
        for gene in positives:
            key = (cluster, str(chrom), str(gene))
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    out["unit_id"] = [find(i) for i in range(len(out))]
    return out
