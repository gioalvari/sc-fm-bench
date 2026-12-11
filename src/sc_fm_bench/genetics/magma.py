"""Loaders for MAGMA v1.08 gene-analysis outputs (Perturbscape release).

``MAGMA_outputs.zip`` holds ``MAGMA/{stem}.sumstats.gene_trait.genes.out``
files with whitespace-separated columns ``GENE CHR START STOP NSNPS NPARAM N
ZSTAT P``; ``GENE`` is an Entrez ID and coordinates are GRCh37 (NCBI 37.3).
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

MAGMA_MEMBER_TEMPLATE = "MAGMA/{stem}.sumstats.gene_trait.genes.out"
MAGMA_COLUMNS = ["GENE", "CHR", "START", "STOP", "NSNPS", "NPARAM", "N", "ZSTAT", "P"]
DENSITY_WINDOW_BP = 1_000_000


def list_magma_traits(zip_path: Path) -> list[str]:
    """List the trait stems with a ``.genes.out`` file in the archive.

    Parameters
    ----------
    zip_path
        ``MAGMA_outputs.zip``.

    Returns
    -------
    list of str
        Sorted trait stems (macOS resource-fork entries are ignored).
    """
    suffix = ".sumstats.gene_trait.genes.out"
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    return sorted(
        Path(name).name.removesuffix(suffix)
        for name in names
        if name.startswith("MAGMA/") and name.endswith(suffix)
    )


def read_magma_genes(zip_path: Path, stem: str) -> pd.DataFrame:
    """Read one MAGMA ``.genes.out`` table from the archive.

    Parameters
    ----------
    zip_path
        ``MAGMA_outputs.zip``.
    stem
        Trait stem, for example ``"UKB_460K.blood_RED_COUNT"``.

    Returns
    -------
    pandas.DataFrame
        The MAGMA table with ``GENE`` as a string Entrez ID and ``CHR`` as a
        string chromosome.

    Raises
    ------
    KeyError
        If the trait is not in the archive.
    """
    member = MAGMA_MEMBER_TEMPLATE.format(stem=stem)
    with zipfile.ZipFile(zip_path) as archive:
        try:
            handle = archive.open(member)
        except KeyError:
            raise KeyError(f"{stem!r} not found in {zip_path.name}") from None
        with handle:
            frame = pd.read_csv(handle, sep=r"\s+", dtype={"GENE": str, "CHR": str})
    missing = set(MAGMA_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{member}: missing columns {sorted(missing)}")
    logger.info("Read MAGMA %s: %d genes", stem, len(frame))
    return frame[MAGMA_COLUMNS]


def local_gene_density(
    frame: pd.DataFrame, window_bp: int = DENSITY_WINDOW_BP
) -> pd.Series:
    """Count genes whose midpoint lies within ``window_bp`` of each gene midpoint.

    Parameters
    ----------
    frame
        Table with ``CHR``, ``START`` and ``STOP`` columns.
    window_bp
        Half-width of the window in base pairs.

    Returns
    -------
    pandas.Series
        Number of other genes in the window, aligned with ``frame``.
    """
    mid = (frame["START"].to_numpy() + frame["STOP"].to_numpy()) / 2.0
    counts = np.zeros(len(frame), dtype=int)
    chrom = frame["CHR"].to_numpy()
    for value in pd.unique(chrom):
        idx = np.flatnonzero(chrom == value)
        order = idx[np.argsort(mid[idx])]
        sorted_mid = mid[order]
        lo = np.searchsorted(sorted_mid, sorted_mid - window_bp, side="left")
        hi = np.searchsorted(sorted_mid, sorted_mid + window_bp, side="right")
        counts[order] = hi - lo - 1
    return pd.Series(counts, index=frame.index, name="local_gene_density")
