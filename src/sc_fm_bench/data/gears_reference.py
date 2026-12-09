"""GEARS' own copy of Norman 2019, used only to audit split fidelity.

GEARS 0.1.2 ``PertData.load("norman")`` downloads ``norman.zip`` from Harvard
Dataverse (file 6154020; ``norman/perturb_processed.h5ad`` plus ``go.csv``),
then keeps only conditions whose genes are in its perturbation graph:
``gene2go_all.pkl`` (file 6153417) restricted to
``essential_all_data_pert_genes.pkl`` (file 6934320), see ``set_pert_genes``
and ``utils.filter_pert_in_go``. The split is computed on what remains.

Only ``obs["condition"]`` is read; the expression matrix is never loaded.
The two ``.pkl`` files are unpickled: they are fetched from the URLs GEARS
itself uses and verified by MD5 before loading.
"""

import pickle
import warnings
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path

import anndata as ad

from sc_fm_bench.data.download import data_dir, download_file
from sc_fm_bench.data.registry import DatasetSpec
from sc_fm_bench.logging import get_logger
from sc_fm_bench.tasks.split_gears import (
    GEARS_CONTROL,
    GEARS_SEPARATOR,
    GearsSplit,
    gears_simulation_split,
)

logger = get_logger(__name__)

DATAVERSE_URL = "https://dataverse.harvard.edu/api/access/datafile/{file_id}"
GEARS_SUBDIR = "gears"
GEARS_LICENSE = "MIT"
NORMAN_H5AD = "norman/perturb_processed.h5ad"
CONDITION_COL = "condition"

GEARS_FILES: dict[str, DatasetSpec] = {
    spec.key: spec
    for spec in (
        DatasetSpec(
            key="norman",
            filename="norman.zip",
            size_bytes=168_758_985,
            md5="cdc41d6050e619c37fd9dd44d440e2b4",
            description="GEARS-processed Norman 2019 (perturb_processed.h5ad).",
            record="dataverse:6154020",
            license=GEARS_LICENSE,
            download_url=DATAVERSE_URL.format(file_id=6154020),
        ),
        DatasetSpec(
            key="gene2go",
            filename="gene2go_all.pkl",
            size_bytes=9_462_558,
            md5="77c9af0c61c30ea4d7a85680f4d122dc",
            description="GEARS gene -> GO term map.",
            record="dataverse:6153417",
            license=GEARS_LICENSE,
            download_url=DATAVERSE_URL.format(file_id=6153417),
        ),
        DatasetSpec(
            key="essential_genes",
            filename="essential_all_data_pert_genes.pkl",
            size_bytes=558_811,
            md5="b7bc2a91ca513b86f27f090d963711a6",
            description="GEARS default perturbation-graph gene list.",
            record="dataverse:6934320",
            license=GEARS_LICENSE,
            download_url=DATAVERSE_URL.format(file_id=6934320),
        ),
    )
}


def gears_dir(root: Path | None = None) -> Path:
    """Return the cache directory of the GEARS reference files.

    Parameters
    ----------
    root
        Raw-data cache directory; defaults to :func:`data_dir`.

    Returns
    -------
    pathlib.Path
        ``<root>/gears``.
    """
    return (root or data_dir()) / GEARS_SUBDIR


def fetch_gears_norman(root: Path | None = None) -> Path:
    """Download (or verify) GEARS' Norman files and extract the ``.h5ad``.

    Parameters
    ----------
    root
        Raw-data cache directory; defaults to :func:`data_dir`.

    Returns
    -------
    pathlib.Path
        The GEARS cache directory.
    """
    directory = gears_dir(root)
    for spec in GEARS_FILES.values():
        download_file(spec, directory / spec.filename)
    h5ad = directory / NORMAN_H5AD
    if not h5ad.is_file():
        logger.info("Extracting %s", NORMAN_H5AD)
        with zipfile.ZipFile(directory / GEARS_FILES["norman"].filename) as archive:
            archive.extract(NORMAN_H5AD, directory)
    return directory


def read_conditions(h5ad: Path) -> list[str]:
    """Read per-cell ``obs["condition"]`` without loading the matrix.

    Parameters
    ----------
    h5ad
        GEARS ``perturb_processed.h5ad``.

    Returns
    -------
    list[str]
        One GEARS condition per cell, in file order.
    """
    with warnings.catch_warnings():
        # GEARS wrote the file with an old anndata (no encoding metadata).
        warnings.simplefilter("ignore", ad.OldFormatWarning)
        backed = ad.read_h5ad(h5ad, backed="r")
    try:
        return [str(value) for value in backed.obs[CONDITION_COL]]
    finally:
        backed.file.close()


def perturbation_graph_genes(gene2go: Path, essential_genes: Path) -> set[str]:
    """Return the genes of GEARS' default perturbation graph.

    Port of ``PertData.set_pert_genes`` with ``default_pert_graph=True``.

    Parameters
    ----------
    gene2go
        ``gene2go_all.pkl``.
    essential_genes
        ``essential_all_data_pert_genes.pkl``.

    Returns
    -------
    set[str]
        Genes that have GO annotations and are in the essential list.
    """
    with gene2go.open("rb") as handle:
        go_map = pickle.load(handle)  # noqa: S301 - MD5-verified GEARS file
    with essential_genes.open("rb") as handle:
        essential = pickle.load(handle)  # noqa: S301 - MD5-verified GEARS file
    return {str(gene) for gene in essential if gene in go_map}


def in_perturbation_graph(condition: str, genes: set[str]) -> bool:
    """Port of GEARS ``utils.filter_pert_in_go``.

    Parameters
    ----------
    condition
        GEARS condition (``"ctrl"``, ``"A+ctrl"``, ``"ctrl+A"``, ``"A+B"``).
    genes
        Perturbation-graph genes.

    Returns
    -------
    bool
        Whether GEARS keeps the condition.
    """
    if condition == GEARS_CONTROL:
        return True
    first, second = condition.split(GEARS_SEPARATOR)[:2]
    n_ctrl = (first == GEARS_CONTROL) + (second == GEARS_CONTROL)
    n_known = (first in genes) + (second in genes)
    return n_ctrl + n_known == 2


def filter_conditions(
    conditions: Iterable[str], genes: set[str]
) -> tuple[list[str], list[str]]:
    """Split conditions into those GEARS keeps and those it drops.

    Parameters
    ----------
    conditions
        GEARS conditions (duplicates allowed).
    genes
        Perturbation-graph genes.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(kept, dropped)``; ``kept`` preserves order and duplicates,
        ``dropped`` holds unique conditions, sorted.
    """
    kept: list[str] = []
    dropped: set[str] = set()
    for condition in conditions:
        if in_perturbation_graph(condition, genes):
            kept.append(condition)
        else:
            dropped.add(condition)
    return kept, sorted(dropped)


def gears_reference_split(
    conditions: Sequence[str],
    genes: set[str],
    seed: int = 1,
    train_gene_set_size: float = 0.75,
    combo_seen2_train_frac: float = 0.75,
) -> GearsSplit:
    """Reproduce GEARS' split of its own data (graph filter, then split).

    Parameters
    ----------
    conditions
        Per-cell GEARS conditions as stored in ``perturb_processed.h5ad``.
    genes
        Perturbation-graph genes (:func:`perturbation_graph_genes`).
    seed
        GEARS split seed.
    train_gene_set_size
        Fraction of perturbed genes treated as seen.
    combo_seen2_train_frac
        Fraction of seen-2 combos kept in training.

    Returns
    -------
    GearsSplit
        Split in GEARS labels.
    """
    kept, dropped = filter_conditions(conditions, genes)
    logger.info("GEARS graph filter drops %d conditions: %s", len(dropped), dropped)
    return gears_simulation_split(
        kept, seed, train_gene_set_size, combo_seen2_train_frac
    )
