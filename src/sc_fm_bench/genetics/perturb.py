"""Loaders for the Replogle et al. 2022 K562 pseudobulk Perturb-seq tables.

Row names have the form ``{idx}_{SYMBOL}_{TRANSCRIPT}_{ENSG}`` where
``TRANSCRIPT`` is ``P1P2``, ``P1``, ``P2``, ``non-targeting`` or, for a few
rows, an explicit transcript accession (which may itself contain an
underscore, for example ``NM_001159524``). Column names below are those of the
figshare ``*_normalized_bulk_01.h5ad`` files.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

NON_TARGETING = "non-targeting"
BOTH_PROMOTERS = "P1P2"
OBS_NAME_PATTERN = re.compile(r"^(\d+)_([^_]+)_(.+)_([^_]+)$")
OBS_COLUMNS = [
    "num_cells_filtered",
    "control_expr",
    "fold_expr",
    "core_control",
    "energy_test_p_value",
    "anderson_darling_counts",
    "mann_whitney_counts",
]


@dataclass(frozen=True)
class ObsName:
    """Parsed pseudobulk row name.

    Parameters
    ----------
    index
        Numeric row index from the screen.
    symbol
        Gene symbol (``non-targeting`` for controls).
    transcript
        ``P1P2``/``P1``/``P2``, a transcript accession, or ``non-targeting``.
    ensembl_id
        Ensembl gene ID, or ``None`` when missing or non-targeting.
    """

    index: int
    symbol: str
    transcript: str
    ensembl_id: str | None

    @property
    def is_control(self) -> bool:
        """Return whether the row is a non-targeting control."""
        return self.symbol == NON_TARGETING


def parse_obs_name(name: str) -> ObsName:
    """Parse one pseudobulk row name.

    Parameters
    ----------
    name
        Row name such as ``"0_A1BG_P1_ENSG00000121410"``.

    Returns
    -------
    ObsName
        Parsed fields.

    Raises
    ------
    ValueError
        If ``name`` does not match the expected pattern.
    """
    match = OBS_NAME_PATTERN.match(name)
    if match is None:
        raise ValueError(f"Unparseable pseudobulk row name: {name!r}")
    index, symbol, transcript, ensembl = match.groups()
    ensembl_id = ensembl if ensembl.startswith("ENSG") else None
    return ObsName(int(index), symbol, transcript, ensembl_id)


def read_bulk_metadata(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read row and column metadata of a pseudobulk ``.h5ad`` without the matrix.

    Parameters
    ----------
    path
        Pseudobulk ``.h5ad`` file.

    Returns
    -------
    obs : pandas.DataFrame
        Per-row metadata with parsed ``symbol``, ``transcript`` and
        ``ensembl_id`` columns added.
    var : pandas.DataFrame
        Readout-gene metadata indexed by Ensembl ID (``gene_name`` column).
    """
    import anndata

    adata = anndata.read_h5ad(path, backed="r")
    try:
        obs = adata.obs.copy()
        var = adata.var.copy()
    finally:
        adata.file.close()
    parsed = [parse_obs_name(str(name)) for name in obs.index]
    obs["symbol"] = [p.symbol for p in parsed]
    obs["transcript"] = [p.transcript for p in parsed]
    obs["ensembl_id"] = [p.ensembl_id for p in parsed]
    obs["is_control"] = [p.is_control for p in parsed]
    logger.info("Read %s: %d rows x %d readout genes", path.name, len(obs), len(var))
    return obs, var


def collapse_to_genes(obs: pd.DataFrame) -> pd.DataFrame:
    """Keep one representative row per targeted gene.

    Selection rule (fixed in the protocol): prefer the ``P1P2`` row; otherwise
    the row with the lowest ``fold_expr`` (strongest on-target knockdown);
    ties broken by more filtered cells. Controls and rows without an Ensembl
    ID are dropped.

    Parameters
    ----------
    obs
        Output of :func:`read_bulk_metadata`.

    Returns
    -------
    pandas.DataFrame
        One row per Ensembl ID, indexed by ``ensembl_id``; ``row_name`` keeps
        the original row name and ``n_rows`` the number of rows per gene.
    """
    targets = obs[~obs["is_control"] & obs["ensembl_id"].notna()].copy()
    targets["row_name"] = targets.index.astype(str)
    targets["_not_both"] = targets["transcript"] != BOTH_PROMOTERS
    targets["_fold"] = targets["fold_expr"].fillna(float("inf"))
    targets["_cells"] = -targets["num_cells_filtered"].fillna(0)
    n_rows = targets.groupby("ensembl_id").size()
    ordered = targets.sort_values(["ensembl_id", "_not_both", "_fold", "_cells"])
    genes = ordered.drop_duplicates("ensembl_id").set_index("ensembl_id")
    genes = genes.drop(columns=["_not_both", "_fold", "_cells"])
    genes["n_rows"] = n_rows.reindex(genes.index).to_numpy()
    return genes


def add_perturbation_covariates(
    genes: pd.DataFrame, energy_p_max: float, ad_min: int
) -> pd.DataFrame:
    """Add knockdown, DE-count and strong-phenotype columns.

    Parameters
    ----------
    genes
        Output of :func:`collapse_to_genes`.
    energy_p_max
        Energy-test p-value threshold for the strong-phenotype flag.
    ad_min
        Minimum Anderson-Darling DE-gene count for the strong-phenotype flag.

    Returns
    -------
    pandas.DataFrame
        Copy of ``genes`` with ``knockdown`` (1 - fold_expr), ``de_count`` and
        ``strong_phenotype`` columns.
    """
    out = genes.copy()
    out["knockdown"] = 1.0 - out["fold_expr"]
    out["de_count"] = out["anderson_darling_counts"]
    out["strong_phenotype"] = (out["energy_test_p_value"] < energy_p_max) & (
        out["anderson_darling_counts"] >= ad_min
    )
    return out
