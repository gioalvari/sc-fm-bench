"""Measured-arm features for phase 2 week 2 (arms A0, B and C).

- A0: unpenalised covariates of each universe gene (per trait, because NSNPS
  and NPARAM come from that trait's MAGMA run).
- B: readout row of gene ``g`` (its response to every universe perturbation).
- C: measured knockdown profile Δ_g (GWPS pseudobulk row of ``g``).

B and C entries that are close in the genome to ``g`` are set to 0 (the
control level of the z-normalised pseudobulk) before PCA. PCA is fitted on
the training genes of each fold only.
"""

import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from sc_fm_bench.genetics.idmap import map_ensembl_to_hgnc, map_entrez_to_ensembl
from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

MaskMode = Literal["cis", "chromosome", "none"]
AUTOSOMES = frozenset(str(i) for i in range(1, 23))
LOCATION_PATTERN = re.compile(r"^(\d{1,2}|X|Y)(?=[pqc ]|$)")
COVARIATES = [
    "log_control_expr",
    "essential",
    "knockdown",
    "log_de_count",
    "log_gene_length",
    "log_nsnps",
    "nparam",
    "local_gene_density",
]


def chromosome_from_location(location: object) -> str | None:
    """Parse the chromosome from an HGNC cytogenetic location.

    Parameters
    ----------
    location
        HGNC ``location`` value such as ``"1p36.33"``, ``"Xq28"`` or
        ``"mitochondria"``.

    Returns
    -------
    str or None
        ``"1"``-``"22"``, ``"X"``, ``"Y"``, ``"MT"`` or ``None`` if unknown.
    """
    if not isinstance(location, str) or not location:
        return None
    if location.startswith("mitochondria"):
        return "MT"
    match = LOCATION_PATTERN.match(location)
    return match.group(1) if match else None


def readout_coordinates(
    var: pd.DataFrame, hgnc: pd.DataFrame, magma: pd.DataFrame
) -> pd.DataFrame:
    """Locate readout genes on GRCh37 and decide which ones can be used.

    Coordinates come from the MAGMA gene table (autosomes, GRCh37). Readout
    genes without MAGMA coordinates are kept only when HGNC places them off the
    autosomes (X, Y, MT): they can never be cis to an autosomal target. Other
    readout genes without coordinates are dropped, because the cis-mask cannot
    be applied to them.

    Parameters
    ----------
    var
        Readout-gene table indexed by source Ensembl ID with ``gene_name``.
    hgnc
        Output of :func:`sc_fm_bench.genetics.idmap.load_hgnc` (with
        ``location``).
    magma
        A MAGMA ``.genes.out`` table.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``var`` with ``ensembl_id`` (HGNC), ``chromosome``,
        ``start``, ``stop`` and ``keep``.
    """
    mapping, _ = map_ensembl_to_hgnc(var.index, hgnc, var["gene_name"], "readout")
    out = pd.DataFrame(index=var.index)
    out["ensembl_id"] = mapping.reindex(var.index).to_numpy()
    entrez_map, _ = map_entrez_to_ensembl(magma["GENE"], hgnc)
    coords = magma.assign(ensembl_id=magma["GENE"].map(entrez_map)).dropna(
        subset=["ensembl_id"]
    )
    coords = coords.drop_duplicates("ensembl_id").set_index("ensembl_id")
    located = coords.reindex(out["ensembl_id"])
    out["chromosome"] = located["CHR"].to_numpy()
    out["start"] = located["START"].to_numpy(dtype=float)
    out["stop"] = located["STOP"].to_numpy(dtype=float)
    hgnc_chrom = (
        hgnc.dropna(subset=["ensembl_gene_id"])
        .drop_duplicates("ensembl_gene_id")
        .set_index("ensembl_gene_id")["location"]
        .map(chromosome_from_location)
    )
    fallback = hgnc_chrom.reindex(out["ensembl_id"]).to_numpy()
    missing = out["chromosome"].isna().to_numpy()
    out.loc[missing, "chromosome"] = fallback[missing]
    has_coords = out["start"].notna()
    off_autosome = out["chromosome"].notna() & ~out["chromosome"].isin(AUTOSOMES)
    out["keep"] = has_coords | off_autosome
    logger.info(
        "Readout genes: %d, with coordinates %d, kept off-autosome %d, dropped %d",
        len(out),
        int(has_coords.sum()),
        int((off_autosome & ~has_coords).sum()),
        int((~out["keep"]).sum()),
    )
    return out


def proximity_mask(
    targets: pd.DataFrame,
    readout: pd.DataFrame,
    window_bp: int,
    mode: MaskMode,
) -> np.ndarray:
    """Return a boolean ``(n_targets, n_readout)`` mask of entries to zero.

    Parameters
    ----------
    targets
        ``chromosome``, ``start``, ``stop`` of each target gene.
    readout
        ``chromosome``, ``start``, ``stop`` of each readout gene (coordinates
        may be NaN for off-autosome genes).
    window_bp
        Cis window: a readout gene is masked when its body overlaps
        ``[start - window_bp, stop + window_bp]`` of the target.
    mode
        ``"cis"`` (window), ``"chromosome"`` (whole chromosome) or ``"none"``.

    Returns
    -------
    numpy.ndarray
        Mask, ``True`` where the entry is set to 0.
    """
    mask = np.zeros((len(targets), len(readout)), dtype=bool)
    if mode == "none":
        return mask
    t_chrom = targets["chromosome"].astype(str).to_numpy()
    r_chrom = readout["chromosome"].astype(str).to_numpy()
    for chrom in np.unique(t_chrom):
        rows = np.flatnonzero(t_chrom == chrom)
        cols = np.flatnonzero(r_chrom == chrom)
        if cols.size == 0:
            continue
        if mode == "chromosome":
            mask[np.ix_(rows, cols)] = True
            continue
        lo = targets["start"].to_numpy(dtype=float)[rows, None] - window_bp
        hi = targets["stop"].to_numpy(dtype=float)[rows, None] + window_bp
        r_start = readout["start"].to_numpy(dtype=float)[None, cols]
        r_stop = readout["stop"].to_numpy(dtype=float)[None, cols]
        near = (r_stop >= lo) & (r_start <= hi)
        mask[np.ix_(rows, cols)] = near
    return mask


def load_profiles(path: Path, row_names: list[str]) -> tuple[np.ndarray, pd.Index]:
    """Load pseudobulk rows by name as a dense float32 matrix.

    Parameters
    ----------
    path
        Pseudobulk ``.h5ad``.
    row_names
        Row names to return, in order.

    Returns
    -------
    matrix : numpy.ndarray
        ``(len(row_names), n_readout)`` float32.
    var_names : pandas.Index
        Readout-gene IDs (columns).
    """
    import anndata

    adata = anndata.read_h5ad(path)
    index = adata.obs_names.get_indexer(row_names)
    if (index < 0).any():
        raise KeyError(f"{int((index < 0).sum())} rows not found in {path.name}")
    matrix = np.asarray(adata.X[index], dtype=np.float32)
    bad = ~np.isfinite(matrix)
    if bad.any():
        # z-scores are undefined where the gem-group control SD is 0; treat
        # them as the control level, like masked entries.
        logger.info(
            "%s: %d non-finite entries in %d columns set to 0",
            path.name,
            int(bad.sum()),
            int(bad.any(axis=0).sum()),
        )
        matrix[bad] = 0.0
    logger.info("Loaded %s rows %s", path.name, matrix.shape)
    return matrix, pd.Index(adata.var_names)


def randomized_pca(
    train: np.ndarray,
    k: int,
    oversample: int = 20,
    n_iter: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a rank-``k`` PCA with a randomized range finder (Halko et al.).

    Parameters
    ----------
    train
        ``(n, p)`` training matrix.
    k
        Number of components (capped at ``min(n, p)``).
    oversample
        Extra random directions.
    n_iter
        Power iterations.
    seed
        Random seed.

    Returns
    -------
    mean : numpy.ndarray
        ``(p,)`` column means of ``train``.
    components : numpy.ndarray
        ``(k, p)`` orthonormal principal axes, sign-fixed.
    """
    data = np.asarray(train, dtype=np.float32)
    mean = data.mean(axis=0, dtype=np.float64)
    centred = data - mean.astype(np.float32)
    k = min(k, *centred.shape)
    width = min(k + oversample, *centred.shape)
    rng = np.random.default_rng(seed)
    probe = rng.standard_normal((centred.shape[1], width)).astype(np.float32)
    basis = centred @ probe
    basis, _ = np.linalg.qr(basis)
    for _ in range(n_iter):
        basis, _ = np.linalg.qr(centred.T @ basis)
        basis, _ = np.linalg.qr(centred @ basis)
    small = (basis.T @ centred).astype(np.float64)
    _, _, vt = np.linalg.svd(small, full_matrices=False)
    components = vt[:k]
    signs = np.sign(components[np.arange(k), np.abs(components).argmax(axis=1)])
    return mean, components * signs[:, None]


def fold_projections(
    matrix: np.ndarray,
    folds: np.ndarray,
    k: int,
    oversample: int = 20,
    n_iter: int = 4,
    seed: int = 0,
) -> dict[int, np.ndarray]:
    """Project every gene on PCs fitted without each fold's genes.

    Parameters
    ----------
    matrix
        ``(n_genes, p)`` features (already masked).
    folds
        Fold label of each gene.
    k
        Number of components.
    oversample, n_iter, seed
        Passed to :func:`randomized_pca`.

    Returns
    -------
    dict of int to numpy.ndarray
        Fold -> ``(n_genes, k)`` projections using that fold's training PCA.
    """
    out: dict[int, np.ndarray] = {}
    for fold in np.unique(folds):
        train = folds != fold
        mean, components = randomized_pca(
            matrix[train], k, oversample, n_iter, seed + int(fold)
        )
        centred = np.asarray(matrix, dtype=np.float32) - mean.astype(np.float32)
        out[int(fold)] = (centred @ components.T.astype(np.float32)).astype(np.float64)
    return out


def covariate_frame(genes: pd.DataFrame, magma: pd.DataFrame) -> pd.DataFrame:
    """Build the A0 covariates and MAGMA z of one trait for the universe.

    Parameters
    ----------
    genes
        Universe table (``universe.parquet``) indexed by Ensembl ID.
    magma
        The trait's MAGMA ``.genes.out`` table.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``genes`` with :data:`COVARIATES` and ``z`` (NaN where
        the gene is absent from this trait's MAGMA run).
    """
    trait = magma.drop_duplicates("GENE").set_index("GENE")
    entrez = genes["entrez_id"].astype(str)
    nsnps = trait["NSNPS"].reindex(entrez).to_numpy(dtype=float)
    out = pd.DataFrame(index=genes.index)
    out["log_control_expr"] = genes["log_control_expr"].astype(float)
    out["essential"] = genes["essential"].astype(float)
    out["knockdown"] = genes["knockdown"].astype(float)
    out["log_de_count"] = np.log1p(genes["de_count"].astype(float))
    out["log_gene_length"] = genes["log_gene_length"].astype(float)
    out["log_nsnps"] = np.log(nsnps)
    out["nparam"] = trait["NPARAM"].reindex(entrez).to_numpy(dtype=float)
    out["local_gene_density"] = genes["local_gene_density"].astype(float)
    out["z"] = trait["ZSTAT"].reindex(entrez).to_numpy(dtype=float)
    return out
