"""Dataset loading and harmonisation to the shared label convention."""

from collections.abc import Callable
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from sc_fm_bench.data.download import dataset_path, download_dataset
from sc_fm_bench.data.labels import CONTROL_LABEL, make_label
from sc_fm_bench.data.preprocess import normalize_log1p
from sc_fm_bench.data.registry import DATASETS
from sc_fm_bench.data.synthetic import make_synthetic_perturbation_data
from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

PERTURBATION_COL = "perturbation"
RAW_PERTURBATION_COL = "perturbation_raw"
COUNTS_LAYER = "counts"
SYNTHETIC_KEY = "synthetic"

SCPERTURB_PERTURBATION_COL = "perturbation"
SCPERTURB_CONTROL_LABEL = "control"
SCPERTURB_COMBO_SEPARATOR = "_"


def scperturb_label(
    raw: str,
    control_label: str = SCPERTURB_CONTROL_LABEL,
    separator: str = SCPERTURB_COMBO_SEPARATOR,
) -> str:
    """Map one scPerturb perturbation label to the shared convention.

    Parameters
    ----------
    raw
        Original label, e.g. ``"control"``, ``"KLF1"`` or ``"CEBPE_RUNX1T1"``.
    control_label
        Label used by the source for control cells.
    separator
        Separator between genes of a combination in the source.

    Returns
    -------
    str
        ``"control"``, ``"A"`` or alphabetically sorted ``"A+B"``.
    """
    if raw == control_label:
        return CONTROL_LABEL
    return make_label(token for token in raw.split(separator) if token)


def harmonize_scperturb(
    adata: ad.AnnData,
    control_label: str = SCPERTURB_CONTROL_LABEL,
    separator: str = SCPERTURB_COMBO_SEPARATOR,
) -> ad.AnnData:
    """Harmonise an scPerturb ``.h5ad`` (raw counts in ``.X``).

    The returned object has raw counts in ``layers["counts"]``, log-normalised
    expression (``normalize_total`` to 1e4 then ``log1p``) in ``.X``, canonical
    labels in ``obs["perturbation"]`` and the source label in
    ``obs["perturbation_raw"]``. Gene symbols are the (made unique)
    ``var_names``.

    Parameters
    ----------
    adata
        AnnData as distributed by scPerturb.
    control_label
        Source control label.
    separator
        Source combination separator.

    Returns
    -------
    anndata.AnnData
        Harmonised copy.

    Raises
    ------
    ValueError
        If ``.X`` does not hold non-negative integer counts or no control cells
        are present.
    """
    counts = sp.csr_matrix(adata.X, dtype=np.float32)
    sample = counts.data[: min(counts.data.size, 1_000_000)]
    if sample.size and (
        np.any(sample < 0) or not np.allclose(sample, np.round(sample))
    ):
        raise ValueError("Expected raw integer counts in .X")
    raw_labels = adata.obs[SCPERTURB_PERTURBATION_COL].astype(str)
    mapping = {
        value: scperturb_label(value, control_label, separator)
        for value in raw_labels.unique()
    }
    labels = raw_labels.map(mapping)
    if not (labels == CONTROL_LABEL).any():
        raise ValueError(f"No control cells labelled {control_label!r}")
    obs = adata.obs.copy()
    obs[RAW_PERTURBATION_COL] = raw_labels.to_numpy()
    obs[PERTURBATION_COL] = pd.Categorical(labels.to_numpy())
    var = adata.var.copy()
    out = ad.AnnData(
        X=normalize_log1p(counts),
        obs=obs,
        var=var,
        layers={COUNTS_LAYER: counts},
    )
    out.var_names_make_unique()
    return out


Harmonizer = Callable[[ad.AnnData], ad.AnnData]

HARMONIZERS: dict[str, Harmonizer] = {
    "norman2019": harmonize_scperturb,
    "replogle2022_rpe1": harmonize_scperturb,
    "replogle2022_k562_essential": harmonize_scperturb,
}


def available_datasets() -> list[str]:
    """Return all dataset keys accepted by :func:`load_dataset`.

    Returns
    -------
    list[str]
        Registry keys plus ``"synthetic"``.
    """
    return sorted([*DATASETS, SYNTHETIC_KEY])


def load_dataset(
    key: str, root: Path | None = None, download: bool = True
) -> ad.AnnData:
    """Load and harmonise a dataset by registry key.

    Parameters
    ----------
    key
        Registry key or ``"synthetic"`` (small in-memory dataset for tests).
    root
        Raw-data cache directory.
    download
        Download the file if it is missing.

    Returns
    -------
    anndata.AnnData
        Harmonised AnnData (see :func:`harmonize_scperturb`).

    Raises
    ------
    FileNotFoundError
        If the file is missing and ``download`` is false.
    """
    if key == SYNTHETIC_KEY:
        harmonized = harmonize_scperturb(make_synthetic_perturbation_data())
        harmonized.uns["dataset"] = key
        return harmonized
    harmonizer = HARMONIZERS[key]
    path = dataset_path(key, root)
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"{path} missing; run `scfmbench download {key}`")
        path = download_dataset(key, root)
    logger.info("Reading %s", path)
    harmonized = harmonizer(ad.read_h5ad(path))
    harmonized.uns["dataset"] = key
    logger.info(
        "Harmonised %s: %d cells x %d genes, %d labels",
        key,
        harmonized.n_obs,
        harmonized.n_vars,
        harmonized.obs[PERTURBATION_COL].nunique(),
    )
    return harmonized
