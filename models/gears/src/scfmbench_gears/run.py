"""Train GEARS on one sc-fm-bench split and write contract-compliant predictions.

Input is the hand-off written by ``scfmbench export-split`` (``prepared.h5ad``
and ``split.json``): the same cells, genes (log-normalised ``X``) and GEARS
simulation split the baselines use. GEARS (Roohani et al., Nat Biotech 2024;
``cell-gears`` 0.1.2) is trained on the train perturbations, the validation
perturbations select the best epoch (GEARS' own rule, minimum validation MSE
on the top-20 DE genes), and the test perturbations are predicted. The split is
passed as a GEARS ``custom`` split, so GEARS never re-splits; the sets GEARS
ends up with are checked against ``split.json``.

GEARS predicts mean expression per perturbation. As for the in-package
baselines, these means are turned into cells with
:func:`sc_fm_bench.models.cells.synthesize_cells` (control cells shifted by the
predicted delta), and the sidecar declares ``cell_level_model: false``.

Paper/tutorial defaults (GEARS repository at the cloned revision):
``hidden_size=64`` (``README.md:44``, ``gears/gears.py:122``), ``epochs=20``
(``README.md:45``, ``gears/gears.py:478``), ``lr=1e-3`` and
``weight_decay=5e-4`` (``gears/gears.py:479-480``), ``batch_size=32`` and
``test_batch_size=128`` (``README.md:40``). The learning rate is halved after
every epoch (``StepLR(step_size=1, gamma=0.5)``, ``gears/gears.py:506``).
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
import re
import resource
import sys
import time
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sc_fm_bench.compute import git_commit
from sc_fm_bench.models.cells import synthesize_cells

logger = logging.getLogger("scfmbench_gears")
gears_logger = logging.getLogger("scfmbench_gears.gears")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

CONTROL = "control"
GEARS_CONTROL = "ctrl"
CELL_TYPE = "K562"  # Norman et al. 2019 cell line; GEARS needs obs["cell_type"].
PERT_COL = "perturbation"
PREPARED_H5AD = "prepared.h5ad"
SPLIT_JSON = "split.json"
PREDICTIONS_H5AD = "predictions.h5ad"
COMPUTE_JSON = "compute.json"
MEANS_PARQUET = "predicted_means.parquet"
SPLIT_PKL = "custom_split.pkl"
DEFAULTS: dict[str, float | int] = {
    "hidden_size": 64,
    "epochs": 20,
    "lr": 1e-3,
    "weight_decay": 5e-4,
    "batch_size": 32,
    "test_batch_size": 128,
}
VERSION_PACKAGES = (
    "cell-gears",
    "torch",
    "torch-geometric",
    "numpy",
    "pandas",
    "scanpy",
    "scipy",
    "scikit-learn",
    "anndata",
)
SECONDS_PER_HOUR = 3600.0
DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile"
# GEARS' gene-ontology inputs (gears/pertdata.py:92-94,119-122,
# gears/utils.py:249-254): file name -> (Dataverse file id, SHA-256).
GO_FILES = {
    "gene2go_all.pkl": (
        6153417,
        "f145c5e84a53048d87942a417d870a4f2d8db50200b96e492b358c13aba8c771",
    ),
    "essential_all_data_pert_genes.pkl": (
        6934320,
        "46c3dfe354d8ad5c0da22c69f3d0ca451987b1a61ed9d984279b22b9565ff8d7",
    ),
    "go_essential_all.tar.gz": (
        6934319,
        "98a14a60e8b76f76fd172570d023a6036775f151604ec01340b3fec7d36693da",
    ),
}
GO_GRAPH_CSV = Path("go_essential_all") / "go_essential_all.csv"
# GEARS' per-epoch log line (gears/gears.py:557-560); the epoch with the lowest
# validation top-20-DE MSE is kept (strict "<", gears/gears.py:570).
VAL_DE_MSE = re.compile(r"Validation Top 20 DE MSE: (\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def to_gears_label(label: str) -> str:
    """Map a package label to GEARS' condition format.

    Parameters
    ----------
    label : str
        ``"control"``, ``"A"`` or ``"A+B"``.

    Returns
    -------
    str
        ``"ctrl"``, ``"A+ctrl"`` or ``"A+B"``.
    """
    if label == CONTROL:
        return GEARS_CONTROL
    if "+" in label:
        return label
    return f"{label}+{GEARS_CONTROL}"


def from_gears_label(condition: str) -> str:
    """Invert :func:`to_gears_label`.

    Parameters
    ----------
    condition : str
        GEARS condition.

    Returns
    -------
    str
        Package label.
    """
    if condition == GEARS_CONTROL:
        return CONTROL
    genes = [gene for gene in condition.split("+") if gene != GEARS_CONTROL]
    return "+".join(genes)


def gears_split(split: dict[str, Any]) -> dict[str, list[str]]:
    """Return the GEARS ``custom`` split dictionary for a ``split.json``.

    Parameters
    ----------
    split : dict
        Parsed ``split.json``; ``train`` includes the control label.

    Returns
    -------
    dict of str to list of str
        ``train``, ``val`` and ``test`` in GEARS labels.
    """
    return {
        name: [to_gears_label(p) for p in split[name]]
        for name in ("train", "val", "test")
    }


def build_gears_adata(prepared: ad.AnnData) -> ad.AnnData:
    """Return prepared cells in the layout ``PertData.new_data_process`` expects.

    Parameters
    ----------
    prepared : anndata.AnnData
        ``prepared.h5ad`` (log-normalised ``X``, ``obs["perturbation"]``).

    Returns
    -------
    anndata.AnnData
        CSR float32 ``X``, ``obs`` with ``condition`` and ``cell_type``,
        ``var`` with ``gene_name``; same cells and gene order.
    """
    labels = prepared.obs[PERT_COL].astype(str)
    obs = pd.DataFrame(
        {
            "condition": [to_gears_label(label) for label in labels],
            "cell_type": CELL_TYPE,
        },
        index=prepared.obs_names.astype(str),
    )
    genes = [str(gene) for gene in prepared.var_names]
    var = pd.DataFrame({"gene_name": genes}, index=pd.Index(genes))
    return ad.AnnData(X=sp.csr_matrix(prepared.X, dtype=np.float32), obs=obs, var=var)


def check_go_files(data_dir: Path) -> None:
    """Verify the cached GEARS GO files so GEARS never downloads them itself.

    GEARS downloads these with ``requests`` on first use; behind a TLS-
    intercepting proxy that fails, and the files would be unversioned. They
    are fetched once (see ``models/gears/README.md``) and checked here.

    Parameters
    ----------
    data_dir : pathlib.Path
        GEARS data path.

    Raises
    ------
    FileNotFoundError
        If a file or the extracted GO graph is missing.
    ValueError
        If a checksum differs.
    """
    import hashlib

    for name, (file_id, digest) in GO_FILES.items():
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}; download {DATAVERSE}/{file_id} (see README)"
            )
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != digest:
            raise ValueError(f"{path} has SHA-256 {sha}, expected {digest}")
    if not (data_dir / GO_GRAPH_CSV).is_file():
        raise FileNotFoundError(f"Extract go_essential_all.tar.gz in {data_dir}")


def best_epoch(val_de_mse: Sequence[float]) -> int | None:
    """Return the epoch GEARS keeps (1-based), as ``GEARS.train`` selects it.

    Parameters
    ----------
    val_de_mse : Sequence of float
        Validation top-20-DE MSE per epoch, in order.

    Returns
    -------
    int or None
        First epoch with the minimum value; ``None`` when empty.
    """
    best: int | None = None
    lowest = float("inf")
    for epoch, value in enumerate(val_de_mse, start=1):
        if value < lowest:
            lowest, best = value, epoch
    return best


def curve_note(val_de_mse: Sequence[float]) -> str:
    """Format the per-epoch validation curve as a sidecar note.

    ``finetune_budget`` only holds scalars (``ExternalCompute``), so the
    curve is recorded as text.

    Parameters
    ----------
    val_de_mse : Sequence of float
        Validation top-20-DE MSE per epoch, in order.

    Returns
    -------
    str
        Note listing the values, epoch 1 first.
    """
    values = ", ".join(f"{value:g}" for value in val_de_mse)
    return f"validation top-20-DE MSE per epoch (GEARS selection metric): {values}"


def _route_gears_output(val_de_mse: list[float] | None = None) -> None:
    """Send GEARS' ``print_sys`` output to a timestamped logger.

    Parameters
    ----------
    val_de_mse : list of float, optional
        Receives the validation top-20-DE MSE of each epoch.
    """
    import gears.data_utils
    import gears.gears
    import gears.pertdata
    import gears.utils

    def log(message: object) -> None:
        gears_logger.info("%s", message)
        if val_de_mse is not None:
            found = VAL_DE_MSE.search(str(message))
            if found:
                val_de_mse.append(float(found.group(1)))

    for module in (gears.gears, gears.pertdata, gears.utils, gears.data_utils):
        module.print_sys = log  # type: ignore[attr-defined]


def process_dataset(pert_data: Any, name: str, adata: ad.AnnData) -> None:
    """Run ``PertData.new_data_process`` without writing the cell-graph pickle.

    Same steps as ``gears/pertdata.py:243-263`` (DE genes, non-dropout genes,
    perturbation gene set, one cell graph per cell with a random control cell
    as input); the processed ``perturb_processed.h5ad`` and the multi-GB
    ``data_pyg/cell_graphs.pkl`` cache are not written.

    Parameters
    ----------
    pert_data : gears.PertData
        Initialised ``PertData``.
    name : str
        Dataset name (directory under ``pert_data.data_path``).
    adata : anndata.AnnData
        Output of :func:`build_gears_adata`.
    """
    from gears.data_utils import get_DE_genes, get_dropout_non_zero_genes

    pert_data.dataset_name = name.lower()
    folder = Path(pert_data.data_path) / pert_data.dataset_name
    folder.mkdir(parents=True, exist_ok=True)
    pert_data.dataset_path = str(folder)
    pert_data.adata = get_DE_genes(adata, False)
    pert_data.adata = get_dropout_non_zero_genes(pert_data.adata)
    pert_data.set_pert_genes()
    pert_data.ctrl_adata = pert_data.adata[
        pert_data.adata.obs["condition"] == GEARS_CONTROL
    ]
    pert_data.gene_names = pert_data.adata.var.gene_name
    pert_data.create_dataset_file()


def genes_missing_from_go(
    conditions: Sequence[str], pert_names: Sequence[str]
) -> list[str]:
    """Return perturbed genes absent from GEARS' perturbation (GO) graph.

    Parameters
    ----------
    conditions : Sequence of str
        GEARS conditions.
    pert_names : Sequence of str
        ``PertData.pert_names``.

    Returns
    -------
    list of str
        Sorted gene symbols that GEARS cannot embed.
    """
    known = set(pert_names)
    genes = {g for c in conditions for g in c.split("+") if g != GEARS_CONTROL}
    return sorted(genes - known)


def check_split(pert_data: Any, expected: dict[str, list[str]]) -> dict[str, int]:
    """Verify that GEARS uses exactly the expected perturbation sets.

    Parameters
    ----------
    pert_data : gears.PertData
        ``PertData`` after ``prepare_split`` and ``get_dataloader``.
    expected : dict of str to list of str
        Output of :func:`gears_split`.

    Returns
    -------
    dict of str to int
        Number of cell graphs per split.

    Raises
    ------
    RuntimeError
        If a set differs or a loader holds cells of other perturbations.
    """
    for name, conditions in expected.items():
        got = set(pert_data.set2conditions[name])
        if got != set(conditions):
            raise RuntimeError(f"GEARS {name} set differs from split.json")
    counts: dict[str, int] = {}
    for name in expected:
        dataset = pert_data.dataloader[f"{name}_loader"].dataset
        perts = {graph.pert for graph in dataset}
        if perts != set(expected[name]):
            raise RuntimeError(f"GEARS {name} loader perturbations differ")
        counts[name] = len(dataset)
    return counts


def _versions() -> dict[str, str]:
    found: dict[str, str] = {}
    for package in VERSION_PACKAGES:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return found


def _cpu_hours() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return (usage.ru_utime + usage.ru_stime) / SECONDS_PER_HOUR


def _peak_rss_mb() -> float:
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak / (1024.0**2 if sys.platform == "darwin" else 1024.0)


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(
    input_dir: Path,
    out_dir: Path,
    data_dir: Path,
    seed: int,
    epochs: int = int(DEFAULTS["epochs"]),
    device: str = "cpu",
    n_cells: int = 100,
    dataset: str = "norman2019",
) -> dict[str, Any]:
    """Train GEARS on one exported split and write predictions and sidecar.

    Parameters
    ----------
    input_dir : pathlib.Path
        Output of ``scfmbench export-split``.
    out_dir : pathlib.Path
        Receives ``predictions.h5ad``, ``compute.json`` and
        ``predicted_means.parquet``.
    data_dir : pathlib.Path
        GEARS data path (GO graph files are downloaded and cached here; one
        sub-directory per dataset and split seed).
    seed : int
        Run seed (also seeds numpy, random and torch).
    epochs : int, default=20
        Training epochs (GEARS default 20).
    device : str, default="cpu"
        torch device.
    n_cells : int, default=100
        Synthetic cells per perturbation (the baselines'
        ``n_cells_per_perturbation``).
    dataset : str, default="norman2019"
        Dataset key used in GEARS directory names.

    Returns
    -------
    dict
        The compute sidecar that was written.
    """
    from gears import GEARS, PertData

    check_go_files(data_dir)
    val_de_mse: list[float] = []
    _route_gears_output(val_de_mse)
    split = json.loads((input_dir / SPLIT_JSON).read_text(encoding="utf-8"))
    prepared = ad.read_h5ad(input_dir / PREPARED_H5AD)
    if [str(g) for g in prepared.var_names] != split["genes"]:
        raise RuntimeError("prepared.h5ad genes differ from split.json")
    expected = gears_split(split)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []

    _seed_everything(seed)
    start = time.perf_counter()
    pert_data = PertData(str(data_dir))
    name = f"{dataset}_split{split['split_seed']}"
    process_dataset(pert_data, name, build_gears_adata(prepared))
    conditions = [c for names in expected.values() for c in names]
    missing = genes_missing_from_go(conditions, pert_data.pert_names)
    if missing:
        raise RuntimeError(f"Perturbed genes absent from the GEARS GO graph: {missing}")
    logger.info("All %d perturbations are in the GEARS GO graph", len(conditions) - 1)
    split_pkl = Path(pert_data.dataset_path) / SPLIT_PKL
    with split_pkl.open("wb") as handle:
        pickle.dump(expected, handle)
    pert_data.prepare_split(split="custom", seed=seed, split_dict_path=str(split_pkl))
    pert_data.get_dataloader(
        batch_size=int(DEFAULTS["batch_size"]),
        test_batch_size=int(DEFAULTS["test_batch_size"]),
    )
    counts = check_split(pert_data, expected)
    logger.info("GEARS split matches split.json; cell graphs per split: %s", counts)
    process_seconds = time.perf_counter() - start

    _seed_everything(seed)
    model = GEARS(pert_data, device=device)
    model.model_initialize(hidden_size=int(DEFAULTS["hidden_size"]))
    n_parameters = int(sum(p.numel() for p in model.model.parameters()))
    logger.info("GEARS model has %d parameters; device %s", n_parameters, device)
    train_start = time.perf_counter()
    model.train(
        epochs=epochs,
        lr=float(DEFAULTS["lr"]),
        weight_decay=float(DEFAULTS["weight_decay"]),
    )
    train_seconds = time.perf_counter() - train_start

    predict_start = time.perf_counter()
    _seed_everything(seed)
    test = list(split["test"])
    queries = [label.split("+") for label in test]
    predicted = model.predict(queries)
    genes = list(split["genes"])
    means = pd.DataFrame(
        np.vstack([predicted["_".join(query)] for query in queries]),
        index=pd.Index(test, name=PERT_COL),
        columns=pd.Index(genes),
    )
    predict_seconds = time.perf_counter() - predict_start
    if not np.isfinite(means.to_numpy()).all():
        raise RuntimeError("GEARS predicted non-finite values")
    negative = int((means.to_numpy() < 0).sum())
    if negative:
        notes.append(
            f"{negative} predicted means < 0 ({negative / means.size:.2%}); "
            "synthesize_cells clips cells at 0"
        )
    means.to_parquet(out_dir / MEANS_PARQUET)

    labels = prepared.obs[PERT_COL].astype(str).to_numpy()
    control = sp.csr_matrix(prepared.X[labels == CONTROL])
    control_mean = pd.Series(
        np.asarray(control.mean(axis=0)).ravel(),
        index=pd.Index(genes),
        name="control_mean",
    )
    cells = synthesize_cells(
        means, control, control_mean, n_cells, np.random.default_rng(seed)
    )
    cells.write_h5ad(out_dir / PREDICTIONS_H5AD)

    device_name = str(model.device)
    total_hours = (time.perf_counter() - start) / SECONDS_PER_HOUR
    sidecar: dict[str, Any] = {
        "model": "gears",
        "model_revision": f"cell-gears=={metadata.version('cell-gears')}",
        "seed": seed,
        # random, numpy and torch are seeded with the run seed.
        "training_seed": seed,
        "train_git_commit": git_commit(),
        "gpu_hours": 0.0 if device_name == "cpu" else total_hours,
        "cpu_hours": _cpu_hours(),
        "n_parameters": n_parameters,
        "finetune_budget": {
            "epochs": epochs,
            "batch_size": int(DEFAULTS["batch_size"]),
            "lr": float(DEFAULTS["lr"]),
            "lr_schedule": "StepLR(step_size=1, gamma=0.5)",
            "weight_decay": float(DEFAULTS["weight_decay"]),
            "hidden_size": int(DEFAULTS["hidden_size"]),
            "train_cells": counts["train"],
            "val_cells": counts["val"],
            "preprocess_seconds": round(process_seconds, 1),
            "best_epoch": best_epoch(val_de_mse),
        },
        "cell_level_model": False,
        "device": device_name,
        "fit_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "peak_memory_mb": _peak_rss_mb(),
        "package_versions": _versions(),
        "notes": [
            "GEARS trained on train, best epoch selected on val (GEARS rule); "
            "split passed as GEARS custom split and verified against split.json",
            "mean-only model: cells synthesised with sc_fm_bench synthesize_cells",
            curve_note(val_de_mse),
            *notes,
        ],
    }
    (out_dir / COMPUTE_JSON).write_text(json.dumps(sidecar, indent=2) + "\n", "utf-8")
    logger.info("Wrote %s and %s", out_dir / PREDICTIONS_H5AD, out_dir / COMPUTE_JSON)
    return sidecar


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point (``scfmbench-gears``).

    Parameters
    ----------
    argv : Sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="export-split dir")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/gears"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=int(DEFAULTS["epochs"]))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--dataset", default="norman2019")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    run(
        args.input,
        args.out,
        args.data_dir,
        args.seed,
        epochs=args.epochs,
        device=args.device,
        n_cells=args.n_cells,
        dataset=args.dataset,
    )
