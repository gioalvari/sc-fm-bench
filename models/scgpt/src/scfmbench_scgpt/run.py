"""Fine-tune scGPT on one sc-fm-bench split and write contract-compliant predictions.

Input is the hand-off written by ``scfmbench export-split`` (``prepared.h5ad``
and ``split.json``). The pretrained whole-human checkpoint (``scGPT_human``)
is fine-tuned for perturbation prediction as in the scGPT perturbation
tutorial (``tutorials/Tutorial_Perturbation.ipynb``, bowang-lab/scGPT, main
at commit ``cebd6fae``; ``scgpt`` 0.2.4), on our train perturbations; the
validation perturbations select the best epoch (tutorial rule: highest
validation Pearson of the predicted mean expression) and drive early
stopping; the test perturbations are predicted. Test cells are never read.

Tutorial settings (notebook execution counts ``In[n]``):

- ``In[2]``: ``include_zero_gene="all"``, ``max_seq_len=1536``,
  ``pad_value=0``, ``pert_pad_id=0``, ``amp=True``, ``lr=1e-4``,
  ``batch_size=64``, ``eval_batch_size=64``, ``epochs=15``,
  ``schedule_interval=1``, ``early_stop=10``, ``dropout=0``,
  ``use_fast_transformer=True``, ``load_param_prefixs`` = encoder,
  value_encoder, transformer_encoder.
- ``In[5]``: model size from the checkpoint's ``args.json`` (``embsize=512``,
  ``nheads=8``, ``d_hid=512``, ``nlayers=12``, ``n_layers_cls=3``); genes
  missing from the vocabulary get the ``<pad>`` token id.
- ``In[6]``: ``TransformerGenerator``; only the prefixed parameters are
  loaded, the perturbation encoder and the decoder start from scratch.
- ``In[7]``: Adam on all parameters, ``StepLR(step_size=1, gamma=0.9)``,
  masked MSE on all sampled positions, gradient clipping at 1.0; per batch
  ``max_seq_len`` of the genes are sampled at random.
- ``In[8]``: best epoch by validation ``pearson``
  (``scgpt.utils.compute_perturbation_metrics``), patience 10.
- ``In[10]``: ``predict`` averages ``pred_perturb`` over a pool of random
  control cells per perturbation (``pool_size=300`` in ``In[12]``).

scGPT predicts mean expression per perturbation. As for the in-package
baselines, the means are turned into cells with
:func:`sc_fm_bench.models.cells.synthesize_cells`, and the sidecar declares
``cell_level_model: false``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import resource
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sc_fm_bench.models.cells import synthesize_cells

logger = logging.getLogger("scfmbench_scgpt")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

CONTROL = "control"
GEARS_CONTROL = "ctrl"
CELL_TYPE = "K562"  # Norman et al. 2019 cell line; GEARS DE keys use it.
PERT_COL = "perturbation"
PREPARED_H5AD = "prepared.h5ad"
SPLIT_JSON = "split.json"
PREDICTIONS_H5AD = "predictions.h5ad"
COMPUTE_JSON = "compute.json"
MEANS_PARQUET = "predicted_means.parquet"
CHECKPOINT_FILES = {
    "args.json": "c18e075e018140cb8b2d9029387b9de26607a5ce6a8ccabd6ead70cd76b95d60",
    "best_model.pt": "6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922",
    "vocab.json": "acca93d114ca62c3f0f50debbd23e8c87f0714f4737764454f6b2b13f2e8580f",
}
CHECKPOINT_URL = (
    "https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y"
)
PAD_TOKEN = "<pad>"
SPECIAL_TOKENS = (PAD_TOKEN, "<cls>", "<eoc>")
LOAD_PREFIXES = ("encoder", "value_encoder", "transformer_encoder")
TUTORIAL: dict[str, Any] = {
    "include_zero_gene": "all",
    "max_seq_len": 1536,
    "pad_value": 0,
    "pert_pad_id": 0,
    "amp": True,
    "lr": 1e-4,
    "batch_size": 64,
    "eval_batch_size": 64,
    "epochs": 15,
    "schedule_interval": 1,
    "gamma": 0.9,
    "early_stop": 10,
    "dropout": 0.0,
    "use_fast_transformer": True,
    "clip_grad_norm": 1.0,
    "pool_size": 300,
}
# Outdated symbols of Norman targets that are missing from the scGPT
# vocabulary under that name (current HGNC symbols; docs/DATASETS.md for the
# first three); used only to look up the vocabulary token. Other genes are
# matched by symbol only, as in the tutorial.
VOCAB_ALIASES = {
    "C19orf26": "CBARP",
    "C3orf72": "FOXL2NB",
    "KIAA1804": "MAP3K21",
    "ELMSAN1": "MIDEAS",
}
VERSION_PACKAGES = (
    "scgpt",
    "cell-gears",
    "torch",
    "torchtext",
    "torch-geometric",
    "numpy",
    "pandas",
    "scanpy",
    "scipy",
    "scikit-learn",
    "anndata",
)
SECONDS_PER_HOUR = 3600.0


def to_gears_label(label: str) -> str:
    """Map a package label to the GEARS condition format the tutorial uses.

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


def target_genes(labels: Sequence[str]) -> list[str]:
    """Return the perturbed genes of package labels, in first-seen order.

    Parameters
    ----------
    labels : Sequence of str
        Package labels (``control`` is skipped).

    Returns
    -------
    list of str
        Unique gene symbols.
    """
    seen: dict[str, None] = {}
    for label in labels:
        if label == CONTROL:
            continue
        for gene in label.split("+"):
            seen.setdefault(gene, None)
    return list(seen)


def input_panel(genes: Sequence[str], labels: Sequence[str]) -> list[str]:
    """Return scGPT's input genes: the prepared genes plus missing targets.

    scGPT marks a perturbation with a flag on the perturbed gene's token
    (GEARS 0.0.2 cell graphs), so every target must be a position of the
    input. Targets outside the prepared genes are appended; their expression
    is unknown (input 0), they are excluded from the loss and dropped from
    the output.

    Parameters
    ----------
    genes : Sequence of str
        ``split.json["genes"]`` (output columns, in order).
    labels : Sequence of str
        Package labels of every split.

    Returns
    -------
    list of str
        ``genes`` followed by the missing targets.
    """
    known = set(genes)
    return [*genes, *(g for g in target_genes(labels) if g not in known)]


def vocab_ids(
    panel: Sequence[str],
    vocab: Mapping[str, int],
    pad_id: int,
    aliases: Mapping[str, str] = VOCAB_ALIASES,
) -> tuple[np.ndarray, list[str]]:
    """Map genes to scGPT token ids as the tutorial does (``In[5]``).

    Parameters
    ----------
    panel : Sequence of str
        Input genes.
    vocab : Mapping of str to int
        scGPT vocabulary (gene symbol -> token id).
    pad_id : int
        Token id used for genes missing from the vocabulary.
    aliases : Mapping of str to str, optional
        Symbol -> vocabulary symbol, tried when the symbol itself is missing.

    Returns
    -------
    ids : numpy.ndarray
        Token id per gene (int64).
    missing : list of str
        Genes mapped to ``<pad>``.
    """
    ids = np.empty(len(panel), dtype=np.int64)
    missing: list[str] = []
    for i, gene in enumerate(panel):
        token = gene if gene in vocab else aliases.get(gene, gene)
        if token in vocab:
            ids[i] = vocab[token]
        else:
            ids[i] = pad_id
            missing.append(gene)
    return ids, missing


def pert_positions(labels: Sequence[str], panel: Sequence[str]) -> dict[str, list[int]]:
    """Return the input positions flagged as perturbed for each label.

    Parameters
    ----------
    labels : Sequence of str
        Package labels.
    panel : Sequence of str
        Input genes (must contain every target).

    Returns
    -------
    dict of str to list of int
        Label -> positions (empty for ``control``).

    Raises
    ------
    KeyError
        If a target is not in ``panel``.
    """
    index = {gene: i for i, gene in enumerate(panel)}
    return {
        label: [] if label == CONTROL else [index[g] for g in label.split("+")]
        for label in labels
    }


def pair_controls(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pair every cell with its input cell, as GEARS 0.0.2 builds cell graphs.

    ``PertData.create_cell_graph_dataset`` (cell-gears 0.0.2) uses the cell
    itself as input for control cells and one random control cell for every
    perturbed cell (drawn once, ``num_samples=1``).

    Parameters
    ----------
    labels : numpy.ndarray
        Package label per cell.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    numpy.ndarray
        Row of the input cell for every row.
    """
    rows = np.arange(len(labels))
    controls = rows[labels == CONTROL]
    if controls.size == 0:
        raise ValueError("No control cells")
    perturbed = labels != CONTROL
    out = rows.copy()
    out[perturbed] = controls[rng.integers(0, controls.size, int(perturbed.sum()))]
    return out


def build_graph(
    expression: np.ndarray, target: np.ndarray, positions: Sequence[int], pert: str
) -> Any:
    """Return one GEARS 0.0.2 cell graph (``x = [expression, flag]``).

    Same layout as ``PertData.create_cell_graph`` (cell-gears 0.0.2), which
    ``TransformerGenerator.pred_perturb`` reads: ``x`` is
    ``(n_genes, 2)`` with the input expression and the perturbation flag,
    ``y`` is ``(1, n_genes)``.

    Parameters
    ----------
    expression : numpy.ndarray
        Input (control) expression, shape ``(n_genes,)``.
    target : numpy.ndarray
        Target expression, shape ``(n_genes,)``.
    positions : Sequence of int
        Perturbed positions.
    pert : str
        GEARS condition.

    Returns
    -------
    torch_geometric.data.Data
        Cell graph without edges.
    """
    import torch
    from torch_geometric.data import Data

    flags = np.zeros(expression.shape[0], dtype=np.float32)
    flags[list(positions)] = 1.0
    x = torch.from_numpy(np.stack([expression.astype(np.float32), flags], axis=1))
    y = torch.from_numpy(target.astype(np.float32)[None, :])
    return Data(x=x, y=y, pert=pert)


class PairedCells:
    """Lazy list of GEARS 0.0.2 cell graphs (input cell, target cell).

    GEARS materialises every cell graph (~60 kB per cell at 5,000 genes);
    this builds them on access from the sparse matrix instead.

    Parameters
    ----------
    matrix : scipy.sparse.csr_matrix
        Expression of the input panel (cells x genes).
    target_rows : numpy.ndarray
        Row of the target cell per item.
    input_rows : numpy.ndarray
        Row of the input cell per item.
    labels : Sequence of str
        Package label per item.
    positions : Mapping of str to list of int
        Perturbed positions per label.
    """

    def __init__(
        self,
        matrix: sp.csr_matrix,
        target_rows: np.ndarray,
        input_rows: np.ndarray,
        labels: Sequence[str],
        positions: Mapping[str, list[int]],
    ) -> None:
        if not len(target_rows) == len(input_rows) == len(labels):
            raise ValueError("target_rows, input_rows and labels differ in length")
        self.matrix = matrix
        self.target_rows = np.asarray(target_rows)
        self.input_rows = np.asarray(input_rows)
        self.labels = list(labels)
        self.positions = positions

    def __len__(self) -> int:
        """Return the number of items."""
        return len(self.labels)

    def __getitem__(self, item: int) -> Any:
        """Return the cell graph of one item."""
        label = self.labels[item]
        expression = self.matrix[self.input_rows[item]].toarray().ravel()
        target = self.matrix[self.target_rows[item]].toarray().ravel()
        return build_graph(
            expression, target, self.positions[label], to_gears_label(label)
        )


def check_checkpoint(model_dir: Path) -> None:
    """Verify the scGPT_human checkpoint files by SHA-256.

    Parameters
    ----------
    model_dir : pathlib.Path
        Folder with ``args.json``, ``best_model.pt`` and ``vocab.json``.

    Raises
    ------
    FileNotFoundError
        If a file is missing.
    ValueError
        If a checksum differs.
    """
    for name, digest in CHECKPOINT_FILES.items():
        path = model_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; download {CHECKPOINT_URL}")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != digest:
            raise ValueError(f"{path} has SHA-256 {sha}, expected {digest}")


def best_epoch(val_pearson: Sequence[float]) -> int | None:
    """Return the epoch the tutorial keeps (1-based).

    The tutorial starts from ``best_val_corr = 0`` and keeps an epoch when its
    validation ``pearson`` is strictly higher (``In[8]``).

    Parameters
    ----------
    val_pearson : Sequence of float
        Validation Pearson per epoch.

    Returns
    -------
    int or None
        Kept epoch; ``None`` if no epoch exceeds 0.
    """
    best: int | None = None
    highest = 0.0
    for epoch, value in enumerate(val_pearson, start=1):
        if value > highest:
            highest, best = value, epoch
    return best


def resolve_device(requested: str) -> str:
    """Return the torch device to use.

    Parameters
    ----------
    requested : str
        ``"auto"`` (CUDA, else MPS, else CPU) or a torch device string.

    Returns
    -------
    str
        Device string.
    """
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def chunk_weights(sizes: Sequence[int]) -> list[float]:
    """Return per-chunk loss weights that make accumulation exact.

    ``masked_mse_loss`` divides by the number of masked positions of the
    whole batch; a chunk's mean loss times its share of the positions sums
    to the batch loss, and so do the gradients.

    Parameters
    ----------
    sizes : Sequence of int
        Masked positions per chunk.

    Returns
    -------
    list of float
        Weights summing to 1.
    """
    total = float(sum(sizes))
    return [size / total for size in sizes]


def extrapolate_hours(
    *,
    seconds_per_batch: float,
    train_cells: int,
    val_seconds_per_cell: float,
    val_cells: int,
    predict_seconds_per_cell: float,
    n_test: int,
    preprocess_seconds: float = 0.0,
    batch_size: int = int(TUTORIAL["batch_size"]),
    epochs: int = int(TUTORIAL["epochs"]),
    pool_size: int = int(TUTORIAL["pool_size"]),
) -> dict[str, float]:
    """Extrapolate a full run's wall-clock hours from smoke-run timings.

    One epoch is every training batch (``drop_last``, as the training loader)
    plus one pass over the validation cells; a seed is the preprocessing,
    ``epochs`` epochs (an upper bound: early stopping can end the run after
    ``early_stop + 1`` epochs) and the prediction of ``pool_size`` cells per
    test perturbation.

    Parameters
    ----------
    seconds_per_batch : float
        Measured seconds per training batch.
    train_cells : int
        Training cells.
    val_seconds_per_cell : float
        Measured seconds per validation cell.
    val_cells : int
        Validation cells.
    predict_seconds_per_cell : float
        Measured seconds per prediction cell.
    n_test : int
        Test perturbations.
    preprocess_seconds : float, default=0.0
        Seconds before training (data, model, DE reference).
    batch_size : int, default=64
        Training batch size.
    epochs : int, default=15
        Epochs of the full run.
    pool_size : int, default=300
        Control cells per test perturbation in the full run.

    Returns
    -------
    dict of str to float
        ``est_train_batches_per_epoch``, ``est_hours_per_epoch`` and
        ``est_hours_per_seed``.
    """
    batches = train_cells // batch_size
    epoch_seconds = batches * seconds_per_batch + val_cells * val_seconds_per_cell
    predict_seconds = n_test * pool_size * predict_seconds_per_cell
    seed_seconds = preprocess_seconds + epochs * epoch_seconds + predict_seconds
    return {
        "est_train_batches_per_epoch": float(batches),
        "est_hours_per_epoch": epoch_seconds / SECONDS_PER_HOUR,
        "est_hours_per_seed": seed_seconds / SECONDS_PER_HOUR,
    }


@dataclass
class Timing:
    """Measured batch times and accelerator memory."""

    train_batches: int = 0
    train_seconds: float = 0.0
    eval_cells: int = 0
    eval_seconds: float = 0.0
    peak_accelerator_gb: float = 0.0
    val_pearson: list[float] = field(default_factory=list)
    val_metrics: list[dict[str, float]] = field(default_factory=list)


def _sync(device: Any) -> None:
    import torch

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _empty_cache(device: Any) -> None:
    """Release cached accelerator memory between training and inference."""
    import gc

    import torch

    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _accelerator_gb(device: Any) -> float:
    import torch

    if device.type == "mps":
        return float(torch.mps.driver_allocated_memory()) / 1024.0**3
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated()) / 1024.0**3
    return 0.0


def train_epoch(
    model: Any,
    loader: Any,
    optimizer: Any,
    scaler: Any,
    gene_ids: np.ndarray,
    n_output: int,
    device: Any,
    amp: bool,
    micro_batch: int,
    timing: Timing,
    max_batches: int | None = None,
    log_interval: int = 100,
) -> float:
    """Train for one epoch as the tutorial's ``train`` (``In[7]``).

    Each batch samples ``max_seq_len`` input positions (``include_zero_gene =
    "all"``), and the masked MSE covers every sampled position except the
    appended targets (``position >= n_output``), whose expression is unknown.
    A batch may be processed in chunks of ``micro_batch`` cells with exact
    gradient accumulation, which only bounds memory.

    Parameters
    ----------
    model : scgpt.model.TransformerGenerator
        Model (on ``device``).
    loader : torch_geometric.loader.DataLoader
        Training loader.
    optimizer : torch.optim.Optimizer
        Optimiser.
    scaler : torch.cuda.amp.GradScaler
        Gradient scaler (disabled unless CUDA AMP).
    gene_ids : numpy.ndarray
        Vocabulary id per input position.
    n_output : int
        Number of prepared (output) genes; later positions are appended targets.
    device : torch.device
        Device.
    amp : bool
        Mixed precision (CUDA only).
    micro_batch : int
        Cells per forward/backward pass.
    timing : Timing
        Receives batch counts and times.
    max_batches : int, optional
        Stop after this many batches (smoke runs).
    log_interval : int, default=100
        Batches between log lines (tutorial value).

    Returns
    -------
    float
        Mean training loss over the processed batches.
    """
    import torch
    from scgpt.loss import masked_mse_loss
    from scgpt.utils import map_raw_id_to_vocab_id

    model.train()
    max_seq_len = int(TUTORIAL["max_seq_len"])
    total, n_batches = 0.0, 0
    for batch, batch_data in enumerate(loader):
        if max_batches is not None and batch >= max_batches:
            break
        start = time.perf_counter()
        batch_size = len(batch_data.y)
        batch_data.to(device)
        x = batch_data.x
        n_genes = x.shape[0] // batch_size
        values = x[:, 0].view(batch_size, n_genes)
        flags = x[:, 1].long().view(batch_size, n_genes)
        targets = batch_data.y
        input_ids = torch.arange(n_genes, device=device, dtype=torch.long)
        if n_genes > max_seq_len:
            input_ids = torch.randperm(n_genes, device=device)[:max_seq_len]
        input_values = values[:, input_ids]
        input_flags = flags[:, input_ids]
        target_values = targets[:, input_ids]
        mapped = map_raw_id_to_vocab_id(input_ids, gene_ids).repeat(batch_size, 1)
        padding = torch.zeros_like(input_values, dtype=torch.bool, device=device)
        loss_mask = (input_ids < n_output).unsqueeze(0).expand(batch_size, -1)

        model.zero_grad()
        chunks = list(range(0, batch_size, micro_batch))
        sizes = [int(loss_mask[i : i + micro_batch].sum()) for i in chunks]
        batch_loss = 0.0
        for i, weight in zip(chunks, chunk_weights(sizes), strict=True):
            part = slice(i, i + micro_batch)
            with torch.autocast(device_type="cuda", enabled=amp):
                output = model(
                    mapped[part],
                    input_values[part],
                    input_flags[part],
                    src_key_padding_mask=padding[part],
                    CLS=False,
                    CCE=False,
                    MVC=False,
                    ECS=False,
                )["mlm_output"]
                loss = masked_mse_loss(output, target_values[part], loss_mask[part])
            scaler.scale(loss * weight).backward()
            batch_loss += float(loss.item()) * weight
        scaler.unscale_(optimizer)
        with warnings.catch_warnings(record=True) as caught:
            warnings.filterwarnings("always")
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(TUTORIAL["clip_grad_norm"]),
                error_if_nonfinite=not scaler.is_enabled(),
            )
            if caught:
                logger.warning("Non-finite gradient; scale %s", scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        _sync(device)
        timing.train_seconds += time.perf_counter() - start
        timing.train_batches += 1
        timing.peak_accelerator_gb = max(
            timing.peak_accelerator_gb, _accelerator_gb(device)
        )
        total += batch_loss
        n_batches += 1
        if batch % log_interval == 0:
            logger.info(
                "batch %d/%d loss %.4f (%.2f s/batch)",
                batch,
                len(loader),
                batch_loss,
                timing.train_seconds / timing.train_batches,
            )
    return total / max(n_batches, 1)


def evaluate(
    model: Any,
    loader: Any,
    gene_ids: np.ndarray,
    n_output: int,
    device: Any,
    amp: bool,
    timing: Timing,
    max_batches: int | None = None,
) -> dict[str, np.ndarray]:
    """Predict a loader's cells as the tutorial's ``eval_perturb`` (``In[7]``).

    Parameters
    ----------
    model : scgpt.model.TransformerGenerator
        Model.
    loader : torch_geometric.loader.DataLoader
        Evaluation loader.
    gene_ids : numpy.ndarray
        Vocabulary id per input position.
    n_output : int
        Number of prepared genes kept in the output.
    device : torch.device
        Device.
    amp : bool
        Mixed precision (CUDA only).
    timing : Timing
        Receives cell counts and times.
    max_batches : int, optional
        Stop after this many batches (smoke runs).

    Returns
    -------
    dict of str to numpy.ndarray
        ``pert_cat``, ``pred`` and ``truth`` (prepared genes only), as
        ``compute_perturbation_metrics`` expects.
    """
    import torch

    model.eval()
    pert_cat: list[str] = []
    pred: list[np.ndarray] = []
    truth: list[np.ndarray] = []
    with torch.no_grad():
        for batch, batch_data in enumerate(loader):
            if max_batches is not None and batch >= max_batches:
                break
            start = time.perf_counter()
            batch_data.to(device)
            p = model.pred_perturb(
                batch_data,
                include_zero_gene=TUTORIAL["include_zero_gene"],
                gene_ids=gene_ids,
                amp=amp,
            )
            _sync(device)
            timing.eval_seconds += time.perf_counter() - start
            timing.eval_cells += len(batch_data.pert)
            timing.peak_accelerator_gb = max(
                timing.peak_accelerator_gb, _accelerator_gb(device)
            )
            pert_cat.extend(batch_data.pert)
            pred.append(p[:, :n_output].float().cpu().numpy())
            truth.append(batch_data.y[:, :n_output].float().cpu().numpy())
    return {
        "pert_cat": np.array(pert_cat),
        "pred": np.concatenate(pred).astype(np.float64),
        "truth": np.concatenate(truth).astype(np.float64),
    }


def de_reference(prepared: ad.AnnData, conditions: Sequence[str]) -> ad.AnnData:
    """Return control cells with GEARS' DE ranking for ``conditions``.

    ``compute_perturbation_metrics`` reads the GEARS DE ranking
    (``uns["rank_genes_groups_cov_all"]``) from the control AnnData for its
    ``pearson_de`` metrics; it is computed with cell-gears 0.0.2
    ``get_DE_genes`` on the control cells and the cells of ``conditions``
    only (each group is ranked against control, so other cells do not
    change it). It is logged, not used for selection.

    Parameters
    ----------
    prepared : anndata.AnnData
        Prepared cells (prepared genes, log-normalised ``X``).
    conditions : Sequence of str
        Package labels to rank (e.g. the validation labels).

    Returns
    -------
    anndata.AnnData
        Control cells, ``var_names`` = genes, with the DE ranking in ``uns``.
    """
    from gears.data_utils import get_DE_genes

    labels = prepared.obs[PERT_COL].astype(str)
    keep = labels.isin([CONTROL, *conditions]).to_numpy()
    sub = ad.AnnData(
        X=sp.csr_matrix(prepared.X[keep], dtype=np.float32),
        obs=pd.DataFrame(
            {
                "condition": [to_gears_label(x) for x in labels[keep]],
                "cell_type": CELL_TYPE,
            },
            index=prepared.obs_names[keep].astype(str),
        ),
        var=pd.DataFrame(index=pd.Index([str(g) for g in prepared.var_names])),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sub = get_DE_genes(sub)
    control = sub[sub.obs["condition"] == GEARS_CONTROL].copy()
    control.uns["rank_genes_groups_cov_all"] = sub.uns["rank_genes_groups_cov_all"]
    return control


def predict_means(
    model: Any,
    labels: Sequence[str],
    control: sp.csr_matrix,
    positions: Mapping[str, list[int]],
    gene_ids: np.ndarray,
    n_output: int,
    device: Any,
    amp: bool,
    pool_size: int,
    batch_size: int,
    rng: np.random.Generator,
    timing: Timing,
) -> np.ndarray:
    """Predict mean expression per perturbation as the tutorial's ``predict``.

    For every label, ``pool_size`` control cells are drawn at random (with
    replacement, as ``create_cell_graph_dataset_for_prediction``), flagged
    with the perturbation, passed through ``pred_perturb`` and averaged
    (``In[10]``).

    Parameters
    ----------
    model : scgpt.model.TransformerGenerator
        Fine-tuned model.
    labels : Sequence of str
        Package labels to predict.
    control : scipy.sparse.csr_matrix
        Control cells of the input panel.
    positions : Mapping of str to list of int
        Perturbed positions per label.
    gene_ids : numpy.ndarray
        Vocabulary id per input position.
    n_output : int
        Number of prepared genes kept.
    device : torch.device
        Device.
    amp : bool
        Mixed precision (CUDA only).
    pool_size : int
        Control cells per perturbation.
    batch_size : int
        Cells per forward pass.
    rng : numpy.random.Generator
        Random generator.
    timing : Timing
        Receives cell counts and times.

    Returns
    -------
    numpy.ndarray
        ``(len(labels), n_output)`` predicted means.
    """
    from torch_geometric.loader import DataLoader

    means = np.empty((len(labels), n_output), dtype=np.float64)
    for i, label in enumerate(labels):
        rows = rng.integers(0, control.shape[0], pool_size)
        cells = PairedCells(control, rows, rows, [label] * pool_size, positions)
        loader = DataLoader(cells, batch_size=batch_size, shuffle=False)
        result = evaluate(model, loader, gene_ids, n_output, device, amp, timing)
        means[i] = result["pred"].mean(axis=0)
        if i % 10 == 0:
            logger.info("Predicted %d/%d perturbations", i + 1, len(labels))
    return means


def count_parameters(model: Any, loaded: Sequence[str]) -> dict[str, int]:
    """Count total, trainable, frozen and checkpoint-initialised parameters.

    Parameters
    ----------
    model : torch.nn.Module
        Model.
    loaded : Sequence of str
        Names of parameters initialised from the checkpoint.

    Returns
    -------
    dict of str to int
        ``total``, ``trainable``, ``frozen``, ``pretrained``.
    """
    names = set(loaded)
    total = trainable = pretrained = 0
    for name, param in model.named_parameters():
        total += param.numel()
        trainable += param.numel() if param.requires_grad else 0
        pretrained += param.numel() if name in names else 0
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "pretrained": pretrained,
    }


def build_model(model_dir: Path, device: Any) -> tuple[Any, Any, list[str]]:
    """Create ``TransformerGenerator`` and load the pretrained parameters.

    Model size comes from ``args.json`` (``In[5]``); only parameters with the
    tutorial's prefixes are loaded (``In[6]``). Without flash-attn scGPT uses
    ``torch.nn.TransformerEncoder``; ``scgpt.utils.load_pretrained`` renames
    the checkpoint's flash-attn ``Wqkv`` weights to ``in_proj_*`` (the
    tutorial's own loading code assumes flash-attn and would fail).

    Parameters
    ----------
    model_dir : pathlib.Path
        Checkpoint folder.
    device : torch.device
        Target device.

    Returns
    -------
    model : scgpt.model.TransformerGenerator
        Model on ``device``.
    vocab : scgpt.tokenizer.GeneVocab
        Vocabulary with the special tokens.
    loaded : list of str
        Names of the loaded parameters.
    """
    import torch
    from scgpt.model import TransformerGenerator
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    from scgpt.utils import load_pretrained

    vocab = GeneVocab.from_file(model_dir / "vocab.json")
    for token in SPECIAL_TOKENS:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab[PAD_TOKEN])
    config = json.loads((model_dir / "args.json").read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = TransformerGenerator(
            len(vocab),
            config["embsize"],
            config["nheads"],
            config["d_hid"],
            config["nlayers"],
            nlayers_cls=config["n_layers_cls"],
            n_cls=1,
            vocab=vocab,
            dropout=float(TUTORIAL["dropout"]),
            pad_token=PAD_TOKEN,
            pad_value=int(TUTORIAL["pad_value"]),
            pert_pad_id=int(TUTORIAL["pert_pad_id"]),
            use_fast_transformer=bool(TUTORIAL["use_fast_transformer"]),
        )
    # Inference fast path: nested tensors are not implemented on MPS; the
    # padding mask is all False, so this does not change outputs.
    model.transformer_encoder.enable_nested_tensor = False
    model.transformer_encoder.use_nested_tensor = False
    state = torch.load(
        model_dir / "best_model.pt", map_location="cpu", weights_only=True
    )
    if not model.use_fast_transformer:
        state = {k.replace("Wqkv.", "in_proj_"): v for k, v in state.items()}
    own = model.state_dict()
    loaded = [
        k
        for k, v in state.items()
        if k.startswith(LOAD_PREFIXES) and k in own and v.shape == own[k].shape
    ]
    expected = [k for k in own if k.startswith(LOAD_PREFIXES)]
    if sorted(loaded) != sorted(expected):
        raise RuntimeError("Checkpoint does not cover the tutorial's prefixes")
    load_pretrained(model, state, prefix=list(LOAD_PREFIXES), verbose=False)
    return model.to(device), vocab, loaded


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


def _device_name(device: Any) -> str:
    import platform

    import torch

    if device.type == "cuda":
        return f"cuda:{torch.cuda.get_device_name(device)}"
    if device.type == "mps":
        return f"mps:{platform.machine()}"
    return "cpu"


def _gpu_name(device: Any) -> str | None:
    """Return the CUDA device name (``nvidia-smi`` name), else ``None``."""
    import torch

    if device.type == "cuda":
        return str(torch.cuda.get_device_name(device))
    return None


def load_fit_cells(input_dir: Path) -> tuple[dict[str, Any], ad.AnnData]:
    """Read the export and keep only train and validation cells.

    Parameters
    ----------
    input_dir : pathlib.Path
        Output of ``scfmbench export-split``.

    Returns
    -------
    split : dict
        Parsed ``split.json``.
    prepared : anndata.AnnData
        Cells of the train (incl. control) and validation labels; test cells
        are dropped on load.

    Raises
    ------
    RuntimeError
        If the genes differ from ``split.json``, ``train`` lacks the control
        label, or a train/val label has no cells.
    """
    split = json.loads((input_dir / SPLIT_JSON).read_text(encoding="utf-8"))
    if CONTROL not in split["train"]:
        raise RuntimeError("split.json train has no control label")
    fit_labels = [*split["train"], *split["val"]]
    if set(fit_labels) & set(split["test"]):
        raise RuntimeError("split.json test overlaps train/val")
    prepared = ad.read_h5ad(input_dir / PREPARED_H5AD)
    if [str(g) for g in prepared.var_names] != [str(g) for g in split["genes"]]:
        raise RuntimeError("prepared.h5ad genes differ from split.json")
    labels = prepared.obs[PERT_COL].astype(str)
    prepared = prepared[labels.isin(fit_labels).to_numpy()].copy()
    if set(prepared.obs[PERT_COL].astype(str)) != set(fit_labels):
        raise RuntimeError("Prepared cells do not cover the train/val labels")
    return split, prepared


def write_predictions(
    means: pd.DataFrame,
    control: sp.csr_matrix,
    out_dir: Path,
    n_cells: int,
    seed: int,
) -> list[str]:
    """Write ``predicted_means.parquet`` and ``predictions.h5ad``.

    Parameters
    ----------
    means : pandas.DataFrame
        Predicted means (index test labels, columns prepared genes).
    control : scipy.sparse.csr_matrix
        Real control cells (prepared genes), the base of synthesised cells.
    out_dir : pathlib.Path
        Output folder.
    n_cells : int
        Synthetic cells per perturbation.
    seed : int
        Seed of the cell synthesis.

    Returns
    -------
    list of str
        Sidecar notes (share of negative means).

    Raises
    ------
    RuntimeError
        If a mean is not finite.
    """
    values = means.to_numpy()
    if not np.isfinite(values).all():
        raise RuntimeError("scGPT predicted non-finite values")
    notes: list[str] = []
    negative = int((values < 0).sum())
    if negative:
        notes.append(
            f"{negative} predicted means < 0 ({negative / values.size:.2%}); "
            "synthesize_cells clips cells at 0"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    means.to_parquet(out_dir / MEANS_PARQUET)
    control_mean = pd.Series(
        np.asarray(control.mean(axis=0)).ravel(),
        index=means.columns,
        name="control_mean",
    )
    cells = synthesize_cells(
        means, control, control_mean, n_cells, np.random.default_rng(seed)
    )
    cells.write_h5ad(out_dir / PREDICTIONS_H5AD)
    return notes


def make_sidecar(
    *,
    seed: int,
    device_type: str,
    device_name: str,
    total_hours: float,
    n_parameters: int,
    budget: dict[str, float | int | str | None],
    fit_seconds: float,
    predict_seconds: float,
    notes: Sequence[str],
) -> dict[str, Any]:
    """Return the compute sidecar (``docs/PREDICTION_CONTRACT.md``).

    Parameters
    ----------
    seed : int
        Run seed.
    device_type : str
        ``"cpu"``, ``"mps"`` or ``"cuda"``; GPU hours are 0 on CPU, else
        the wall-clock time of the whole run.
    device_name : str
        Device description.
    total_hours : float
        Wall-clock hours of the run.
    n_parameters : int
        Total parameters.
    budget : dict
        ``finetune_budget`` (scalars only).
    fit_seconds, predict_seconds : float
        Wall-clock seconds of fine-tuning and prediction.
    notes : Sequence of str
        Run-specific notes, appended to the fixed ones.

    Returns
    -------
    dict
        Sidecar.
    """
    return {
        "model": "scgpt",
        "model_revision": (
            f"scGPT_human best_model.pt sha256:{CHECKPOINT_FILES['best_model.pt']}; "
            f"scgpt=={_versions().get('scgpt', 'unknown')}"
        ),
        "seed": seed,
        "gpu_hours": 0.0 if device_type == "cpu" else total_hours,
        "cpu_hours": _cpu_hours(),
        "n_parameters": n_parameters,
        "finetune_budget": budget,
        "cell_level_model": False,
        "device": device_name,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "peak_memory_mb": _peak_rss_mb(),
        "package_versions": _versions(),
        "notes": [
            "scGPT perturbation fine-tuning as in the scGPT tutorial; trained on "
            "train (incl. control cells), best epoch and early stopping on val "
            "pearson (tutorial rule); test cells dropped on load",
            "all parameters trainable; encoder, value_encoder and "
            "transformer_encoder initialised from scGPT_human, perturbation "
            "encoder and decoder from scratch",
            "flash-attn not installed: torch.nn.TransformerEncoder with the "
            "checkpoint's Wqkv weights mapped to in_proj (scgpt load_pretrained)",
            "mean-only model: cells synthesised with sc_fm_bench synthesize_cells",
            *notes,
        ],
    }


def run(
    input_dir: Path,
    out_dir: Path,
    model_dir: Path,
    seed: int,
    epochs: int = int(TUTORIAL["epochs"]),
    device: str = "auto",
    n_cells: int = 100,
    micro_batch: int | None = None,
    eval_batch_size: int = int(TUTORIAL["eval_batch_size"]),
    pool_size: int = int(TUTORIAL["pool_size"]),
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Fine-tune scGPT on one exported split and write predictions and sidecar.

    Parameters
    ----------
    input_dir : pathlib.Path
        Output of ``scfmbench export-split``.
    out_dir : pathlib.Path
        Receives ``predictions.h5ad``, ``compute.json`` and
        ``predicted_means.parquet``.
    model_dir : pathlib.Path
        ``scGPT_human`` checkpoint folder.
    seed : int
        Run seed (seeds numpy, random, torch and the control pairing).
    epochs : int, default=15
        Maximum epochs (tutorial 15; early stopping patience 10).
    device : str, default="auto"
        torch device, or ``"auto"`` (CUDA, else MPS, else CPU).
    n_cells : int, default=100
        Synthetic cells per perturbation.
    micro_batch : int, optional
        Cells per forward/backward pass (exact gradient accumulation within
        the tutorial's batch of 64); default the whole batch.
    eval_batch_size : int, default=64
        Cells per inference pass (does not change predictions).
    pool_size : int, default=300
        Control cells averaged per test perturbation.
    max_train_batches : int, optional
        Cap on training batches per epoch (smoke runs only).
    max_val_batches : int, optional
        Cap on validation batches per epoch (smoke runs only).
    num_workers : int, default=0
        DataLoader worker processes.

    Returns
    -------
    dict
        The compute sidecar that was written.
    """
    import torch
    from scgpt.utils import compute_perturbation_metrics
    from torch_geometric.loader import DataLoader

    model_dir = model_dir.resolve()
    check_checkpoint(model_dir)
    split, prepared = load_fit_cells(input_dir)
    genes = [str(g) for g in split["genes"]]
    fit_labels = list(split["train"]) + list(split["val"])
    cell_labels = prepared.obs[PERT_COL].astype(str).to_numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []

    torch_device = torch.device(resolve_device(device))
    amp = bool(TUTORIAL["amp"]) and torch_device.type == "cuda"
    batch_size = int(TUTORIAL["batch_size"])
    micro = micro_batch or batch_size
    _seed_everything(seed)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    labels_all = [*fit_labels, *split["test"]]
    panel = input_panel(genes, labels_all)
    extra = panel[len(genes) :]
    positions = pert_positions(labels_all, panel)
    matrix = sp.hstack(
        [
            sp.csr_matrix(prepared.X, dtype=np.float32),
            sp.csr_matrix((prepared.n_obs, len(extra)), dtype=np.float32),
        ],
        format="csr",
    )
    if extra:
        notes.append(
            f"targets outside the prepared genes appended as input tokens with "
            f"value 0, excluded from loss and output: {', '.join(extra)}"
        )
    model, vocab, loaded = build_model(model_dir, torch_device)
    gene_ids, missing = vocab_ids(panel, vocab.get_stoi(), vocab[PAD_TOKEN])
    logger.info(
        "%d/%d input genes in the scGPT vocabulary (size %d); missing -> <pad>",
        len(panel) - len(missing),
        len(panel),
        len(vocab),
    )
    missing_targets = sorted(set(missing) & set(target_genes(labels_all)))
    if missing_targets:
        notes.append(f"targets without a vocabulary token: {missing_targets}")

    is_train = np.isin(cell_labels, list(split["train"]))
    is_val = np.isin(cell_labels, list(split["val"]))
    inputs = pair_controls(cell_labels, rng)
    train_rows = np.flatnonzero(is_train)
    val_rows = np.flatnonzero(is_val)
    train_set = PairedCells(
        matrix, train_rows, inputs[train_rows], cell_labels[train_rows], positions
    )
    val_set = PairedCells(
        matrix, val_rows, inputs[val_rows], cell_labels[val_rows], positions
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set,  # type: ignore[arg-type]
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,  # type: ignore[arg-type]
        batch_size=eval_batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    reference = de_reference(prepared, list(split["val"]))
    counts = count_parameters(model, loaded)
    logger.info("Parameters: %s; device %s; AMP %s", counts, torch_device, amp)
    preprocess_seconds = time.perf_counter() - start

    optimizer = torch.optim.Adam(model.parameters(), lr=float(TUTORIAL["lr"]))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, int(TUTORIAL["schedule_interval"]), gamma=float(TUTORIAL["gamma"])
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    timing = Timing()
    best_state: dict[str, Any] | None = None
    best_pearson, patience, epochs_run = 0.0, 0, 0
    train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            gene_ids,
            len(genes),
            torch_device,
            amp,
            micro,
            timing,
            max_batches=max_train_batches,
        )
        _empty_cache(torch_device)
        logger.info(
            "epoch %d: %d train batches, %.2f s/batch, accelerator %.1f GB",
            epoch,
            timing.train_batches,
            timing.train_seconds / max(timing.train_batches, 1),
            timing.peak_accelerator_gb,
        )
        result = evaluate(
            model,
            val_loader,
            gene_ids,
            len(genes),
            torch_device,
            amp,
            timing,
            max_batches=max_val_batches,
        )
        metrics = {
            k: float(v)
            for k, v in compute_perturbation_metrics(result, reference).items()
        }
        timing.val_metrics.append(metrics)
        timing.val_pearson.append(metrics["pearson"])
        epochs_run = epoch
        logger.info(
            "epoch %d: train loss %.4f, val %s (%.0f s)",
            epoch,
            loss,
            metrics,
            time.perf_counter() - epoch_start,
        )
        if metrics["pearson"] > best_pearson:
            best_pearson = metrics["pearson"]
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= int(TUTORIAL["early_stop"]):
                logger.info("Early stop at epoch %d", epoch)
                break
        _empty_cache(torch_device)
        scheduler.step()
    train_seconds = time.perf_counter() - train_start
    if best_state is None:
        raise RuntimeError("No epoch reached a positive validation Pearson")
    model.load_state_dict(best_state)
    del optimizer, scheduler, scaler, best_state
    _empty_cache(torch_device)

    predict_start = time.perf_counter()
    _seed_everything(seed)
    test = list(split["test"])
    control = matrix[cell_labels == CONTROL]
    predict_timing = Timing()
    predicted = predict_means(
        model,
        test,
        control,
        positions,
        gene_ids,
        len(genes),
        torch_device,
        amp,
        pool_size,
        eval_batch_size,
        np.random.default_rng(seed),
        predict_timing,
    )
    means = pd.DataFrame(
        predicted, index=pd.Index(test, name=PERT_COL), columns=pd.Index(genes)
    )
    predict_seconds = time.perf_counter() - predict_start
    control_x = sp.csr_matrix(prepared.X[cell_labels == CONTROL])
    notes += write_predictions(means, control_x, out_dir, n_cells, seed)

    smoke = max_train_batches is not None or max_val_batches is not None
    if smoke:
        notes.append(
            f"SMOKE RUN: at most {max_train_batches} train / {max_val_batches} "
            "val batches per epoch; not a benchmark result"
        )
    total_hours = (time.perf_counter() - start) / SECONDS_PER_HOUR
    seconds_per_batch = timing.train_seconds / max(timing.train_batches, 1)
    val_seconds_per_cell = timing.eval_seconds / max(timing.eval_cells, 1)
    predict_seconds_per_cell = predict_timing.eval_seconds / max(
        predict_timing.eval_cells, 1
    )
    budget: dict[str, float | int | str | None] = {
        "epochs": epochs,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch(timing.val_pearson),
        "batch_size": batch_size,
        "micro_batch_size": micro,
        "eval_batch_size": eval_batch_size,
        "lr": float(TUTORIAL["lr"]),
        "lr_schedule": "StepLR(step_size=1, gamma=0.9)",
        "early_stop_patience": int(TUTORIAL["early_stop"]),
        "max_seq_len": int(TUTORIAL["max_seq_len"]),
        "include_zero_gene": str(TUTORIAL["include_zero_gene"]),
        "amp": int(amp),
        "pool_size": pool_size,
        "input_genes": len(panel),
        "input_genes_in_vocab": len(panel) - len(missing),
        "trainable_parameters": counts["trainable"],
        "frozen_parameters": counts["frozen"],
        "pretrained_parameters_loaded": counts["pretrained"],
        "train_cells": len(train_set),
        "val_cells": len(val_set),
        "train_batches_run": timing.train_batches,
        "train_seconds_per_batch": seconds_per_batch,
        "val_seconds_per_cell": val_seconds_per_cell,
        "predict_seconds_per_cell": predict_seconds_per_cell,
        "peak_accelerator_gb": max(
            timing.peak_accelerator_gb, predict_timing.peak_accelerator_gb
        ),
        "preprocess_seconds": round(preprocess_seconds, 1),
        "gpu_name": _gpu_name(torch_device),
        "smoke": int(smoke),
    }
    if smoke:
        estimate = extrapolate_hours(
            seconds_per_batch=seconds_per_batch,
            train_cells=len(train_set),
            val_seconds_per_cell=val_seconds_per_cell,
            val_cells=len(val_set),
            predict_seconds_per_cell=predict_seconds_per_cell,
            n_test=len(test),
            preprocess_seconds=preprocess_seconds,
        )
        budget.update(estimate)
        notes.append(
            "smoke estimate of a full run (tutorial batch size, "
            f"{TUTORIAL['epochs']} epochs, pool {TUTORIAL['pool_size']}): "
            f"{estimate['est_hours_per_epoch']:.2f} h/epoch, "
            f"{estimate['est_hours_per_seed']:.2f} h/seed"
        )
        logger.info(
            "SMOKE ESTIMATE on %s: %.3f s/batch x %d batches -> %.2f h/epoch, "
            "%.2f h/seed (%d epochs, upper bound)",
            _device_name(torch_device),
            seconds_per_batch,
            int(estimate["est_train_batches_per_epoch"]),
            estimate["est_hours_per_epoch"],
            estimate["est_hours_per_seed"],
            int(TUTORIAL["epochs"]),
        )
    curve = ", ".join(f"{v:.4f}" for v in timing.val_pearson)
    sidecar = make_sidecar(
        seed=seed,
        device_type=torch_device.type,
        device_name=_device_name(torch_device),
        total_hours=total_hours,
        n_parameters=counts["total"],
        budget=budget,
        fit_seconds=train_seconds,
        predict_seconds=predict_seconds,
        notes=[f"validation pearson per epoch (selection metric): {curve}", *notes],
    )
    (out_dir / COMPUTE_JSON).write_text(json.dumps(sidecar, indent=2) + "\n", "utf-8")
    logger.info("Wrote %s and %s", out_dir / PREDICTIONS_H5AD, out_dir / COMPUTE_JSON)
    return sidecar


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point (``scfmbench-scgpt``).

    Parameters
    ----------
    argv : Sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="export-split dir")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("data/scgpt/scGPT_human")
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=int(TUTORIAL["epochs"]))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument(
        "--eval-batch-size", type=int, default=int(TUTORIAL["eval_batch_size"])
    )
    parser.add_argument("--pool-size", type=int, default=int(TUTORIAL["pool_size"]))
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    run(
        args.input,
        args.out,
        args.model_dir,
        args.seed,
        epochs=args.epochs,
        device=args.device,
        n_cells=args.n_cells,
        micro_batch=args.micro_batch_size,
        eval_batch_size=args.eval_batch_size,
        pool_size=args.pool_size,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        num_workers=args.num_workers,
    )
