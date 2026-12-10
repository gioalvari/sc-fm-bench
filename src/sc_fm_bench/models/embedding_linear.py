"""Linear model with pretrained (scGPT) gene embeddings.

Port of the ``lpm_scgptGeneEmb`` arm of Ahlmann-Eltze, Huber & Anders
(Nat Methods 2025; github.com/const-ae/linear_perturbation_prediction-Paper,
paths relative to that repository). The same script,
``benchmark/src/run_linear_pretrained_model.R``, fits every linear arm; only
the ``--gene_embedding`` / ``--pert_embedding`` arguments change:

* ``lpm_selftrained``: both ``training_data`` (PCA of the training
  pseudobulks), i.e. :class:`~sc_fm_bench.models.predictors.LinearPredictor`.
* ``lpm_scgptGeneEmb``: ``--gene_embedding <scGPT tsv>
  --pert_embedding training_data``
  (``benchmark/submission/run_perturbation_benchmark.R:35``): the pretrained
  embedding replaces the gene embedding ``G`` only; ``P`` stays the PCA
  embedding of the target gene. This is :class:`ScGPTGeneLinearPredictor`.
* Pretrained *perturbation* embeddings are only run with GEARS GO and
  Replogle K562/RPE1 PCA embeddings (``:37-39``), never with scGPT, and no arm
  uses a pretrained embedding on both sides. :class:`ScGPTPertLinearPredictor`
  (``G`` = PCA, ``P`` = scGPT) and :class:`ScGPTBothLinearPredictor`
  (``G = P`` = scGPT) are extensions with the same script semantics, not
  paper arms. The paper runs the linear arms on the single-perturbation
  datasets only (``:31-39``); Norman doubles have no linear arm (``:63-75``).

The scGPT gene embedding is the data-independent output of scGPT's gene
encoder, ``LayerNorm(token embedding)`` of the ``scGPT_human`` checkpoint
(``benchmark/src/extract_gene_embedding_scgpt.py:103-112``; 512 dims), exported
by ``models/scgpt`` (``scfmbench-scgpt-embeddings``) as a parquet table
(index gene symbol, one column per dimension).

Fitting (``run_linear_pretrained_model.R``), identical to ``LinearPredictor``
apart from where ``G`` and ``P`` come from:

* ``Y`` = training pseudobulk minus the control mean (``:84,88``), with
  ``ctrl`` added as a training condition whose embedding is zero
  (``:64-66,134-136``), centred per gene by ``b = rowMeans(Y)`` (``:38-39``).
* A file embedding is read as is (no scaling or centring, ``:112,132``); a
  ``training_data`` embedding is ``prcomp_irlba`` of the genes x training
  conditions matrix with ``pca_dim = 10`` (``:8,96,116``). For ``P`` the
  embedding of perturbation ``A`` is the column for gene ``A`` (``:118``).
* Genes are matched by name to ``G``'s rows and training conditions to
  ``P``'s columns (``:137-138``); unmatched genes and conditions are dropped
  from the fit (``:147-149``); fewer than two matches stop the script
  (``:139-144``).
* ``K = (G'G + lambda I)^-1 G' Y P' (P P' + lambda I)^-1`` with
  ``ridge_penalty = 0.1`` on both sides (``:9,45,150-151``); prediction
  ``G K p + b + baseline`` (``:160``).

Deviations from the reference:

* Genes without a pretrained embedding get no prediction in the reference
  (rows dropped, ``:158-163``). Here they get a zero row in ``G``. A zero row
  adds nothing to ``G'G`` or ``G'Y``, so ``K`` is unchanged, and their
  prediction is ``b + control_mean`` (the mean training change), so every
  predictor is scored on the same genes.
* Combinations and target genes without a perturbation embedding are handled
  as in :class:`~sc_fm_bench.models.predictors.LinearPredictor`
  (``combo_strategy``, ``on_missing_gene``): by default
  ``p_{A+B} = p_A + p_B``.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal, Self

import numpy as np
import pandas as pd

from sc_fm_bench.logging import get_logger
from sc_fm_bench.models.predictors import (
    LinearPredictor,
    _validate_fit_inputs,
    parse_perturbation,
    register_predictor,
)

logger = get_logger(__name__)

EmbeddingSource = Literal["pca", "pretrained"]

DEFAULT_SCGPT_EMBEDDINGS = Path("data") / "scgpt" / "gene_embeddings.parquet"
EXPORT_COMMAND = (
    "uv run --project models/scgpt scfmbench-scgpt-embeddings "
    "--input data/exports/<dataset>/seed1 [seed2 ...] "
    "--out data/scgpt/gene_embeddings.parquet (see models/scgpt/README.md)"
)
MIN_MATCHES = 2


def load_gene_embeddings(path: Path | str) -> pd.DataFrame:
    """Read a pretrained gene-embedding table.

    Parameters
    ----------
    path : pathlib.Path or str
        Parquet file, index = gene symbol, columns = embedding dimensions.

    Returns
    -------
    pandas.DataFrame
        Float64 table (genes x dimensions) with string gene index.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist; the message gives the export command.
    ValueError
        On an empty table, duplicated genes or non-finite values.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Gene-embedding table {path} not found. Export the scGPT gene "
            f"embeddings first: {EXPORT_COMMAND}"
        )
    table = pd.read_parquet(path)
    if table.empty or table.shape[1] == 0:
        raise ValueError(f"Gene-embedding table {path} is empty.")
    table.index = table.index.astype(str)
    if table.index.has_duplicates:
        raise ValueError(f"Gene-embedding table {path} has duplicated genes.")
    values = table.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Gene-embedding table {path} contains non-finite values.")
    return pd.DataFrame(values, index=table.index, columns=table.columns)


class EmbeddingLinearPredictor(LinearPredictor):
    """Bilinear ridge model with PCA or pretrained gene/perturbation embeddings.

    ``gene_embedding`` and ``pert_embedding`` choose, for ``G`` and ``P``
    respectively, between the PCA of the training pseudobulks (``"pca"``, the
    R script's ``training_data``) and the pretrained table at
    ``embeddings_path`` (``"pretrained"``, the R script's tsv path). With both
    ``"pca"`` the model equals :class:`LinearPredictor`. See the module
    docstring for the reference and the deviations.

    After :meth:`fit`, ``coverage_`` holds the number of genes, of genes with
    a ``G`` row, of training conditions in the ridge fit, and of training
    conditions without a ``P`` column.
    """

    name: ClassVar[str] = "linear_emb"

    def __init__(
        self,
        gene_embedding: EmbeddingSource = "pretrained",
        pert_embedding: EmbeddingSource = "pca",
        embeddings_path: Path | str = DEFAULT_SCGPT_EMBEDDINGS,
        n_components: int = 10,
        ridge_penalty: float = 0.1,
        combo_strategy: Literal["sum_embeddings", "nan"] = "sum_embeddings",
        on_missing_gene: Literal["raise", "control"] = "raise",
    ) -> None:
        """Configure the model.

        Parameters
        ----------
        gene_embedding : {"pca", "pretrained"}, default="pretrained"
            Source of the gene embedding ``G``.
        pert_embedding : {"pca", "pretrained"}, default="pca"
            Source of the perturbation embedding ``P``.
        embeddings_path : pathlib.Path or str
            Pretrained table (read at :meth:`fit`), default
            ``data/scgpt/gene_embeddings.parquet``.
        n_components : int, default=10
            PCA dimensions for a ``"pca"`` embedding (``--pca_dim``).
        ridge_penalty : float, default=0.1
            Ridge penalty on both sides of the bilinear fit.
        combo_strategy : {"sum_embeddings", "nan"}, default="sum_embeddings"
            How to embed combinations (see :class:`LinearPredictor`).
        on_missing_gene : {"raise", "control"}, default="raise"
            Behaviour for a target gene without a perturbation embedding.

        Raises
        ------
        ValueError
            On invalid hyperparameters or embedding sources.
        """
        super().__init__(
            n_components=n_components,
            ridge_penalty=ridge_penalty,
            combo_strategy=combo_strategy,
            on_missing_gene=on_missing_gene,
        )
        for source in (gene_embedding, pert_embedding):
            if source not in ("pca", "pretrained"):
                raise ValueError(f"Unknown embedding source: {source!r}.")
        self.gene_embedding = gene_embedding
        self.pert_embedding = pert_embedding
        self.embeddings_path = Path(embeddings_path)
        self._pert_matrix: np.ndarray | None = None
        self._pert_position: dict[str, int] = {}
        self.coverage_: dict[str, int] = {}

    def fit(self, train_means: pd.DataFrame, control_mean: pd.Series) -> Self:
        """Build ``G`` and ``P`` and fit the bilinear ridge coefficients.

        Raises
        ------
        FileNotFoundError
            If a pretrained embedding is requested and the table is missing.
        ValueError
            If fewer than two genes have a ``G`` row or fewer than two
            training conditions (control included) have a ``P`` column, as
            in the reference (``run_linear_pretrained_model.R:139-144``).
        """
        perturbed, control = _validate_fit_inputs(train_means, control_mean)
        genes = [str(gene) for gene in control.index]
        baseline = control.to_numpy()

        pca: np.ndarray | None = None
        if "pca" in (self.gene_embedding, self.pert_embedding):
            expression = np.column_stack([perturbed.to_numpy().T, baseline])
            pca = self._pca_scores(expression)
        pretrained: pd.DataFrame | None = None
        if "pretrained" in (self.gene_embedding, self.pert_embedding):
            pretrained = load_gene_embeddings(self.embeddings_path)

        if self.gene_embedding == "pca":
            assert pca is not None
            gene_emb = pca
            n_embedded = len(genes)
        else:
            assert pretrained is not None
            rows = pretrained.reindex(genes)
            has_row = rows.notna().all(axis=1).to_numpy()
            n_embedded = int(has_row.sum())
            if n_embedded < MIN_MATCHES:
                raise ValueError(
                    "Too few matches between gene names and the gene embedding "
                    f"({n_embedded} of {len(genes)} genes in {self.embeddings_path})."
                )
            gene_emb = np.where(has_row[:, None], rows.to_numpy(), 0.0)

        if self.pert_embedding == "pca":
            assert pca is not None
            self._pert_matrix = pca
            self._pert_position = {gene: pos for pos, gene in enumerate(genes)}
        else:
            assert pretrained is not None
            self._pert_matrix = pretrained.to_numpy()
            self._pert_position = {
                str(gene): pos for pos, gene in enumerate(pretrained.index)
            }

        matched = [
            str(label) for label in perturbed.index if str(label) in self._pert_position
        ]
        if len(matched) + 1 < MIN_MATCHES:
            raise ValueError(
                "Too few matches between training conditions and the "
                "perturbation embedding: no training single perturbation has one."
            )
        self.coverage_ = {
            "n_genes": len(genes),
            "n_genes_embedded": n_embedded,
            "n_train_conditions_fit": len(matched),
            "n_train_conditions_unmatched": len(perturbed) - len(matched),
        }
        logger.info(
            "%s (G=%s, P=%s): %d/%d genes with a G row (others predicted as the "
            "mean training change); %d training conditions in the ridge fit, %d "
            "without a P column (combinations or unembedded targets) excluded.",
            self.name,
            self.gene_embedding,
            self.pert_embedding,
            n_embedded,
            len(genes),
            len(matched),
            len(perturbed) - len(matched),
        )
        change = perturbed.loc[matched].to_numpy().T - baseline[:, None]
        change = np.column_stack([change, np.zeros_like(baseline)])
        pert_emb = np.column_stack(
            [
                self._pert_matrix[[self._pert_position[g] for g in matched]].T,
                np.zeros(self._pert_matrix.shape[1]),
            ]
        )
        self._center = change.mean(axis=1)
        self._coefficients = self._solve_y_axb(
            change - self._center[:, None], gene_emb, pert_emb
        )
        self._gene_embedding = gene_emb
        # Stored last so that a failed fit leaves the model unfitted.
        self._store_control(control)
        return self

    def _embed(self, label: str, gene_emb: np.ndarray) -> np.ndarray | None:
        """Return the perturbation embedding ``p`` from the ``P`` table.

        ``gene_emb`` (``G``, passed by :meth:`LinearPredictor.predict`) is not
        used: ``p`` is looked up in the perturbation table built at fit.
        """
        del gene_emb
        assert self._pert_matrix is not None
        targets = parse_perturbation(label)
        if len(targets) > 1 and self.combo_strategy == "nan":
            return None
        embedding = np.zeros(self._pert_matrix.shape[1])
        for gene in targets:
            position = self._pert_position.get(gene)
            if position is None:
                if self.on_missing_gene == "raise":
                    raise ValueError(
                        f"Target gene {gene!r} of perturbation {label!r} has no "
                        f"{self.pert_embedding} perturbation embedding. Use "
                        "on_missing_gene='control' to predict a zero embedding."
                    )
                logger.warning(
                    "%s: target gene %r has no perturbation embedding; using the "
                    "control (zero) embedding.",
                    self.name,
                    gene,
                )
                continue
            embedding += self._pert_matrix[position]
        return embedding


class _FixedEmbeddingLinearPredictor(EmbeddingLinearPredictor):
    """Embedding linear model whose ``G``/``P`` sources are fixed by its name."""

    gene_source: ClassVar[EmbeddingSource]
    pert_source: ClassVar[EmbeddingSource]

    def __init__(
        self,
        embeddings_path: Path | str = DEFAULT_SCGPT_EMBEDDINGS,
        n_components: int = 10,
        ridge_penalty: float = 0.1,
        combo_strategy: Literal["sum_embeddings", "nan"] = "sum_embeddings",
        on_missing_gene: Literal["raise", "control"] = "raise",
    ) -> None:
        """Configure the model (see :class:`EmbeddingLinearPredictor`)."""
        super().__init__(
            gene_embedding=self.gene_source,
            pert_embedding=self.pert_source,
            embeddings_path=embeddings_path,
            n_components=n_components,
            ridge_penalty=ridge_penalty,
            combo_strategy=combo_strategy,
            on_missing_gene=on_missing_gene,
        )


class ScGPTGeneLinearPredictor(_FixedEmbeddingLinearPredictor):
    """``G`` = scGPT gene embedding, ``P`` = PCA (paper arm ``lpm_scgptGeneEmb``)."""

    name: ClassVar[str] = "linear_scgpt_gene"
    gene_source: ClassVar[EmbeddingSource] = "pretrained"
    pert_source: ClassVar[EmbeddingSource] = "pca"


class ScGPTPertLinearPredictor(_FixedEmbeddingLinearPredictor):
    """``G`` = PCA, ``P`` = scGPT embedding of the target gene (not a paper arm)."""

    name: ClassVar[str] = "linear_scgpt_pert"
    gene_source: ClassVar[EmbeddingSource] = "pca"
    pert_source: ClassVar[EmbeddingSource] = "pretrained"


class ScGPTBothLinearPredictor(_FixedEmbeddingLinearPredictor):
    """``G`` and ``P`` = scGPT gene embedding (not a paper arm)."""

    name: ClassVar[str] = "linear_scgpt_both"
    gene_source: ClassVar[EmbeddingSource] = "pretrained"
    pert_source: ClassVar[EmbeddingSource] = "pretrained"


for _cls in (
    ScGPTGeneLinearPredictor,
    ScGPTPertLinearPredictor,
    ScGPTBothLinearPredictor,
):
    register_predictor(_cls)
