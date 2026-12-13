"""Perturbation-effect predictors operating on pseudobulk expression profiles.

Data convention (shared with the data-loading layer):

* Expression is ``log1p(normalize_total(target_sum=1e4))``.
* Perturbation labels: control is ``"control"``; a single perturbation is the
  target gene symbol (``"A"``); a combination is ``"A+B"`` with the gene symbols
  sorted alphabetically.
* ``train_means`` is a :class:`pandas.DataFrame` whose index holds perturbation
  labels and whose columns hold gene names; values are the mean log-normalised
  expression of the cells carrying that perturbation (pseudobulk).
* ``control_mean`` is a :class:`pandas.Series` indexed by gene name holding the
  mean log-normalised expression of the control cells.

Every predictor returns, for each requested perturbation, a predicted mean
log-normalised expression profile over the training genes.

Audit of :class:`LinearPredictor` against the R reference (Dec 2026)
--------------------------------------------------------------------
Reference: github.com/const-ae/linear_perturbation_prediction-Paper (paths
below are relative to that repository).

Question: on Norman 2019 (GEARS simulation split, seed 1, fit on train+val,
5000 HVG, Pearson delta on all genes) ``linear`` scored 0.456 on unseen
singles versus 0.576 for ``train_mean``. Is this a porting bug?

Conclusion: no deviation in the port; the gap is a property of the reference
model on Norman and is driven by a handful of perturbations.

* Centring and baseline: the reference subtracts the control mean
  (``benchmark/src/run_linear_pretrained_model.R:84,88``), centres ``Y`` per
  gene by ``b = rowMeans(Y)`` including the zero ``ctrl`` column
  (``:33-39,64-66,134-136``) and predicts ``G K p + b + baseline`` (``:160``).
  Same here.
* Gene embedding ``G``: ``prcomp_irlba`` of the genes x training-conditions
  pseudobulk ``X`` (``:96``), so every training condition, combinations and
  ``ctrl`` included, enters the PCA; ``prcomp`` centres conditions, not genes.
  Same here (exact SVD instead of ``irlba``; signs cancel in ``G K P``).
* Perturbation embedding ``P``: the transpose of the same PCA scores, indexed
  by target gene (``:115-118``); only conditions whose label matches a gene
  enter the ridge fit (``:137-149``), so combinations are dropped there.
  Same here.
* Ridge: ``K = (G'G + lambda I)^-1 G' Y P' (P P' + lambda I)^-1`` (``:45``),
  ``pca_dim = 10``, ``ridge_penalty = 0.1`` (``:8-9``). Same here.
* Normalisation: pseudobulks are ``rowMeans2`` of GEARS' log-normalised ``X``
  (``glmGamPoi::pseudobulk``, ``:87``); this package uses the mean of
  ``log1p(normalize_total(1e4))`` cells. No extra pseudocount in either.

How the paper evaluates singles: Norman is *not* in the single-perturbation
benchmark. It runs Adamson, Replogle K562 and RPE1 with GEARS simulation
splits, seeds 1-2 (``benchmark/submission/run_perturbation_benchmark.R:8,100``,
``benchmark/src/prepare_perturbation_data.py:116-120``) and fits on ``train``
only (``run_linear_pretrained_model.R:91``). Norman (``norman_from_scfoundation``)
is used only for double perturbations, where the linear model is not run
(``run_perturbation_benchmark.R:56-75,92``). Pearson delta is
``cor(pred - ctrl, obs - ctrl)`` on the 1000 genes most expressed in control,
for test and val perturbations
(``notebooks/single_perturbation_analysis.Rmd:137-143,183-190,244``). The
published means (``source_data/single_perturbation_prediction.xlsx``, Panel A)
put LM and Mean within 0.03 of each other: Adamson 0.717 vs 0.724, K562 0.436
vs 0.408, RPE1 0.680 vs 0.678. LM does not consistently beat Mean.

Why Norman is worse (``scripts/check_linear_norman.py``): ``prcomp`` does not
centre genes, so the first PC tracks expression level and genes highly
expressed in control get embeddings 10-20x the median norm. Unseen CRISPRa
targets among them (CKS1B, SET and NCL rank 78, 37 and 43 in control
expression) are extrapolated far along ``G K p`` with the wrong sign (Pearson
delta -0.50, -0.41, -0.30 vs 0.66, 0.49, 0.34 for ``train_mean``). They account
for the mean gap; the per-perturbation median difference is -0.02, which is the
paper's range. The 0.456 / 0.576 numbers come from the pre-``gears_compat``
split (27 unseen singles). On the GEARS-compatible split (``gears_compat:
true``, seed 1, 26 unseen singles, only CKS1B affected) the means are 0.569 vs
0.597. Scoring
on the top 1000 expressed genes or fitting on ``train`` only changes these by
less than 0.02. ``ridge_penalty=100`` closes the gap on both splits (0.582 vs
0.576 and 0.611 vs 0.597), but the paper's defaults are kept for fidelity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Self

import numpy as np
import pandas as pd

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

CONTROL_LABEL = "control"
COMBO_SEPARATOR = "+"


def parse_perturbation(
    label: str, control_label: str = CONTROL_LABEL
) -> tuple[str, ...]:
    """Split a perturbation label into its target genes.

    Parameters
    ----------
    label : str
        Perturbation label (``"control"``, ``"A"`` or ``"A+B"``).
    control_label : str, default="control"
        Label used for unperturbed control cells.

    Returns
    -------
    tuple of str
        Target genes; empty for the control label.

    Raises
    ------
    ValueError
        If the label is empty or contains an empty gene symbol.
    """
    if label == control_label:
        return ()
    genes = tuple(label.split(COMBO_SEPARATOR))
    if not label or any(not gene for gene in genes):
        raise ValueError(f"Malformed perturbation label: {label!r}.")
    return genes


def _validate_fit_inputs(
    train_means: pd.DataFrame,
    control_mean: pd.Series,
    control_label: str = CONTROL_LABEL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Check alignment of pseudobulk inputs and return cleaned copies.

    Parameters
    ----------
    train_means : pandas.DataFrame
        Training pseudobulk table (perturbations x genes).
    control_mean : pandas.Series
        Control mean expression indexed by gene.
    control_label : str, default="control"
        Label used for control cells.

    Returns
    -------
    tuple of (pandas.DataFrame, pandas.Series)
        Float training means without any control row, and the control mean
        re-ordered to the training columns.

    Raises
    ------
    ValueError
        On empty inputs, duplicated labels or genes, non-finite values or gene
        sets that differ between ``train_means`` and ``control_mean``.
    """
    if not isinstance(train_means, pd.DataFrame):
        raise ValueError("train_means must be a pandas DataFrame.")
    if not isinstance(control_mean, pd.Series):
        raise ValueError("control_mean must be a pandas Series indexed by gene.")
    if control_mean.empty:
        raise ValueError("control_mean is empty: the control profile is missing.")
    if train_means.index.has_duplicates:
        raise ValueError("train_means has duplicated perturbation labels.")
    if train_means.columns.has_duplicates:
        raise ValueError("train_means has duplicated gene columns.")
    if control_mean.index.has_duplicates:
        raise ValueError("control_mean has duplicated genes.")
    genes = train_means.columns
    missing = genes.difference(control_mean.index)
    extra = control_mean.index.difference(genes)
    if len(missing) or len(extra):
        raise ValueError(
            "Gene mismatch between train_means and control_mean: "
            f"{len(missing)} genes missing from control_mean, "
            f"{len(extra)} genes missing from train_means."
        )
    control = control_mean.reindex(genes).astype(float)
    if not np.all(np.isfinite(control.to_numpy())):
        raise ValueError("control_mean contains non-finite values.")
    if control_label in train_means.index:
        logger.debug("Dropping the %r row from train_means.", control_label)
    perturbed = train_means.drop(index=[control_label], errors="ignore").astype(float)
    if perturbed.empty:
        raise ValueError("train_means contains no perturbed training profiles.")
    if not np.all(np.isfinite(perturbed.to_numpy())):
        raise ValueError("train_means contains non-finite values.")
    return perturbed, control


class PerturbationPredictor(ABC):
    """Abstract predictor of mean post-perturbation expression profiles.

    ``cell_level`` is ``False`` for predictors that only output means; their
    cells for cell-eval are synthesised (:func:`sc_fm_bench.models.synthesize_cells`),
    so cell-eval metrics derived from the predicted cells' DE are not
    comparable with models that generate cells.
    """

    name: ClassVar[str]
    cell_level: ClassVar[bool] = False

    def __init__(self) -> None:
        """Initialise an unfitted predictor."""
        self._genes: pd.Index | None = None
        self._control: np.ndarray | None = None

    @abstractmethod
    def fit(self, train_means: pd.DataFrame, control_mean: pd.Series) -> Self:
        """Fit the predictor on training pseudobulk profiles.

        Parameters
        ----------
        train_means : pandas.DataFrame
            Training pseudobulk table (perturbations x genes). A ``"control"``
            row, if present, is ignored in favour of ``control_mean``.
        control_mean : pandas.Series
            Control mean expression indexed by the same genes.

        Returns
        -------
        Self
            The fitted predictor.
        """

    @abstractmethod
    def predict(self, perturbations: Sequence[str]) -> pd.DataFrame:
        """Predict mean expression for the requested perturbations.

        Parameters
        ----------
        perturbations : Sequence of str
            Perturbation labels to predict.

        Returns
        -------
        pandas.DataFrame
            Index = ``perturbations`` (same order), columns = training genes,
            values = predicted mean log-normalised expression.
        """

    def _store_control(self, control: pd.Series) -> None:
        """Remember the gene order and control profile seen during fit."""
        self._genes = pd.Index(control.index)
        self._control = control.to_numpy(dtype=float)

    def _fitted_control(self) -> tuple[pd.Index, np.ndarray]:
        """Return the fitted gene index and control profile.

        Raises
        ------
        RuntimeError
            If the predictor has not been fitted.
        """
        if self._genes is None or self._control is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted before predict.")
        return self._genes, self._control

    def _frame(self, values: np.ndarray, perturbations: Sequence[str]) -> pd.DataFrame:
        """Wrap a prediction matrix in a labelled DataFrame."""
        genes, _ = self._fitted_control()
        return pd.DataFrame(
            values.reshape(len(perturbations), len(genes)),
            index=pd.Index(list(perturbations), name="perturbation"),
            columns=genes,
        )


class NoChangePredictor(PerturbationPredictor):
    """Predict the control mean for every perturbation (no-change baseline)."""

    name: ClassVar[str] = "no_change"

    def fit(self, train_means: pd.DataFrame, control_mean: pd.Series) -> Self:
        """Store the control profile; training perturbations are not used."""
        _, control = _validate_fit_inputs(train_means, control_mean)
        self._store_control(control)
        return self

    def predict(self, perturbations: Sequence[str]) -> pd.DataFrame:
        """Return the control profile for every requested perturbation."""
        _, control = self._fitted_control()
        return self._frame(np.tile(control, (len(perturbations), 1)), perturbations)


class TrainMeanPredictor(PerturbationPredictor):
    """Predict the mean of the training pseudobulk profiles.

    Port of ``run_mean_prediction.R`` (Ahlmann-Eltze, Huber & Anders, Nat Methods
    2025, ``benchmark/src/run_mean_prediction.R``). The R script appends
    ``"ctrl"`` to the training set (lines 29-31) and predicts
    ``rowMeans2`` of all training pseudobulks (line 54), so the control profile
    is one of the averaged columns. This is equivalent to
    ``control_mean + mean(training deltas)`` with the control contributing a zero
    delta. ``include_control=False`` drops the control column (mean over
    perturbed training profiles only).
    """

    name: ClassVar[str] = "train_mean"

    def __init__(self, include_control: bool = True) -> None:
        """Configure the baseline.

        Parameters
        ----------
        include_control : bool, default=True
            Average the control profile together with the training
            perturbations, as in the reference R script.
        """
        super().__init__()
        self.include_control = include_control
        self._mean: np.ndarray | None = None

    def fit(self, train_means: pd.DataFrame, control_mean: pd.Series) -> Self:
        """Average the training pseudobulk profiles."""
        perturbed, control = _validate_fit_inputs(train_means, control_mean)
        self._store_control(control)
        profiles = perturbed.to_numpy()
        if self.include_control:
            profiles = np.vstack([profiles, control.to_numpy()])
        self._mean = profiles.mean(axis=0)
        return self

    def predict(self, perturbations: Sequence[str]) -> pd.DataFrame:
        """Return the training mean profile for every requested perturbation."""
        self._fitted_control()
        assert self._mean is not None
        return self._frame(np.tile(self._mean, (len(perturbations), 1)), perturbations)


class AdditivePredictor(PerturbationPredictor):
    """Sum the observed single-perturbation effects of the targeted genes.

    Port of ``run_additive_model.py`` (Ahlmann-Eltze, Huber & Anders, Nat Methods
    2025): ``pred = baseline + sum_c (single_lookup[c] - baseline)`` (lines
    49-53), where ``baseline`` is the control mean and ``single_lookup`` maps a
    gene to the mean profile of its single perturbation.

    Deviations from the reference:

    * The single-perturbation lookup only contains *training* singles (the
      reference builds it from every single in the dataset, lines 71-78).
      Combinations in the training set are not used.
    * A constituent gene without a training single contributes a zero delta
      (the reference would raise ``KeyError``). Consequently an unseen single
      perturbation is predicted as the control mean. Each such fallback is
      logged as a warning.
    """

    name: ClassVar[str] = "additive"

    def __init__(self) -> None:
        """Initialise an unfitted additive model."""
        super().__init__()
        self._single_deltas: dict[str, np.ndarray] = {}

    def fit(self, train_means: pd.DataFrame, control_mean: pd.Series) -> Self:
        """Store the deltas of the training single perturbations."""
        perturbed, control = _validate_fit_inputs(train_means, control_mean)
        self._store_control(control)
        baseline = control.to_numpy()
        self._single_deltas = {
            str(label): perturbed.loc[label].to_numpy() - baseline
            for label in perturbed.index
            if len(parse_perturbation(str(label))) == 1
        }
        if not self._single_deltas:
            logger.warning("No single perturbations in train_means; additive=control.")
        return self

    def predict(self, perturbations: Sequence[str]) -> pd.DataFrame:
        """Predict ``control + sum of training single deltas``."""
        genes, control = self._fitted_control()
        values = np.tile(control, (len(perturbations), 1))
        unseen: set[str] = set()
        for row, label in enumerate(perturbations):
            for gene in parse_perturbation(label):
                delta = self._single_deltas.get(gene)
                if delta is None:
                    unseen.add(gene)
                else:
                    values[row] += delta
        if unseen:
            logger.warning(
                "Additive model: %d target genes have no training single "
                "perturbation; using a zero delta for them.",
                len(unseen),
            )
        return self._frame(values, perturbations)


class AdditiveFallbackPredictor(AdditivePredictor):
    """Additive model that is defined for every perturbation.

    As :class:`AdditivePredictor`, but a constituent gene without a single
    perturbation in the fit set contributes the mean training delta (the
    :class:`TrainMeanPredictor` delta, control profile included) instead of
    zero. An unseen single is therefore predicted exactly as ``train_mean``,
    a pair with one seen gene as ``control + delta_seen + delta_mean`` and a
    pair with no seen gene as ``control + 2 delta_mean``. Not a published
    model: added so that an additive prediction exists on the full test set
    (the plain additive model predicts no change, an undefined Pearson delta,
    for unseen singles).
    """

    name: ClassVar[str] = "additive_fallback"

    def __init__(self) -> None:
        """Initialise an unfitted model."""
        super().__init__()
        self._fallback: np.ndarray | None = None

    def fit(self, train_means: pd.DataFrame, control_mean: pd.Series) -> Self:
        """Store the training single deltas and the mean training delta."""
        super().fit(train_means, control_mean)
        perturbed, control = _validate_fit_inputs(train_means, control_mean)
        # Same profile as TrainMeanPredictor(include_control=True).
        profiles = np.vstack([perturbed.to_numpy(), control.to_numpy()])
        self._fallback = profiles.mean(axis=0) - control.to_numpy()
        return self

    def predict(self, perturbations: Sequence[str]) -> pd.DataFrame:
        """Predict ``control + sum of single deltas (mean delta if unseen)``."""
        _, control = self._fitted_control()
        assert self._fallback is not None
        values = np.tile(control, (len(perturbations), 1))
        n_fallback = 0
        for row, label in enumerate(perturbations):
            for gene in parse_perturbation(label):
                delta = self._single_deltas.get(gene)
                if delta is None:
                    n_fallback += 1
                    delta = self._fallback
                values[row] += delta
        if n_fallback:
            logger.info(
                "Additive fallback: %d target genes without a training single "
                "use the mean training delta.",
                n_fallback,
            )
        return self._frame(values, perturbations)


class LinearPredictor(PerturbationPredictor):
    """Bilinear ridge model with PCA gene and perturbation embeddings.

    Port of ``run_linear_pretrained_model.R`` with
    ``--gene_embedding training_data --pert_embedding training_data`` (Ahlmann-
    Eltze, Huber & Anders, Nat Methods 2025). The model is
    ``Y ~ G K P + b`` where

    * ``Y`` (genes x training perturbations) is the training pseudobulk minus
      the control mean (line 88), centred per gene by ``b = rowMeans(Y)``
      (``solve_y_axb``, lines 38-39);
    * ``G`` (genes x ``n_components``) holds the PCA scores of the genes in the
      training pseudobulk matrix, i.e. ``prcomp_irlba`` on the genes x
      conditions matrix with each condition centred across genes (line 96);
    * ``P`` (``n_components`` x perturbations) is the transpose of the same PCA
      scores: the embedding of perturbation ``A`` is the row of ``G`` for gene
      ``A`` (lines 115-118); the control embedding is the zero vector (lines
      134-136);
    * ``K = (G'G + lambda I)^-1 G' Y P' (P P' + lambda I)^-1`` (line 45).

    The prediction is ``G K p + b + control_mean`` (line 160). As in the
    reference, the control condition is part of the training data (lines 64-66),
    the PCA uses every training condition (including combinations), and only
    training conditions whose label matches a gene (singles) plus the control
    enter the ridge fit (lines 137-149).

    Defaults: ``n_components=10`` (``--pca_dim``, line 8) and
    ``ridge_penalty=0.1`` (``--ridge_penalty``, line 9), used for both ridge
    terms (line 151).

    Deviations from the reference:

    * Exact SVD (:func:`numpy.linalg.svd`) instead of the randomised truncated
      ``irlba`` SVD; the R script also computes the PCA twice, here it is
      computed once and shared by ``G`` and ``P``. ``n_components`` is clipped
      to ``min(n_genes, n_conditions)`` with a warning.
    * Combinations ``A+B`` yield ``NA`` in the reference (no embedding column
      matches the label). With ``combo_strategy="sum_embeddings"`` (default)
      the perturbation embedding of a combination is the sum of its
      constituents' embeddings, ``p_{A+B} = p_A + p_B``, so the predicted
      change is ``G K (p_A + p_B) + b``; ``combo_strategy="nan"`` reproduces the
      reference ``NA``.
    * Perturbations whose target gene is not in the gene set have no embedding
      (``NA`` in the reference). ``on_missing_gene="raise"`` (default) raises a
      :class:`ValueError`; ``on_missing_gene="control"`` uses the control
      (zero) embedding for that gene and logs a warning.
    """

    name: ClassVar[str] = "linear"

    def __init__(
        self,
        n_components: int = 10,
        ridge_penalty: float = 0.1,
        combo_strategy: Literal["sum_embeddings", "nan"] = "sum_embeddings",
        on_missing_gene: Literal["raise", "control"] = "raise",
    ) -> None:
        """Configure the linear model.

        Parameters
        ----------
        n_components : int, default=10
            Number of principal components (``--pca_dim`` in the R source).
        ridge_penalty : float, default=0.1
            Ridge penalty applied to both sides of the bilinear fit.
        combo_strategy : {"sum_embeddings", "nan"}, default="sum_embeddings"
            How to embed combinations (see class docstring).
        on_missing_gene : {"raise", "control"}, default="raise"
            Behaviour when a target gene is not among the training genes.

        Raises
        ------
        ValueError
            On invalid hyperparameters.
        """
        super().__init__()
        if n_components < 1:
            raise ValueError("n_components must be positive.")
        if ridge_penalty < 0:
            raise ValueError("ridge_penalty must be non-negative.")
        if combo_strategy not in ("sum_embeddings", "nan"):
            raise ValueError(f"Unknown combo_strategy: {combo_strategy!r}.")
        if on_missing_gene not in ("raise", "control"):
            raise ValueError(f"Unknown on_missing_gene: {on_missing_gene!r}.")
        self.n_components = n_components
        self.ridge_penalty = ridge_penalty
        self.combo_strategy = combo_strategy
        self.on_missing_gene = on_missing_gene
        self._gene_embedding: np.ndarray | None = None
        self._coefficients: np.ndarray | None = None
        self._center: np.ndarray | None = None
        self._gene_position: dict[str, int] = {}

    def fit(self, train_means: pd.DataFrame, control_mean: pd.Series) -> Self:
        """Fit PCA embeddings and the bilinear ridge coefficients.

        Raises
        ------
        ValueError
            If no training single perturbation targets a gene in the gene set
            (the reference stops with "Too few matches", lines 139-141).
        """
        perturbed, control = _validate_fit_inputs(train_means, control_mean)
        self._store_control(control)
        genes = [str(gene) for gene in control.index]
        self._gene_position = {gene: pos for pos, gene in enumerate(genes)}
        baseline = control.to_numpy()

        # genes x conditions, control included as a training condition.
        expression = np.column_stack([perturbed.to_numpy().T, baseline])
        gene_embedding = self._pca_scores(expression)

        matched = [
            str(label) for label in perturbed.index if str(label) in self._gene_position
        ]
        if not matched:
            raise ValueError(
                "LinearPredictor needs at least one training single perturbation "
                "whose target gene is in the gene set."
            )
        n_skipped = len(perturbed) - len(matched)
        if n_skipped:
            logger.info(
                "Linear model: %d training conditions without a gene embedding "
                "(combinations or off-panel targets) are excluded from the ridge fit.",
                n_skipped,
            )
        change = perturbed.loc[matched].to_numpy().T - baseline[:, None]
        change = np.column_stack([change, np.zeros_like(baseline)])
        pert_embedding = np.column_stack(
            [
                gene_embedding[[self._gene_position[g] for g in matched]].T,
                np.zeros(gene_embedding.shape[1]),
            ]
        )
        self._center = change.mean(axis=1)
        self._coefficients = self._solve_y_axb(
            change - self._center[:, None], gene_embedding, pert_embedding
        )
        self._gene_embedding = gene_embedding
        return self

    def _pca_scores(self, expression: np.ndarray) -> np.ndarray:
        """Return PCA scores of the genes (rows) of a genes x conditions matrix.

        Mirrors ``irlba::prcomp_irlba(x, n)`` with its defaults
        ``center=TRUE, scale.=FALSE``: every column (condition) is centred and
        the scores are ``U S`` of the centred matrix.
        """
        n_components = min(self.n_components, *expression.shape)
        if n_components < self.n_components:
            logger.warning(
                "Linear model: n_components clipped from %d to %d.",
                self.n_components,
                n_components,
            )
        centered = expression - expression.mean(axis=0, keepdims=True)
        left, singular, _ = np.linalg.svd(centered, full_matrices=False)
        scores: np.ndarray = left[:, :n_components] * singular[:n_components]
        return scores

    def _solve_y_axb(
        self, centered: np.ndarray, gene_emb: np.ndarray, pert_emb: np.ndarray
    ) -> np.ndarray:
        """Solve the two-sided ridge problem of ``solve_y_axb`` (R line 45)."""
        dim_a = gene_emb.shape[1]
        dim_b = pert_emb.shape[0]
        left = np.linalg.solve(
            gene_emb.T @ gene_emb + self.ridge_penalty * np.eye(dim_a),
            gene_emb.T @ centered @ pert_emb.T,
        )
        right_gram = pert_emb @ pert_emb.T + self.ridge_penalty * np.eye(dim_b)
        # left @ inv(right_gram) == solve(right_gram.T, left.T).T
        coefficients: np.ndarray = np.linalg.solve(right_gram.T, left.T).T
        coefficients[np.isnan(coefficients)] = 0.0
        return coefficients

    def _embed(self, label: str, gene_emb: np.ndarray) -> np.ndarray | None:
        """Return the perturbation embedding, or ``None`` for an NA prediction."""
        targets = parse_perturbation(label)
        embedding = np.zeros(gene_emb.shape[1])
        if len(targets) > 1 and self.combo_strategy == "nan":
            return None
        for gene in targets:
            position = self._gene_position.get(gene)
            if position is None:
                if self.on_missing_gene == "raise":
                    raise ValueError(
                        f"Target gene {gene!r} of perturbation {label!r} is not in "
                        "the gene set; it has no linear-model embedding. Use "
                        "on_missing_gene='control' to predict a zero embedding."
                    )
                logger.warning(
                    "Linear model: target gene %r absent from the gene set; "
                    "using the control (zero) embedding.",
                    gene,
                )
                continue
            embedding += gene_emb[position]
        return embedding

    def predict(self, perturbations: Sequence[str]) -> pd.DataFrame:
        """Predict ``G K p + b + control_mean`` for each perturbation."""
        _, control = self._fitted_control()
        assert self._gene_embedding is not None
        assert self._coefficients is not None
        assert self._center is not None
        projection = self._gene_embedding @ self._coefficients
        values = np.full((len(perturbations), control.size), np.nan)
        for row, label in enumerate(perturbations):
            embedding = self._embed(label, self._gene_embedding)
            if embedding is not None:
                values[row] = projection @ embedding + self._center + control
        return self._frame(values, perturbations)


_REGISTRY: dict[str, type[PerturbationPredictor]] = {
    cls.name: cls
    for cls in (
        NoChangePredictor,
        TrainMeanPredictor,
        AdditivePredictor,
        AdditiveFallbackPredictor,
        LinearPredictor,
    )
}
PREDICTORS: Mapping[str, type[PerturbationPredictor]] = MappingProxyType(_REGISTRY)


def register_predictor(
    predictor_cls: type[PerturbationPredictor],
) -> type[PerturbationPredictor]:
    """Add a predictor class to :data:`PREDICTORS` under its ``name``.

    Used by predictor modules that build on this one (e.g.
    :mod:`sc_fm_bench.models.embedding_linear`, imported by
    :mod:`sc_fm_bench.models`).

    Parameters
    ----------
    predictor_cls : type of PerturbationPredictor
        Class to register.

    Returns
    -------
    type of PerturbationPredictor
        ``predictor_cls`` unchanged.

    Raises
    ------
    ValueError
        If another class is already registered under the same name.
    """
    existing = _REGISTRY.get(predictor_cls.name)
    if existing is not None and existing is not predictor_cls:
        raise ValueError(f"Predictor name {predictor_cls.name!r} is already taken.")
    _REGISTRY[predictor_cls.name] = predictor_cls
    return predictor_cls


def get_predictor(name: str, **kwargs: Any) -> PerturbationPredictor:
    """Instantiate a registered predictor.

    Parameters
    ----------
    name : str
        Registry key (see :data:`PREDICTORS`).
    **kwargs : Any
        Hyperparameters forwarded to the predictor constructor.

    Returns
    -------
    PerturbationPredictor
        An unfitted predictor.

    Raises
    ------
    ValueError
        If ``name`` is not registered.
    """
    try:
        predictor_cls = PREDICTORS[name]
    except KeyError:
        raise ValueError(
            f"Unknown predictor {name!r}; available: {sorted(PREDICTORS)}."
        ) from None
    return predictor_cls(**kwargs)
