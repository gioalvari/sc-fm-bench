"""Uncertainty estimates for benchmark results.

Two intervals are provided:

* :func:`stratified_bootstrap_mean`: the headline interval of one model's
  score. The point estimate is the mean of per-split-seed means (the number
  reported in the tables); the interval resamples perturbations with
  replacement *within* each split seed and recomputes the mean of per-seed
  means. It reflects which perturbations happen to be held out, for the
  observed splits.
* :func:`paired_bootstrap`: model A minus model B on the same perturbations,
  with the same stratified bootstrap of the mean difference and win counts.
* :func:`gene_bootstrap_mean`: a sensitivity analysis of the same estimate
  that resamples target genes instead of perturbations, because a pair shares
  each of its genes with other test perturbations (and singles), so
  perturbations are not independent units.

With three split seeds, a bootstrap over the three per-seed means is close to
their min-max range and is not a 95% interval; :func:`seed_range` gives that
range under its own name.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

DEFAULT_N_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_RNG_SEED = 0
# Differences with an absolute value at most this are ties.
TIE_TOLERANCE = 1e-12


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 1_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute a deterministic percentile bootstrap confidence interval.

    Parameters
    ----------
    values
        Independent observations.
    statistic
        Statistic computed on each resample.
    n_resamples
        Number of resamples.
    confidence
        Coverage of the interval.
    seed
        RNG seed.

    Returns
    -------
    tuple[float, float]
        Lower and upper percentile bounds.
    """
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        raise ValueError("Bootstrap confidence intervals need at least two values.")
    _check_confidence(confidence)
    rng = np.random.default_rng(seed)
    samples = np.asarray(
        [
            statistic(rng.choice(values, size=values.size, replace=True))
            for _ in range(n_resamples)
        ]
    )
    alpha = (1 - confidence) / 2
    return (float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha)))


def _check_confidence(confidence: float) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one.")


def _finite_strata(strata: Sequence[ArrayLike]) -> list[np.ndarray]:
    arrays = [np.asarray(values, dtype=float).ravel() for values in strata]
    arrays = [values[np.isfinite(values)] for values in arrays]
    kept = [values for values in arrays if values.size]
    if kept and len(kept) < len(arrays):
        logger.warning(
            "%d of %d strata have no finite value; the estimate is the mean "
            "of the other %d stratum means",
            len(arrays) - len(kept),
            len(arrays),
            len(kept),
        )
    return kept


def count_finite_strata(strata: Sequence[ArrayLike]) -> int:
    """Return the number of strata with at least one finite value.

    Parameters
    ----------
    strata
        Per-stratum values.

    Returns
    -------
    int
        Strata that enter :func:`stratified_bootstrap_mean`.
    """
    return sum(
        bool(np.isfinite(np.asarray(values, dtype=float)).any()) for values in strata
    )


def stratified_bootstrap_mean(
    strata: Sequence[ArrayLike],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_RNG_SEED,
) -> tuple[float, float, float]:
    """Mean of stratum means with a stratified percentile bootstrap interval.

    Each stratum (one split seed) is resampled with replacement to its own
    size, independently of the others; the statistic is the unweighted mean
    of the stratum means. Non-finite values are dropped first; strata left
    empty are ignored with a logged warning (the estimate then averages
    fewer strata; :func:`count_finite_strata` gives their number).

    Parameters
    ----------
    strata
        Per-stratum values (e.g. per-perturbation scores of one split seed).
    n_resamples
        Number of bootstrap resamples.
    confidence
        Coverage of the interval.
    seed
        RNG seed (results are deterministic for a given seed).

    Returns
    -------
    tuple[float, float, float]
        ``(estimate, low, high)``; all NaN when no finite value exists.
    """
    _check_confidence(confidence)
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    arrays = _finite_strata(strata)
    if not arrays:
        return float("nan"), float("nan"), float("nan")
    estimate = float(np.mean([values.mean() for values in arrays]))
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_resamples)
    for values in arrays:
        index = rng.integers(0, values.size, size=(n_resamples, values.size))
        boot += values[index].mean(axis=1)
    boot /= len(arrays)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(boot, [alpha, 1 - alpha])
    return estimate, float(low), float(high)


@dataclass(frozen=True)
class PairedComparison:
    """Paired comparison of two models on shared perturbations.

    Parameters
    ----------
    mean_a
        Mean of per-stratum means of model A on the paired set.
    mean_b
        Same for model B.
    mean_diff
        Mean of per-stratum mean differences ``A - B`` (equals
        ``mean_a - mean_b``).
    ci_low
        Lower bound of the stratified bootstrap interval of ``mean_diff``.
    ci_high
        Upper bound.
    n_pairs
        Number of (stratum, perturbation) pairs where both are defined.
    n_strata
        Number of strata with at least one pair.
    wins_a
        Pairs where A is better (direction set by ``higher_is_better``).
    wins_b
        Pairs where B is better.
    ties
        Pairs with ``|A - B| <=`` :data:`TIE_TOLERANCE`.
    stratum_diffs
        Mean difference ``A - B`` in each stratum with pairs (per split seed),
        in input order.
    """

    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    n_pairs: int
    n_strata: int
    wins_a: int
    wins_b: int
    ties: int
    stratum_diffs: tuple[float, ...] = ()


def paired_bootstrap(
    a_strata: Sequence[ArrayLike],
    b_strata: Sequence[ArrayLike],
    higher_is_better: bool = True,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_RNG_SEED,
) -> PairedComparison:
    """Paired difference ``A - B`` with a stratified bootstrap interval.

    Parameters
    ----------
    a_strata
        Per-stratum scores of model A.
    b_strata
        Per-stratum scores of model B, aligned element by element with
        ``a_strata`` (same perturbations in the same order).
    higher_is_better
        Direction used for win counts (``False`` for errors such as MSE).
    n_resamples
        Number of bootstrap resamples.
    confidence
        Coverage of the interval.
    seed
        RNG seed.

    Returns
    -------
    PairedComparison
        Difference, interval and win counts; only pairs where both values
        are finite are used.
    """
    if len(a_strata) != len(b_strata):
        raise ValueError("a_strata and b_strata need the same number of strata.")
    diffs: list[np.ndarray] = []
    a_kept: list[np.ndarray] = []
    b_kept: list[np.ndarray] = []
    for a_values, b_values in zip(a_strata, b_strata, strict=True):
        a_arr = np.asarray(a_values, dtype=float).ravel()
        b_arr = np.asarray(b_values, dtype=float).ravel()
        if a_arr.shape != b_arr.shape:
            raise ValueError("Paired strata must have equal lengths.")
        both = np.isfinite(a_arr) & np.isfinite(b_arr)
        if both.any():
            a_kept.append(a_arr[both])
            b_kept.append(b_arr[both])
            diffs.append(a_arr[both] - b_arr[both])
    estimate, low, high = stratified_bootstrap_mean(
        diffs, n_resamples=n_resamples, confidence=confidence, seed=seed
    )
    all_diff = np.concatenate(diffs) if diffs else np.array([])
    tie = np.abs(all_diff) <= TIE_TOLERANCE
    better = all_diff > 0 if higher_is_better else all_diff < 0
    nan = float("nan")
    return PairedComparison(
        mean_a=float(np.mean([v.mean() for v in a_kept])) if a_kept else nan,
        mean_b=float(np.mean([v.mean() for v in b_kept])) if b_kept else nan,
        mean_diff=estimate,
        ci_low=low,
        ci_high=high,
        n_pairs=int(all_diff.size),
        n_strata=len(diffs),
        wins_a=int((better & ~tie).sum()),
        wins_b=int((~better & ~tie).sum()),
        ties=int(tie.sum()),
        stratum_diffs=tuple(float(d.mean()) for d in diffs),
    )


def gene_bootstrap_mean(
    strata: Sequence[ArrayLike],
    genes: Sequence[Sequence[Sequence[str]]],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_RNG_SEED,
) -> tuple[float, float, float]:
    """Mean of stratum means with a bootstrap over target genes.

    Each resample draws the target genes (the union over all strata) with
    replacement; a perturbation enters with the product of the multiplicities
    of its genes, so a pair follows both of its genes and drops out when
    either is not drawn. The statistic is the mean over strata of the
    weighted stratum means (strata with zero weight are skipped). The
    product weighting approximates a two-way cluster bootstrap; use it as a
    sensitivity analysis of :func:`stratified_bootstrap_mean`, not as the
    primary interval.

    Parameters
    ----------
    strata
        Per-stratum values (e.g. per-perturbation differences of one split).
    genes
        Per stratum, the target genes of each value (same order).
    n_resamples
        Number of bootstrap resamples.
    confidence
        Coverage of the interval.
    seed
        RNG seed.

    Returns
    -------
    tuple[float, float, float]
        ``(estimate, low, high)``; the estimate equals that of
        :func:`stratified_bootstrap_mean`. All NaN without finite values.
    """
    _check_confidence(confidence)
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    if len(strata) != len(genes):
        raise ValueError("strata and genes need the same number of strata.")
    values: list[np.ndarray] = []
    members: list[list[Sequence[str]]] = []
    for stratum, stratum_genes in zip(strata, genes, strict=True):
        array = np.asarray(stratum, dtype=float).ravel()
        if array.size != len(stratum_genes):
            raise ValueError("Each value needs its list of target genes.")
        keep = np.isfinite(array)
        if keep.any():
            values.append(array[keep])
            members.append([g for g, k in zip(stratum_genes, keep, strict=True) if k])
    if not values:
        return float("nan"), float("nan"), float("nan")
    estimate = float(np.mean([v.mean() for v in values]))
    universe = sorted(
        {gene for stratum in members for item in stratum for gene in item}
    )
    position = {gene: i for i, gene in enumerate(universe)}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(universe), size=(n_resamples, len(universe)))
    counts = np.zeros((n_resamples, len(universe)))
    np.add.at(counts, (np.arange(n_resamples)[:, None], draws), 1.0)
    means = np.full((n_resamples, len(values)), np.nan)
    for j, (stratum_values, stratum_members) in enumerate(
        zip(values, members, strict=True)
    ):
        weights = np.ones((n_resamples, stratum_values.size))
        for k, item in enumerate(stratum_members):
            for gene in item:
                weights[:, k] *= counts[:, position[gene]]
        total = weights.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            means[:, j] = np.where(total > 0, weights @ stratum_values / total, np.nan)
    valid = np.isfinite(means)
    n_valid = valid.sum(axis=1)
    boot = np.where(valid, means, 0.0).sum(axis=1) / np.maximum(n_valid, 1)
    boot = boot[n_valid > 0]
    alpha = (1 - confidence) / 2
    low, high = np.quantile(boot, [alpha, 1 - alpha])
    return estimate, float(low), float(high)


def seed_range(values: ArrayLike) -> tuple[float, float]:
    """Return the min-max range of per-seed values (NaN-safe).

    Parameters
    ----------
    values
        One value per seed.

    Returns
    -------
    tuple[float, float]
        ``(min, max)`` over finite values; NaN when there are none.
    """
    array = np.asarray(values, dtype=float).ravel()
    array = array[np.isfinite(array)]
    if not array.size:
        return float("nan"), float("nan")
    return float(array.min()), float(array.max())
