"""Week 2 metrics: residualised-MAGMA-z prediction and fine-mapping recovery.

All uncertainty comes from a chromosome block bootstrap: the 22 autosomes are
resampled with replacement and every statistic is recomputed on the genes (or
loci) of the sampled chromosomes, with multiplicity. Scores are not refitted.
Arms are compared on the same resamples (paired differences).
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

HALDANE = 0.5


def delta_r2(y: np.ndarray, y_resid: np.ndarray, score_resid: np.ndarray) -> float:
    """Out-of-fold incremental R² of an arm over the covariates-only arm A0.

    ``ΔR² = (SSE_A0 − SSE_arm) / SST`` with ``SSE_A0 = Σ ỹ²`` (the
    covariate-residualised z), ``SSE_arm = Σ (ỹ − s̃)²`` and ``SST`` the total
    sum of squares of z. Negative when the arm predicts held-out genes worse
    than the covariates.

    Parameters
    ----------
    y
        MAGMA z.
    y_resid
        In-fold covariate-residualised z (``y − ŷ_A0``).
    score_resid
        Arm prediction minus A0 prediction (``ŷ − ŷ_A0``).

    Returns
    -------
    float
        Incremental R² (NaN when ``y`` is constant or empty).
    """
    sst = float(((y - y.mean()) ** 2).sum()) if y.size else 0.0
    if sst == 0:
        return float("nan")
    gain = float((y_resid**2).sum() - ((y_resid - score_resid) ** 2).sum())
    return gain / sst


def partial_correlation(y_resid: np.ndarray, score_resid: np.ndarray) -> float:
    """Pearson correlation of residualised z with the arm's residual score.

    Parameters
    ----------
    y_resid
        Covariate-residualised z.
    score_resid
        Arm prediction minus A0 prediction.

    Returns
    -------
    float
        Correlation (NaN if either input is constant).
    """
    if y_resid.size < 3 or np.std(score_resid) == 0 or np.std(y_resid) == 0:
        return float("nan")
    return float(np.corrcoef(y_resid, score_resid)[0, 1])


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve, step-wise).

    Parameters
    ----------
    labels
        Binary labels.
    scores
        Scores; higher means more likely positive. Ties are broken by input
        order after a stable sort.

    Returns
    -------
    float
        Average precision (NaN when there is no positive).
    """
    labels = np.asarray(labels, dtype=float)
    n_pos = labels.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    hits = labels[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / n_pos)


def mh_log_odds_ratio(
    labels: np.ndarray, top: np.ndarray, strata: np.ndarray
) -> tuple[float, float]:
    """Mantel-Haenszel common odds ratio of being positive given top-ranked.

    Parameters
    ----------
    labels
        Binary positive labels.
    top
        Binary "in the top fraction" flags.
    strata
        Stratum (locus) of each gene.

    Returns
    -------
    raw : float
        Uncorrected MH odds ratio (may be 0 or inf).
    log_corrected : float
        ``log((Σ a·d/n + 0.5) / (Σ b·c/n + 0.5))``: the log MH odds ratio with
        a Haldane-type 0.5 added to the pooled numerator and denominator, so
        it is always finite. Used for paired differences and CIs.
    """
    frame = pd.DataFrame(
        {"pos": np.asarray(labels, bool), "top": np.asarray(top, bool), "s": strata}
    )
    frame["a"] = frame["pos"] & frame["top"]
    frame["b"] = frame["pos"] & ~frame["top"]
    frame["c"] = ~frame["pos"] & frame["top"]
    frame["d"] = ~frame["pos"] & ~frame["top"]
    cells = frame.groupby("s")[["a", "b", "c", "d"]].sum()
    n = cells.sum(axis=1).to_numpy(dtype=float)
    num = float((cells["a"] * cells["d"] / n).sum())
    den = float((cells["b"] * cells["c"] / n).sum())
    raw = num / den if den > 0 else (float("inf") if num > 0 else float("nan"))
    return raw, float(np.log((num + HALDANE) / (den + HALDANE)))


def bootstrap_blocks(
    blocks: Sequence[str], n_bootstrap: int, seed: int
) -> list[np.ndarray]:
    """Draw chromosome resamples (block labels with replacement).

    Parameters
    ----------
    blocks
        Distinct block labels (chromosomes).
    n_bootstrap
        Number of resamples.
    seed
        Random seed.

    Returns
    -------
    list of numpy.ndarray
        Each element holds the sampled block labels.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(sorted(blocks, key=str))
    return [
        rng.choice(labels, size=len(labels), replace=True) for _ in range(n_bootstrap)
    ]


def block_indices(block_of_row: np.ndarray) -> dict[object, np.ndarray]:
    """Map each block label to the row indices it contains.

    Parameters
    ----------
    block_of_row
        Block label of each row.

    Returns
    -------
    dict
        Block label -> row indices.
    """
    labels = np.asarray(block_of_row)
    return {label: np.flatnonzero(labels == label) for label in pd.unique(labels)}


def resample_index(
    by_block: dict[object, np.ndarray], sample: np.ndarray
) -> np.ndarray:
    """Return row indices for one block resample (rows repeated per draw).

    Parameters
    ----------
    by_block
        Output of :func:`block_indices`.
    sample
        Sampled block labels.

    Returns
    -------
    numpy.ndarray
        Concatenated row indices.
    """
    parts = [by_block[b] for b in sample if b in by_block]
    return np.concatenate(parts) if parts else np.array([], dtype=int)


def bootstrap_ci(
    statistic: Callable[[np.ndarray], float],
    block_of_row: np.ndarray,
    samples: list[np.ndarray],
    level: float,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI of a statistic under block resampling.

    Parameters
    ----------
    statistic
        Function of a row-index array returning a float.
    block_of_row
        Block label of each row.
    samples
        Output of :func:`bootstrap_blocks`.
    level
        Confidence level.

    Returns
    -------
    tuple of float
        ``(estimate, lower, upper)``; bounds are NaN if every replicate is.
    """
    estimate = statistic(np.arange(len(block_of_row)))
    by_block = block_indices(block_of_row)
    values = np.array([statistic(resample_index(by_block, s)) for s in samples])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return estimate, float("nan"), float("nan")
    alpha = (1 - level) / 2
    lower, upper = np.quantile(values, [alpha, 1 - alpha])
    return estimate, float(lower), float(upper)


def universe_percentile(scores: pd.Series) -> pd.Series:
    """Rank scores within the universe as percentiles in ``(0, 1]``.

    Parameters
    ----------
    scores
        One trait's scores over all universe genes.

    Returns
    -------
    pandas.Series
        Percentile rank (average for ties).
    """
    return scores.rank(pct=True, method="average")
