"""Tests for bootstrap uncertainty estimates."""

import numpy as np
import pytest

from sc_fm_bench.metrics import (
    bootstrap_ci,
    count_finite_strata,
    gene_bootstrap_mean,
    paired_bootstrap,
    seed_range,
    statistics,
    stratified_bootstrap_mean,
)


def test_bootstrap_ci_is_reproducible() -> None:
    """A fixed seed produces stable confidence interval endpoints."""
    values = np.array([1.0, 2.0, 3.0])
    assert bootstrap_ci(values, n_resamples=100) == bootstrap_ci(
        values, n_resamples=100
    )
    low, high = bootstrap_ci(values, n_resamples=100)
    assert 1.0 <= low <= high <= 3.0


def test_bootstrap_ci_invalid_inputs() -> None:
    """Invalid settings raise explicit errors."""
    with pytest.raises(ValueError, match="at least two values"):
        bootstrap_ci(np.array([1.0]))
    with pytest.raises(ValueError, match="between zero and one"):
        bootstrap_ci(np.array([1.0, 2.0]), confidence=1.0)


def test_stratified_bootstrap_estimate_and_coverage() -> None:
    """Estimate is the mean of stratum means; the interval covers it sensibly."""
    rng = np.random.default_rng(1)
    strata = [rng.normal(0.5, 0.1, 100), rng.normal(0.7, 0.1, 50)]
    estimate, low, high = stratified_bootstrap_mean(strata, n_resamples=2_000)
    assert estimate == pytest.approx((strata[0].mean() + strata[1].mean()) / 2)
    assert low < estimate < high
    # Standard error of the mean of two stratum means.
    se = 0.5 * np.sqrt(0.1**2 / 100 + 0.1**2 / 50)
    assert high - low == pytest.approx(2 * 1.96 * se, rel=0.15)


def test_stratified_bootstrap_resamples_within_strata() -> None:
    """Constant strata give a zero-width interval even when they differ.

    An unstratified bootstrap would mix the two levels and give a wide
    interval; a stratified one keeps each stratum's mean fixed.
    """
    strata = [np.zeros(20), np.ones(5)]
    estimate, low, high = stratified_bootstrap_mean(strata, n_resamples=500)
    assert (estimate, low, high) == (0.5, 0.5, 0.5)


def test_stratified_bootstrap_determinism_nan_and_errors() -> None:
    """Fixed seed is deterministic; NaN and empty strata are dropped."""
    strata = [np.array([0.1, 0.4, np.nan, 0.9]), np.array([]), np.array([0.3, 0.2])]
    first = stratified_bootstrap_mean(strata, n_resamples=300, seed=7)
    assert first == stratified_bootstrap_mean(strata, n_resamples=300, seed=7)
    assert first != stratified_bootstrap_mean(strata, n_resamples=300, seed=8)
    assert first[0] == pytest.approx((np.mean([0.1, 0.4, 0.9]) + 0.25) / 2)
    assert all(np.isnan(stratified_bootstrap_mean([np.array([np.nan])])))
    with pytest.raises(ValueError, match="between zero and one"):
        stratified_bootstrap_mean(strata, confidence=0.0)
    with pytest.raises(ValueError, match="positive"):
        stratified_bootstrap_mean(strata, n_resamples=0)


def test_paired_bootstrap_recovers_known_difference() -> None:
    """A known shift of +0.1 is recovered; pairing removes shared noise."""
    rng = np.random.default_rng(3)
    base = [rng.normal(0.5, 0.3, 80) for _ in range(3)]
    noise = [rng.normal(0.0, 0.01, 80) for _ in range(3)]
    a = [values + 0.1 + eps for values, eps in zip(base, noise, strict=True)]
    result = paired_bootstrap(a, base, n_resamples=2_000)
    assert result.mean_diff == pytest.approx(0.1, abs=0.005)
    assert result.ci_low < 0.1 < result.ci_high
    assert result.ci_high - result.ci_low < 0.01
    assert result.mean_diff == pytest.approx(result.mean_a - result.mean_b)
    assert (result.n_pairs, result.n_strata) == (240, 3)
    assert result.wins_a == 240 and result.wins_b == 0 and result.ties == 0


def test_paired_bootstrap_direction_ties_and_nan() -> None:
    """Lower-is-better flips wins; ties and NaN pairs are handled."""
    a = [np.array([1.0, 2.0, 3.0, np.nan]), np.array([5.0])]
    b = [np.array([2.0, 2.0, 1.0, 4.0]), np.array([4.0])]
    higher = paired_bootstrap(a, b, n_resamples=200)
    assert (higher.wins_a, higher.wins_b, higher.ties) == (2, 1, 1)
    assert higher.n_pairs == 4
    lower = paired_bootstrap(a, b, higher_is_better=False, n_resamples=200)
    assert (lower.wins_a, lower.wins_b, lower.ties) == (1, 2, 1)
    assert lower.mean_diff == higher.mean_diff
    with pytest.raises(ValueError, match="same number"):
        paired_bootstrap(a, b[:1])
    with pytest.raises(ValueError, match="equal lengths"):
        paired_bootstrap([np.zeros(2)], [np.zeros(3)])
    empty = paired_bootstrap([np.array([np.nan])], [np.array([1.0])])
    assert empty.n_pairs == 0 and np.isnan(empty.mean_diff)


def test_seed_range() -> None:
    """Min-max over finite per-seed values."""
    assert seed_range([0.3, np.nan, 0.1, 0.2]) == (0.1, 0.3)
    assert all(np.isnan(seed_range([np.nan])))


def test_empty_strata_are_counted_and_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stratum without finite values is dropped with a warning."""
    messages: list[str] = []
    monkeypatch.setattr(
        statistics.logger, "warning", lambda msg, *args: messages.append(msg % args)
    )
    strata = [np.array([1.0, 3.0]), np.array([np.nan]), np.array([])]
    assert count_finite_strata(strata) == 1
    estimate, _, _ = stratified_bootstrap_mean(strata, n_resamples=10)
    assert estimate == pytest.approx(2.0)
    assert any("2 of 3 strata have no finite value" in m for m in messages)


def test_paired_bootstrap_reports_stratum_differences() -> None:
    """Per-stratum mean differences are returned in input order."""
    result = paired_bootstrap(
        [np.array([1.0, 2.0]), np.array([0.0, 4.0])],
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        n_resamples=20,
    )
    assert result.stratum_diffs == pytest.approx((1.5, 1.0))


def test_gene_bootstrap_mean() -> None:
    """Gene resampling keeps the estimate and widens intervals for shared genes."""
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(12)]
    effect = {gene: rng.normal() for gene in genes}
    pairs = [(a, b) for i, a in enumerate(genes) for b in genes[i + 1 :]]
    values = np.array([effect[a] + effect[b] for a, b in pairs])
    members = [list(pair) for pair in pairs]
    estimate, low, high = gene_bootstrap_mean([values], [members], n_resamples=500)
    assert estimate == pytest.approx(values.mean())
    assert low < estimate < high
    _, p_low, p_high = stratified_bootstrap_mean([values], n_resamples=500)
    assert high - low > p_high - p_low
    again = gene_bootstrap_mean([values], [members], n_resamples=500)
    assert again == (estimate, low, high)
    single = gene_bootstrap_mean(
        [np.array([1.0, np.nan]), np.array([2.0])],
        [[["a"], ["b"]], [["c"]]],
        n_resamples=50,
    )
    assert single[0] == pytest.approx(1.5)
    assert all(np.isnan(gene_bootstrap_mean([np.array([np.nan])], [[["a"]]])))
    with pytest.raises(ValueError, match="same number of strata"):
        gene_bootstrap_mean([values], [])
    with pytest.raises(ValueError, match="list of target genes"):
        gene_bootstrap_mean([values], [members[:2]])
    with pytest.raises(ValueError, match="positive"):
        gene_bootstrap_mean([values], [members], n_resamples=0)
