"""Compare ``linear`` with ``train_mean`` on Norman 2019 unseen singles.

Read-only check behind the audit in :mod:`sc_fm_bench.models.predictors`. It
loads the prepared split cache through :func:`sc_fm_bench.runner.prepare`
(never writes it) and prints Pearson delta on unseen single perturbations:
on all genes (as the runner) and on the 1000 genes most expressed in control
(as ``single_perturbation_analysis.Rmd`` in the reference), for the paper's
defaults and two diagnostic variants, plus the perturbations with the largest
linear-minus-mean difference.

Usage::

    UV_NO_CONFIG=1 uv run python scripts/check_linear_norman.py \
        [--config configs/norman2019-baselines.yaml] [--split-seed 1] \
        [--no-gears-compat]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sc_fm_bench.configs.schema import BenchmarkConfig, load_config
from sc_fm_bench.metrics.perturbation import per_perturbation_metrics
from sc_fm_bench.models.predictors import (
    LinearPredictor,
    PerturbationPredictor,
    TrainMeanPredictor,
)
from sc_fm_bench.runner import PreparedData, prepare

DEFAULT_CONFIG = Path("configs/norman2019-baselines.yaml")
UNSEEN_SINGLE = "unseen_single"
TOP_EXPRESSED = 1000
N_WORST = 5


def _pearson_delta(
    prepared: PreparedData, pred: pd.DataFrame, labels: list[str], genes: list[str]
) -> pd.Series:
    truth = prepared.test_truth.loc[labels, genes]
    metrics = per_perturbation_metrics(
        pred.loc[labels, genes], truth, prepared.control_mean[genes]
    )
    return metrics["pearson_delta"]


def _variants(
    prepared: PreparedData, train_only: pd.DataFrame
) -> dict[str, tuple[PerturbationPredictor, pd.DataFrame]]:
    full = prepared.train_means
    return {
        "train_mean": (TrainMeanPredictor(), full),
        "linear (paper defaults)": (LinearPredictor(on_missing_gene="control"), full),
        "train_mean, fit on train only": (TrainMeanPredictor(), train_only),
        "linear, fit on train only": (
            LinearPredictor(on_missing_gene="control"),
            train_only,
        ),
        "linear, ridge_penalty=100": (
            LinearPredictor(ridge_penalty=100.0, on_missing_gene="control"),
            full,
        ),
    }


def _load(config: BenchmarkConfig, split_seed: int) -> PreparedData:
    return prepare(config, split_seed=split_seed, use_cache=True, write_cache=False)


def main() -> None:
    """Print the comparison for one prepared split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--no-gears-compat", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.no_gears_compat:
        split = config.split.model_copy(update={"gears_compat": False})
        config = config.model_copy(update={"split": split})
    prepared = _load(config, args.split_seed)
    singles = [
        label
        for label in prepared.test_labels
        if prepared.split.test_subgroup[label] == UNSEEN_SINGLE
    ]
    genes = prepared.genes
    top = prepared.control_mean.sort_values(ascending=False).index[:TOP_EXPRESSED]
    train_only = prepared.train_means.loc[
        [label for label in prepared.train_means.index if label in prepared.split.train]
    ]
    print(
        f"{config.dataset} split_seed={args.split_seed} "
        f"gears_compat={config.split.gears_compat}: {len(singles)} unseen singles, "
        f"{len(prepared.train_means)} fit conditions ({len(train_only)} train-only)"
    )
    print(f"{'model':34s} {'mean':>7s} {'median':>7s} {'top1000':>8s}")
    scores: dict[str, pd.Series] = {}
    for name, (model, train) in _variants(prepared, train_only).items():
        pred = model.fit(train, prepared.control_mean).predict(singles)
        scores[name] = _pearson_delta(prepared, pred, singles, genes)
        top_score = _pearson_delta(prepared, pred, singles, list(top)).mean()
        print(
            f"{name:34s} {scores[name].mean():7.3f} {scores[name].median():7.3f} "
            f"{top_score:8.3f}"
        )
    linear = LinearPredictor(on_missing_gene="control").fit(
        prepared.train_means, prepared.control_mean
    )
    assert linear._gene_embedding is not None
    norms = pd.Series(np.linalg.norm(linear._gene_embedding, axis=1), index=genes)
    rank = prepared.control_mean.rank(ascending=False)
    table = pd.DataFrame(
        {
            "linear": scores["linear (paper defaults)"],
            "train_mean": scores["train_mean"],
        }
    )
    table["diff"] = table["linear"] - table["train_mean"]
    table["embedding_norm"] = norms.reindex(table.index)
    table["control_expr_rank"] = rank.reindex(table.index)
    print(f"\nmedian embedding norm over genes: {norms.median():.2f}")
    print(f"worst {N_WORST} unseen singles (linear - train_mean):")
    print(table.sort_values("diff").head(N_WORST).round(3).to_string())


if __name__ == "__main__":
    main()
