"""Draw the write-up figures from the result runs cited in ``docs/RESULTS.md``.

The run directories are listed in ``docs/figures/runs.json`` (paths relative
to a results root), so the figures can be rebuilt from the published result
folders (release asset ``sc-fm-bench-results-v<version>.tar.gz``) without
rerunning any model. The result JSONs (and per-perturbation parquet files,
for the fit-set subgroups and the intervals) are read with the same code as
``scfmbench report`` (``--by fit_seen`` for the subgroup figure), so every
plotted value equals the corresponding ``report`` output. Published values
of Ahlmann-Eltze, Huber & Anders (Nat Methods 2025) are not in any result
file; they are copied below from the "Ours vs published" table of
``docs/RESULTS.md`` (recomputed there from the paper's Source Data).

Writes three PNG figures and ``figure_data.csv`` (every plotted number) to
``docs/figures/``. matplotlib is not a dependency of the package; run with::

    UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run --with matplotlib \
        python scripts/make_figures.py --results-root results

or ``make figures RESULTS_ROOT=<dir>``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sc_fm_bench.runner import (
    BY_FIT_SEEN,
    BenchmarkResult,
    add_common_subgroup,
    load_results,
    select_results,
    summarize,
)

DEFAULT_MANIFEST = Path("docs/figures/runs.json")


@dataclass(frozen=True)
class Manifest:
    """Run directories behind the figures (relative to the results root).

    Parameters
    ----------
    gears_protocol
        Headline runs on the GEARS split (baselines and GEARS seeds).
    scgpt_embeddings
        Run with the scGPT-embedding linear models.
    scgpt_predictors
        Predictors taken from ``scgpt_embeddings`` (the baselines come from
        ``gears_protocol``).
    ae_paper_copy
        Ahlmann-Eltze protocol on the paper's data copy.
    ae_scperturb
        Ahlmann-Eltze protocol on the scPerturb copy.
    """

    gears_protocol: tuple[str, ...]
    scgpt_embeddings: str
    scgpt_predictors: tuple[str, ...]
    ae_paper_copy: str
    ae_scperturb: str


def read_manifest(path: Path) -> Manifest:
    """Read the figure run manifest.

    Parameters
    ----------
    path
        JSON file (``docs/figures/runs.json``).

    Returns
    -------
    Manifest
        Run directories.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    figures = payload["figures"]
    return Manifest(
        gears_protocol=tuple(figures["gears_protocol"]),
        scgpt_embeddings=str(figures["scgpt_embeddings"]["run"]),
        scgpt_predictors=tuple(figures["scgpt_embeddings"]["predictors"]),
        ae_paper_copy=str(figures["ae_paper_copy"]),
        ae_scperturb=str(figures["ae_scperturb"]),
    )


# Published values, `test` doubles, mean (SD over 5 seeds): docs/RESULTS.md,
# "Second protocol" > "Ours vs published", first table.
PUBLISHED_TEST_L2: dict[str, tuple[float, float]] = {
    "no_change": (5.828, 0.349),
    "additive": (2.795, 0.137),
    "GEARS": (4.114, 0.803),
    "scGPT": (4.726, 0.283),
}

DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_OUT = Path("docs/figures")
DPI = 150
METRIC = "pearson_delta"
INTERVAL_SPREAD = "95% CI, bootstrap over perturbations stratified by split seed"
AE_METRIC = "ae_l2"
AE_SUBGROUP = "ae_test"
FULL_SET = "all"
# Predictors of the baseline run whose split preparation is timed from scratch.
PREPARED_FRESH = ("no_change", "train_mean", "additive", "additive_fallback", "linear")
SUBGROUPS = (
    "combo_fit_seen0",
    "combo_fit_seen1",
    "combo_fit_seen2",
    "single_fit_seen0",
)
SUBGROUP_LABELS = {
    "combo_fit_seen0": "Pair, no gene\nwith a training single",
    "combo_fit_seen1": "Pair, 1 gene\nwith a training single",
    "combo_fit_seen2": "Pair, both genes\nwith a training single",
    "single_fit_seen0": "Single gene,\nnot in training",
}

# Okabe-Ito colour-blind-safe palette (grey for the reference baseline).
COLOURS = {
    "train_mean": "#999999",
    "additive": "#009E73",
    "additive_fallback": "#000000",
    "linear": "#56B4E9",
    "linear_scgpt_gene": "#CC79A7",
    "linear_scgpt_pert": "#0072B2",
    "linear_scgpt_both": "#E69F00",
    "gears": "#D55E00",
}
LABELS = {
    "train_mean": "train_mean",
    "additive": "additive",
    "additive_fallback": "additive, mean fallback",
    "linear": "linear (PCA embeddings)",
    "linear_scgpt_gene": "linear + scGPT gene emb.",
    "linear_scgpt_pert": "linear + scGPT pert. emb.",
    "linear_scgpt_both": "linear + scGPT both emb.",
    "gears": "GEARS",
}
AE_COLOURS = {
    "published": "#999999",
    "paper_copy": "#0072B2",
    "scperturb": "#E69F00",
}
SECONDS_TICKS = (1e-3, 1e-2, 1e-1, 1.0, 60.0, 3600.0, 86400.0)
SECONDS_LABELS = ("1 ms", "10 ms", "0.1 s", "1 s", "1 min", "1 h", "1 day")


@dataclass
class FigureRow:
    """One plotted value, written to ``figure_data.csv``."""

    figure: str
    predictor: str
    group: str
    metric: str
    value: float
    low: float
    high: float
    spread: str
    n_seeds: int
    source: str


def _load(root: Path, run: str) -> list[BenchmarkResult]:
    directory = root / run
    if not directory.is_dir():
        sys.exit(f"Missing result directory {directory} (see docs/RESULTS.md).")
    return load_results(directory)


def load_gears_protocol(root: Path, manifest: Manifest) -> list[BenchmarkResult]:
    """Load the GEARS-protocol runs plus the scGPT-embedding linear models.

    Only ``linear_scgpt_*`` predictors are taken from the scGPT-embedding run,
    so the baselines come from the run that is cited in the main tables.

    Parameters
    ----------
    root
        Results root directory.
    manifest
        Run directories.

    Returns
    -------
    list[BenchmarkResult]
        Newest result per predictor and seed, with ``all_common`` added.
    """
    loaded = [r for run in manifest.gears_protocol for r in _load(root, run)]
    loaded += [
        r
        for r in _load(root, manifest.scgpt_embeddings)
        if r.predictor in manifest.scgpt_predictors
    ]
    return add_common_subgroup(select_results(loaded))


def cpu_seconds(results: Sequence[BenchmarkResult]) -> pd.DataFrame:
    """Return per-predictor CPU seconds (fit + predict) per seed.

    Parameters
    ----------
    results
        Result artifacts.

    Returns
    -------
    pandas.DataFrame
        Columns ``predictor``, ``mean``, ``min``, ``max``, ``n_seeds``.
    """
    rows = [
        {"predictor": r.predictor, "seconds": r.compute.cpu_hours * 3600.0}
        for r in results
        if r.compute.cpu_hours is not None
    ]
    frame = pd.DataFrame(rows)
    grouped = frame.groupby("predictor")["seconds"]
    return grouped.agg(["mean", "min", "max", "count"]).rename(
        columns={"count": "n_seeds"}
    )


def _style(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3)


def prepare_seconds(results: Sequence[BenchmarkResult]) -> tuple[float, float]:
    """Return the min and max split-preparation CPU seconds of the baselines.

    Parameters
    ----------
    results
        Result artifacts.

    Returns
    -------
    tuple[float, float]
        Range of ``compute.prepare_cpu_seconds`` of the main baseline run (built
        with an empty preparation cache; the scGPT-embedding run reused it).
    """
    values = [
        r.compute.prepare_cpu_seconds
        for r in results
        if r.source == "baseline"
        and r.predictor in PREPARED_FRESH
        and r.compute.prepare_cpu_seconds is not None
    ]
    return float(min(values)), float(max(values))


def figure_accuracy_vs_compute(
    summary: pd.DataFrame,
    compute: pd.DataFrame,
    prepare: tuple[float, float],
) -> tuple[Figure, list[FigureRow]]:
    """Pearson delta on every test perturbation against CPU seconds per seed.

    ``additive`` is left out: it is undefined where no gene of a perturbation
    has a training single; ``additive_fallback`` stands in for it.

    Parameters
    ----------
    summary
        Output of :func:`sc_fm_bench.runner.summarize`.
    compute
        Output of :func:`cpu_seconds`.
    prepare
        Output of :func:`prepare_seconds`.

    Returns
    -------
    tuple[Figure, list[FigureRow]]
        The figure and the plotted values.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    # Label placement: (side, dy) per predictor, to keep labels apart.
    placement = {
        "train_mean": ("below", -0.04),
        "additive_fallback": ("right", 0.0),
        "linear": ("above", 0.024),
        "linear_scgpt_gene": ("right", -0.01),
        "linear_scgpt_pert": ("right", 0.0),
        "linear_scgpt_both": ("right", 0.006),
        "gears": ("left", 0.0),
    }
    rows: list[FigureRow] = []
    for predictor, colour in COLOURS.items():
        if predictor == "additive":
            continue
        acc = summary[
            (summary["predictor"] == predictor)
            & (summary["subgroup"] == FULL_SET)
            & (summary["metric"] == METRIC)
        ].iloc[0]
        cpu = compute.loc[predictor]
        y, low, high = acc["mean"], acc["ci_low"], acc["ci_high"]
        x = cpu["mean"]
        ax.errorbar(
            x,
            y,
            yerr=[[y - low], [high - y]],
            xerr=[[x - cpu["min"]], [cpu["max"] - x]],
            fmt="o",
            color=colour,
            markersize=8,
            elinewidth=1.4,
            capsize=3,
            zorder=3,
        )
        side, dy = placement[predictor]
        factor = {"right": 2.2, "left": 1 / 2.2, "above": 1.0, "below": 1.0}[side]
        ax.text(
            x * factor,
            y + dy,
            "linear (PCA)" if side == "above" else LABELS[predictor],
            ha={"right": "left", "left": "right"}.get(side, "center"),
            va="center",
            fontsize=9,
            color="#222222",
        )
        rows.append(
            FigureRow(
                "a_accuracy_vs_compute",
                predictor,
                FULL_SET,
                METRIC,
                float(y),
                float(low),
                float(high),
                INTERVAL_SPREAD,
                int(acc["n_seeds"]),
                "report",
            )
        )
        rows.append(
            FigureRow(
                "a_accuracy_vs_compute",
                predictor,
                FULL_SET,
                "cpu_seconds_fit_predict",
                float(x),
                float(cpu["min"]),
                float(cpu["max"]),
                "min-max over seeds",
                int(cpu["n_seeds"]),
                "compute.cpu_hours x 3600",
            )
        )
    base_x = compute.loc["additive", "mean"]
    base_max = compute.loc["additive", "max"]
    gears_x = compute.loc["gears", "mean"]
    ax.annotate(
        "",
        xy=(gears_x / 1.8, 0.535),
        xytext=(base_x * 1.8, 0.535),
        arrowprops={"arrowstyle": "<->", "color": "#555555", "lw": 1},
    )
    ax.text(
        np.sqrt(gears_x * base_x),
        0.542,
        f"GEARS: {gears_x / 3600:.1f} CPU h per seed; "
        f"additive: under {base_max:.2f} CPU s",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#444444",
    )
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 1e6)
    ax.set_xticks(SECONDS_TICKS, SECONDS_LABELS)
    ax.minorticks_off()
    ax.set_ylim(0.52, 0.80)
    ax.set_xlabel("CPU time per seed, fit + predict (log scale)")
    ax.set_ylabel("Pearson \u0394 (higher is better)")
    ax.set_title(
        "Norman 2019, GEARS split: accuracy vs compute",
        loc="left",
        fontsize=11,
    )
    ax.grid(axis="y", color="#e5e5e5", lw=0.8, zorder=0)
    _style(ax)
    fig.text(
        0.01,
        0.01,
        "Pearson \u0394 on all 303 test perturbations of 3 split seeds (plain "
        "additive, undefined on 117 of them, is not shown).\nMean of per-seed "
        "means; y bars: 95% CI (perturbation bootstrap within split seeds); "
        "x bars: min-max over seeds.\nLaptop CPU. GEARS: whole runner process, "
        "3 seeds trained in parallel. Baselines: fit + predict only; preparing "
        f"a split\ntakes {prepare[0]:.0f}-{prepare[1]:.0f} CPU s (empty cache), "
        "shared by all baselines. Train set only for every model. scGPT "
        "pretraining and\nembedding export not included. CPU times under 0.1 s "
        "are noisy.",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    return fig, rows


def figure_subgroups(summary: pd.DataFrame) -> tuple[Figure, list[FigureRow]]:
    """Grouped bars of Pearson delta per fit-set subgroup.

    Parameters
    ----------
    summary
        Output of :func:`sc_fm_bench.runner.summarize` with ``by="fit_seen"``.

    Returns
    -------
    tuple[Figure, list[FigureRow]]
        The figure and the plotted values.
    """
    predictors = (
        "train_mean",
        "additive",
        "additive_fallback",
        "linear",
        "linear_scgpt_both",
        "gears",
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    width = 0.135
    centres = np.arange(len(SUBGROUPS))
    rows: list[FigureRow] = []
    counts: dict[str, int] = {}
    for j, predictor in enumerate(predictors):
        offset = (j - (len(predictors) - 1) / 2) * width
        for i, subgroup in enumerate(SUBGROUPS):
            row = summary[
                (summary["predictor"] == predictor)
                & (summary["subgroup"] == subgroup)
                & (summary["metric"] == METRIC)
            ].iloc[0]
            if j == 0:
                counts[subgroup] = int(row["n_total"])
            x = centres[i] + offset
            if not np.isfinite(row["mean"]):
                ax.text(
                    x,
                    0.02,
                    "n/d",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                    color=COLOURS[predictor],
                )
                continue
            y, low, high = row["mean"], row["ci_low"], row["ci_high"]
            ax.bar(
                x,
                y,
                width=width * 0.92,
                color=COLOURS[predictor],
                label=LABELS[predictor] if i == 2 else None,
                zorder=2,
            )
            ax.errorbar(
                x,
                y,
                yerr=[[y - low], [high - y]],
                fmt="none",
                ecolor="#333333",
                elinewidth=1,
                capsize=2,
                zorder=3,
            )
            rows.append(
                FigureRow(
                    "b_subgroups",
                    predictor,
                    subgroup,
                    METRIC,
                    float(y),
                    float(low),
                    float(high),
                    INTERVAL_SPREAD,
                    int(row["n_seeds"]),
                    "report",
                )
            )
    ax.set_xticks(
        centres, [f"{SUBGROUP_LABELS[s]}\nn = {counts[s]}" for s in SUBGROUPS]
    )
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Pearson \u0394 (higher is better)")
    ax.set_title(
        "Accuracy by genes seen in training, mean of 3 split seeds (95% CI)",
        loc="left",
        fontsize=11,
    )
    ax.grid(axis="y", color="#e5e5e5", lw=0.8, zorder=0)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    _style(ax)
    fig.text(
        0.01,
        0.01,
        "n: (perturbation, split) pairs over 3 seeds. n/d: not defined (additive "
        "predicts no change when no gene has a training single).\nNorman 2019, "
        "GEARS simulation split; every model fit on the train set. Subgroups "
        "count genes whose single perturbation\nis in the train set (GEARS' own "
        "labels also count val). 95% CI: bootstrap over perturbations within "
        "split seeds.",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig, rows


def _ae_stats(
    results: Sequence[BenchmarkResult], predictor: str
) -> tuple[float, float, int]:
    values = np.array(
        [
            r.metrics[AE_SUBGROUP][AE_METRIC]
            for r in results
            if r.predictor == predictor
        ],
        dtype=float,
    )
    return float(values.mean()), float(values.std(ddof=1)), int(values.size)


def figure_reproduction(
    paper_copy: Sequence[BenchmarkResult],
    scperturb: Sequence[BenchmarkResult],
    manifest: Manifest,
) -> tuple[Figure, list[FigureRow]]:
    """Published vs rerun L2 on the Ahlmann-Eltze double-perturbation protocol.

    Parameters
    ----------
    paper_copy
        Results on the paper's data copy (scFoundation preprocessing).
    scperturb
        Results on the scPerturb copy.
    manifest
        Run directories (recorded as the source of each value).

    Returns
    -------
    tuple[Figure, list[FigureRow]]
        The figure and the plotted values.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    predictors = ("no_change", "additive")
    series = (
        ("published", "Published (paper Source Data)"),
        ("paper_copy", "Our rerun, paper's data copy"),
        ("scperturb", "Our rerun, scPerturb copy"),
    )
    width = 0.25
    rows: list[FigureRow] = []
    for j, (key, label) in enumerate(series):
        for i, predictor in enumerate(predictors):
            if key == "published":
                mean, sd = PUBLISHED_TEST_L2[predictor]
                n_seeds, source = 5, "docs/RESULTS.md (paper Source Data)"
            else:
                results = paper_copy if key == "paper_copy" else scperturb
                mean, sd, n_seeds = _ae_stats(results, predictor)
                source = (
                    manifest.ae_paper_copy
                    if key == "paper_copy"
                    else manifest.ae_scperturb
                )
            x = i + (j - 1) * width
            ax.bar(
                x,
                mean,
                width=width * 0.92,
                color=AE_COLOURS[key],
                label=label if i == 0 else None,
                yerr=sd,
                error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#333333"},
                zorder=2,
            )
            ax.text(
                x,
                mean + sd + 0.08,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#222222",
            )
            rows.append(
                FigureRow(
                    "c_reproduction",
                    predictor,
                    key,
                    f"{AE_METRIC} ({AE_SUBGROUP})",
                    mean,
                    mean - sd,
                    mean + sd,
                    "mean +/- SD over seeds",
                    n_seeds,
                    source,
                )
            )
    for name, style in (("GEARS", "--"), ("scGPT", ":")):
        value, sd = PUBLISHED_TEST_L2[name]
        ax.axhline(value, color="#555555", ls=style, lw=1.2, zorder=1)
        ax.text(
            2.3,
            value + 0.06,
            f"published {name}: {value:.3f}",
            va="bottom",
            ha="right",
            fontsize=8.5,
            color="#333333",
        )
        rows.append(
            FigureRow(
                "c_reproduction",
                name,
                "published",
                f"{AE_METRIC} ({AE_SUBGROUP})",
                value,
                value - sd,
                value + sd,
                "mean +/- SD over seeds",
                5,
                "docs/RESULTS.md (paper Source Data)",
            )
        )
    ax.set_xticks(range(len(predictors)), predictors)
    ax.set_xlim(-0.5, 2.35)
    ax.set_ylim(0, 7.0)
    ax.set_ylabel("L2 distance to observed (lower is better)")
    ax.set_title(
        "Ahlmann-Eltze et al. 2025 protocol: held-out double perturbations",
        loc="left",
        fontsize=11,
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8, zorder=0)
    _style(ax)
    fig.text(
        0.01,
        0.01,
        "Norman 2019, the paper's test doubles (31 per seed), 1,000 most expressed "
        "control genes; mean \u00b1 SD over 5 split seeds.\nGEARS and scGPT "
        "lines: published values, not rerun here.",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig, rows


def _save(fig: Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    size_kb = path.stat().st_size / 1024
    print(f"wrote {path} ({size_kb:.0f} KB)")


def write_rows(rows: Sequence[FigureRow], path: Path) -> None:
    """Write the plotted values to a CSV file.

    Parameters
    ----------
    rows
        Plotted values.
    path
        Output CSV path.
    """
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "figure",
                "predictor",
                "group",
                "metric",
                "value",
                "low",
                "high",
                "spread",
                "n_seeds",
                "source",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.figure,
                    row.predictor,
                    row.group,
                    row.metric,
                    f"{row.value:.6g}",
                    f"{row.low:.6g}",
                    f"{row.high:.6g}",
                    row.spread,
                    row.n_seeds,
                    row.source,
                ]
            )
    print(f"wrote {path}")


def main(argv: Sequence[str] | None = None) -> None:
    """Draw every figure.

    Parameters
    ----------
    argv
        Command-line arguments (default: ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Directory holding the run folders named in the manifest "
        "(e.g. the extracted release tarball's results/)",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titleweight": "bold"})

    manifest = read_manifest(args.manifest)
    gears_protocol = load_gears_protocol(args.results_root, manifest)
    summary = summarize(gears_protocol, metrics=[METRIC])
    by_fit = summarize(gears_protocol, metrics=[METRIC], by=BY_FIT_SEEN)
    compute = cpu_seconds(gears_protocol)
    paper_copy = select_results(_load(args.results_root, manifest.ae_paper_copy))
    scperturb = select_results(_load(args.results_root, manifest.ae_scperturb))

    rows: list[FigureRow] = []
    for name, (fig, plotted) in (
        (
            "accuracy_vs_compute.png",
            figure_accuracy_vs_compute(
                summary, compute, prepare_seconds(gears_protocol)
            ),
        ),
        ("subgroups.png", figure_subgroups(by_fit)),
        (
            "ahlmann_eltze_reproduction.png",
            figure_reproduction(paper_copy, scperturb, manifest),
        ),
    ):
        _save(fig, out / name)
        rows += plotted
    write_rows(rows, out / "figure_data.csv")


if __name__ == "__main__":
    main()
