"""Draw the write-up figures from the result runs cited in ``docs/RESULTS.md``.

Reads the result JSONs (and per-perturbation parquet files, for the
``all_common`` subgroup) with the same code as ``scfmbench report``, so every
plotted value equals the corresponding ``report`` output. Published values of
Ahlmann-Eltze, Huber & Anders (Nat Methods 2025) are not in any result file;
they are copied below from the "Ours vs published" table of
``docs/RESULTS.md`` (recomputed there from the paper's Source Data).

Writes three PNG figures and ``figure_data.csv`` (every plotted number) to
``docs/figures/``. matplotlib is not a dependency of the package; run with::

    UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run --with matplotlib \
        python scripts/make_figures.py

or ``make figures``.
"""

from __future__ import annotations

import argparse
import csv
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
    BenchmarkResult,
    add_common_subgroup,
    latest_results,
    load_results,
    summarize,
)

# Runs cited in docs/RESULTS.md (paths relative to the results root).
GEARS_PROTOCOL_RUNS = (
    "norman2019/20261210T135312Z_eef15ffc",  # baselines
    "norman2019/20261210T140205Z_eef15ffc",  # gears, seed 1
    "norman2019/20261210T140358Z_eef15ffc",  # gears, seed 2
    "norman2019/20261210T140513Z_eef15ffc",  # gears, seed 3
)
SCGPT_EMBEDDING_RUN = "norman2019/20261210T183939Z_d69d72b2"
SCGPT_EMBEDDING_PREDICTORS = ("linear_scgpt_gene", "linear_scgpt_pert")
AE_PAPER_COPY_RUN = "norman2019_scfoundation/20261210T183901Z_044c7765"
AE_SCPERTURB_RUN = "norman2019/20261210T183916Z_c2ff11f3"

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
AE_METRIC = "ae_l2"
AE_SUBGROUP = "ae_test"
SUBGROUPS = ("combo_seen0", "combo_seen1", "combo_seen2", "unseen_single")
SUBGROUP_LABELS = {
    "combo_seen0": "Pair, 0 genes\nseen in training",
    "combo_seen1": "Pair, 1 gene\nseen",
    "combo_seen2": "Pair, both genes\nseen",
    "unseen_single": "Single gene,\nunseen",
}

# Okabe-Ito colour-blind-safe palette (grey for the reference baseline).
COLOURS = {
    "train_mean": "#999999",
    "additive": "#009E73",
    "linear": "#56B4E9",
    "linear_scgpt_gene": "#CC79A7",
    "linear_scgpt_pert": "#0072B2",
    "gears": "#D55E00",
}
LABELS = {
    "train_mean": "train_mean",
    "additive": "additive",
    "linear": "linear (PCA embeddings)",
    "linear_scgpt_gene": "linear + scGPT gene emb.",
    "linear_scgpt_pert": "linear + scGPT pert. emb.",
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


def load_gears_protocol(root: Path) -> list[BenchmarkResult]:
    """Load the GEARS-protocol runs plus the scGPT-embedding linear models.

    Only ``linear_scgpt_*`` predictors are taken from the scGPT-embedding run,
    so the baselines come from the run that is cited in the main tables.

    Parameters
    ----------
    root
        Results root directory.

    Returns
    -------
    list[BenchmarkResult]
        Newest result per predictor and seed, with ``all_common`` added.
    """
    loaded = [r for run in GEARS_PROTOCOL_RUNS for r in _load(root, run)]
    loaded += [
        r
        for r in _load(root, SCGPT_EMBEDDING_RUN)
        if r.predictor in SCGPT_EMBEDDING_PREDICTORS
    ]
    return add_common_subgroup(latest_results(loaded))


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


def _ratio_label(ratio: float) -> str:
    """Round a large ratio down to two significant digits, e.g. "> 250,000x"."""
    digits = int(np.floor(np.log10(ratio))) - 1
    floor = int(np.floor(ratio / 10**digits) * 10**digits)
    return f"> {floor:,}\u00d7"


def _style(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3)


def figure_accuracy_vs_compute(
    summary: pd.DataFrame, compute: pd.DataFrame
) -> tuple[Figure, list[FigureRow]]:
    """Pearson delta on ``all_common`` against CPU seconds per seed.

    Parameters
    ----------
    summary
        Output of :func:`sc_fm_bench.runner.summarize`.
    compute
        Output of :func:`cpu_seconds`.

    Returns
    -------
    tuple[Figure, list[FigureRow]]
        The figure and the plotted values.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    # Label placement: (side, dy) per predictor, to keep labels apart.
    placement = {
        "train_mean": ("left", 0.012),
        "additive": ("left", 0.0),
        "linear": ("right", 0.0),
        "linear_scgpt_gene": ("right", -0.008),
        "linear_scgpt_pert": ("right", 0.0),
        "gears": ("left", 0.0),
    }
    rows: list[FigureRow] = []
    for predictor, colour in COLOURS.items():
        acc = summary[
            (summary["predictor"] == predictor)
            & (summary["subgroup"] == "all_common")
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
        factor = 2.2 if side == "right" else 1 / 2.2
        ax.text(
            x * factor,
            y + dy,
            LABELS[predictor],
            ha="left" if side == "right" else "right",
            va="center",
            fontsize=9,
            color="#222222",
        )
        rows.append(
            FigureRow(
                "a_accuracy_vs_compute",
                predictor,
                "all_common",
                METRIC,
                float(y),
                float(low),
                float(high),
                "95% bootstrap CI over seeds",
                int(acc["n_seeds"]),
                "report",
            )
        )
        rows.append(
            FigureRow(
                "a_accuracy_vs_compute",
                predictor,
                "all_common",
                "cpu_seconds_fit_predict",
                float(x),
                float(cpu["min"]),
                float(cpu["max"]),
                "min-max over seeds",
                int(cpu["n_seeds"]),
                "compute.cpu_hours x 3600",
            )
        )
    linear_x = compute.loc["linear", "mean"]
    gears_x = compute.loc["gears", "mean"]
    ratio = gears_x / linear_x
    ax.annotate(
        "",
        xy=(gears_x / 1.8, 0.535),
        xytext=(linear_x * 1.8, 0.535),
        arrowprops={"arrowstyle": "<->", "color": "#555555", "lw": 1},
    )
    ax.text(
        np.sqrt(gears_x * linear_x),
        0.542,
        f"GEARS: {gears_x / 3600:.1f} CPU h per seed, "
        f"{_ratio_label(ratio)} the CPU of linear",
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
        "Pearson \u0394 on all_common: pairs with \u22651 gene seen in training, "
        "where every model is defined. Mean of 3 split seeds; bars: 95% bootstrap\n"
        "CI (y) and min-max (x). Laptop CPU. GEARS: whole runner process. "
        "scGPT pretraining and the 5 CPU s embedding export not included.",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig, rows


def figure_subgroups(summary: pd.DataFrame) -> tuple[Figure, list[FigureRow]]:
    """Grouped bars of Pearson delta per GEARS subgroup.

    Parameters
    ----------
    summary
        Output of :func:`sc_fm_bench.runner.summarize`.

    Returns
    -------
    tuple[Figure, list[FigureRow]]
        The figure and the plotted values.
    """
    predictors = ("train_mean", "additive", "linear", "linear_scgpt_pert", "gears")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.16
    centres = np.arange(len(SUBGROUPS))
    rows: list[FigureRow] = []
    for j, predictor in enumerate(predictors):
        offset = (j - (len(predictors) - 1) / 2) * width
        for i, subgroup in enumerate(SUBGROUPS):
            row = summary[
                (summary["predictor"] == predictor)
                & (summary["subgroup"] == subgroup)
                & (summary["metric"] == METRIC)
            ].iloc[0]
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
                    "95% bootstrap CI over seeds",
                    int(row["n_seeds"]),
                    "report",
                )
            )
    ax.set_xticks(centres, [SUBGROUP_LABELS[s] for s in SUBGROUPS])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Pearson \u0394 (higher is better)")
    ax.set_title(
        "Per-subgroup accuracy, mean of 3 split seeds (95% bootstrap CI)",
        loc="left",
        fontsize=11,
    )
    ax.grid(axis="y", color="#e5e5e5", lw=0.8, zorder=0)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    _style(ax)
    fig.text(
        0.01,
        0.01,
        "n/d: not defined (additive predicts a zero change when no gene of the "
        "perturbation was seen). Norman 2019, GEARS simulation split.",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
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
    paper_copy: Sequence[BenchmarkResult], scperturb: Sequence[BenchmarkResult]
) -> tuple[Figure, list[FigureRow]]:
    """Published vs rerun L2 on the Ahlmann-Eltze double-perturbation protocol.

    Parameters
    ----------
    paper_copy
        Results on the paper's data copy (scFoundation preprocessing).
    scperturb
        Results on the scPerturb copy.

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
                source = AE_PAPER_COPY_RUN if key == "paper_copy" else AE_SCPERTURB_RUN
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
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titleweight": "bold"})

    gears_protocol = load_gears_protocol(args.results_root)
    summary = summarize(gears_protocol, metrics=[METRIC])
    compute = cpu_seconds(gears_protocol)
    paper_copy = latest_results(_load(args.results_root, AE_PAPER_COPY_RUN))
    scperturb = latest_results(_load(args.results_root, AE_SCPERTURB_RUN))

    rows: list[FigureRow] = []
    for name, (fig, plotted) in (
        ("accuracy_vs_compute.png", figure_accuracy_vs_compute(summary, compute)),
        ("subgroups.png", figure_subgroups(summary)),
        ("ahlmann_eltze_reproduction.png", figure_reproduction(paper_copy, scperturb)),
    ):
        _save(fig, out / name)
        rows += plotted
    write_rows(rows, out / "figure_data.csv")


if __name__ == "__main__":
    main()
