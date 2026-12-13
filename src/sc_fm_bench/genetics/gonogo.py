"""Phase 2 week 2: measured upper bound (arms A0, B, C) and go/no-go 1.

Run with ``python -m sc_fm_bench.genetics.gonogo --config
configs/phase2/week2.yaml``. Reads the checkpoint 0 outputs (universe and
fine-mapping truth), builds measured features, cross-fits PoPS-style scores on
the fixed chromosome groups, computes the pre-registered metrics with a
chromosome block bootstrap, evaluates the signed-off go/no-go 1 rule and
writes ``results.json`` and ``scores.parquet`` under the configured
``out_dir``. Predicted arms (D, E) are not built here.

Post hoc, exploratory (added 2026-12-13, after the go/no-go 1 outcome, not
part of the signed-off rule): the pooled fine-mapping evaluation reports the
chance level of each group (AUPRC of a random ranking = share of positive
genes) and a positive-control arm ``MAGMA_z`` that ranks genes by their raw
MAGMA z, to show whether the test can detect a known signal at all.
"""

import argparse
import json
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_fm_bench.genetics.config import Phase2Config, Week2Config
from sc_fm_bench.genetics.features import (
    COVARIATES,
    MaskMode,
    covariate_frame,
    fold_projections,
    load_profiles,
    proximity_mask,
    readout_coordinates,
)
from sc_fm_bench.genetics.finemap import evaluable_loci, unique_loci
from sc_fm_bench.genetics.idmap import load_hgnc, map_ensembl_to_hgnc
from sc_fm_bench.genetics.magma import read_magma_genes
from sc_fm_bench.genetics.metrics import (
    average_precision,
    bootstrap_blocks,
    bootstrap_ci,
    delta_r2,
    mh_log_odds_ratio,
    partial_correlation,
    universe_percentile,
)
from sc_fm_bench.genetics.perturb import collapse_to_genes, read_bulk_metadata
from sc_fm_bench.genetics.registry import source_path
from sc_fm_bench.genetics.scoring import CrossFitResult, cross_fit
from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

PRIMARY_ARMS = ("B", "C")
BLOOD_GROUPS = ("erythroid_megakaryocyte", "lymphoid_myeloid")
DECISIVE_GROUP = "erythroid_megakaryocyte"
# Post hoc positive control: rank genes by the raw MAGMA z (column ``y``).
MAGMA_Z_ARM = "MAGMA_z"


@dataclass(frozen=True)
class FeatureSet:
    """Fold projections of one arm variant.

    Parameters
    ----------
    arm
        Arm label, for example ``"C"`` or ``"C_unmasked"``.
    projections
        Fold -> projections (see
        :func:`sc_fm_bench.genetics.features.fold_projections`).
    k
        Number of components used.
    folds
        Fold label per universe gene used for this arm.
    """

    arm: str
    projections: dict[int, np.ndarray]
    k: int
    folds: np.ndarray


def _ci_dict(values: tuple[float, float, float]) -> dict[str, float]:
    """Return a JSON-friendly ``{estimate, lower, upper}`` mapping."""
    est, lo, hi = values
    return {"estimate": round(est, 6), "lower": round(lo, 6), "upper": round(hi, 6)}


def _masked(matrix: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a copy of ``matrix`` with masked entries set to 0."""
    out = matrix.copy()
    out[mask] = 0.0
    return out


def build_feature_sets(
    config: Week2Config,
    genes: pd.DataFrame,
    profiles: np.ndarray,
    readout: pd.DataFrame,
) -> tuple[list[FeatureSet], dict[str, Any]]:
    """Build PCA projections for arms B and C (primary and robustness).

    Parameters
    ----------
    config
        Week 2 configuration.
    genes
        Universe table (row order = ``profiles`` rows).
    profiles
        ``(n_genes, n_readout)`` GWPS rows of the universe genes.
    readout
        Output of
        :func:`sc_fm_bench.genetics.features.readout_coordinates` aligned with
        ``profiles`` columns.

    Returns
    -------
    feature_sets : list of FeatureSet
        One entry per arm variant.
    info : dict
        Readout and mask bookkeeping.
    """
    fs = config.features
    folds = genes["cv_group"].to_numpy()
    keep = readout["keep"].to_numpy()
    kept = profiles[:, keep]
    kept_readout = readout.loc[keep]
    targets = genes[["chromosome", "start", "stop"]]
    k_max = max([fs.pca_k, *fs.pca_k_sensitivity])
    pca = {"oversample": fs.pca_oversample, "n_iter": fs.pca_power_iterations}
    sets: list[FeatureSet] = []
    info: dict[str, Any] = {
        "readout_genes": len(readout),
        "readout_genes_used": int(keep.sum()),
    }
    modes: list[tuple[MaskMode, str]] = [
        ("cis", "C"),
        ("chromosome", "C_chromosome"),
        ("none", "C_unmasked"),
    ]
    for mode, arm in modes:
        mask = proximity_mask(targets, kept_readout, fs.cis_window_bp, mode)
        info[f"mean_masked_per_gene_{mode}"] = round(float(mask.sum(axis=1).mean()), 2)
        matrix = _masked(kept, mask)
        k_fit = k_max if mode == "cis" else fs.pca_k
        proj = fold_projections(matrix, folds, k_fit, seed=config.seed, **pca)
        sets.append(FeatureSet(arm, proj, fs.pca_k, folds))
        if mode == "cis":
            for k in fs.pca_k_sensitivity:
                sets.append(FeatureSet(f"C_k{k}", proj, k, folds))
            rng = np.random.default_rng(config.seed)
            n_random = config.scoring.random_split_folds
            random_folds = rng.permutation(np.arange(len(genes)) % n_random)
            proj_random = fold_projections(
                matrix, random_folds, fs.pca_k, seed=config.seed, **pca
            )
            sets.append(
                FeatureSet("C_random_split", proj_random, fs.pca_k, random_folds)
            )
        del matrix
    # Arm B: response of gene g (as a readout) to every universe perturbation.
    col_of = pd.Series(np.arange(len(readout)), index=readout["ensembl_id"])
    col_of = col_of[~col_of.index.duplicated()]
    cols = col_of.reindex(genes.index).to_numpy()
    if np.isnan(cols.astype(float)).any():
        raise ValueError("Every universe gene must be a readout gene for arm B")
    responses = np.ascontiguousarray(profiles[:, cols.astype(int)].T)
    mask_b = proximity_mask(targets, targets, fs.cis_window_bp, "cis")
    info["mean_masked_per_gene_B"] = round(float(mask_b.sum(axis=1).mean()), 2)
    proj_b = fold_projections(
        _masked(responses, mask_b), folds, fs.pca_k, seed=config.seed, **pca
    )
    sets.insert(0, FeatureSet("B", proj_b, fs.pca_k, folds))
    return sets, info


def score_traits(
    config: Week2Config,
    cp0: Phase2Config,
    genes: pd.DataFrame,
    magma: dict[str, pd.DataFrame],
    feature_sets: list[FeatureSet],
) -> tuple[pd.DataFrame, dict[str, dict[str, list[float]]]]:
    """Cross-fit A0 and every feature set for every trait.

    Parameters
    ----------
    config
        Week 2 configuration.
    cp0
        Checkpoint 0 configuration (traits).
    genes
        Universe table.
    magma
        Trait name -> MAGMA table.
    feature_sets
        Output of :func:`build_feature_sets`.

    Returns
    -------
    scores : pandas.DataFrame
        Long table: ``trait``, ``arm``, ``ensembl_id``, ``chromosome`` and the
        :class:`~sc_fm_bench.genetics.scoring.CrossFitResult` columns.
    lambdas : dict
        Trait -> arm -> chosen penalties per fold.
    """
    lambdas = config.scoring.ridge_lambda_grid
    folds = genes["cv_group"].to_numpy()
    frames: list[pd.DataFrame] = []
    chosen: dict[str, dict[str, list[float]]] = {}
    for trait in cp0.traits:
        cf = covariate_frame(genes, magma[trait.name])
        cov, y = cf[COVARIATES], cf["z"]
        results: dict[str, CrossFitResult] = {
            "A0": cross_fit(cov, y, folds, None, 0, lambdas)
        }
        for fset in feature_sets:
            results[fset.arm] = cross_fit(
                cov, y, fset.folds, fset.projections, fset.k, lambdas
            )
        chosen[trait.name] = {
            arm: [res.lambdas[f] for f in sorted(res.lambdas)]
            for arm, res in results.items()
            if res.lambdas
        }
        for arm, res in results.items():
            frame = res.frame.assign(trait=trait.name, arm=arm)
            frames.append(frame.rename_axis("ensembl_id").reset_index())
        logger.info("Scored %s (%d genes with z)", trait.name, len(results["A0"].frame))
    scores = pd.concat(frames, ignore_index=True)
    scores["chromosome"] = scores["ensembl_id"].map(genes["chromosome"])
    return scores, chosen


def z_metrics(
    scores: pd.DataFrame, samples: list[np.ndarray], level: float
) -> pd.DataFrame:
    """Incremental R² and partial correlation of each arm over A0, per trait.

    Parameters
    ----------
    scores
        Output of :func:`score_traits`.
    samples
        Chromosome resamples.
    level
        Confidence level.

    Returns
    -------
    pandas.DataFrame
        One row per trait and arm with estimates and CIs.
    """
    rows: list[dict[str, Any]] = []
    for (trait, arm), frame in scores[scores["arm"] != "A0"].groupby(
        ["trait", "arm"], sort=False
    ):
        y = frame["y"].to_numpy()
        yr = frame["y_resid"].to_numpy()
        sr = frame["score_resid"].to_numpy()
        blocks = frame["chromosome"].to_numpy()

        def dr2(
            idx: np.ndarray, y: np.ndarray = y, yr: np.ndarray = yr, sr: np.ndarray = sr
        ) -> float:
            return delta_r2(y[idx], yr[idx], sr[idx])

        def pr(idx: np.ndarray, yr: np.ndarray = yr, sr: np.ndarray = sr) -> float:
            return partial_correlation(yr[idx], sr[idx])

        d_est, d_lo, d_hi = bootstrap_ci(dr2, blocks, samples, level)
        p_est, p_lo, p_hi = bootstrap_ci(pr, blocks, samples, level)
        rows.append(
            {
                "trait": trait,
                "arm": arm,
                "n_genes": len(frame),
                "delta_r2": d_est,
                "delta_r2_lower": d_lo,
                "delta_r2_upper": d_hi,
                "partial_r": p_est,
                "partial_r_lower": p_lo,
                "partial_r_upper": p_hi,
            }
        )
    return pd.DataFrame(rows)


def gain_contrast(
    scores: pd.DataFrame,
    arm: str,
    blood: Sequence[str],
    non_blood: Sequence[str],
    samples: list[np.ndarray],
    level: float,
) -> dict[str, float]:
    """Mean ΔR² over blood traits minus mean over non-blood traits (one arm).

    Parameters
    ----------
    scores
        Output of :func:`score_traits`.
    arm
        Arm to contrast against A0.
    blood, non_blood
        Trait names of each side.
    samples
        Chromosome resamples (shared across traits).
    level
        Confidence level.

    Returns
    -------
    dict
        ``estimate``, ``lower``, ``upper``, ``blood_mean``, ``non_blood_mean``.
    """
    frame = scores[scores["arm"] == arm].reset_index(drop=True)
    traits = frame["trait"].to_numpy()
    y = frame["y"].to_numpy()
    yr = frame["y_resid"].to_numpy()
    sr = frame["score_resid"].to_numpy()

    def means(idx: np.ndarray) -> tuple[float, float]:
        per: dict[str, float] = {}
        sub = traits[idx]
        for name in set(blood) | set(non_blood):
            pick = idx[sub == name]
            per[name] = delta_r2(y[pick], yr[pick], sr[pick])
        return (
            float(np.nanmean([per[t] for t in blood])),
            float(np.nanmean([per[t] for t in non_blood])),
        )

    def contrast(idx: np.ndarray) -> float:
        b, n = means(idx)
        return b - n

    est = bootstrap_ci(contrast, frame["chromosome"].to_numpy(), samples, level)
    b_mean, n_mean = means(np.arange(len(frame)))
    return _ci_dict(est) | {
        "blood_mean": round(b_mean, 6),
        "non_blood_mean": round(n_mean, 6),
    }


def fine_mapping_table(
    truth: pd.DataFrame,
    scores: pd.DataFrame,
    arms: Sequence[str],
    top_fraction: float,
) -> pd.DataFrame:
    """Attach per-arm universe percentiles and top-fraction flags to truth genes.

    Parameters
    ----------
    truth
        Fine-mapping truth rows (``trait_name``, ``locus_id``, ``ensembl_id``,
        ``label``, ``chromosome``).
    scores
        Output of :func:`score_traits`.
    arms
        Arms to attach.
    top_fraction
        Universe-wide top fraction (per trait) defining "top".

    Returns
    -------
    pandas.DataFrame
        ``truth`` with ``pct_{arm}`` and ``top_{arm}`` columns; genes without a
        score in every arm are dropped.
    """
    out = truth.copy()
    for arm in arms:
        sub = scores[scores["arm"] == arm]
        pct = {
            trait: universe_percentile(frame.set_index("ensembl_id")["yhat"])
            for trait, frame in sub.groupby("trait")
        }
        out[f"pct_{arm}"] = [
            pct.get(t, pd.Series(dtype=float)).get(g, np.nan)
            for t, g in zip(out["trait_name"], out["ensembl_id"], strict=True)
        ]
        out[f"top_{arm}"] = out[f"pct_{arm}"] > 1 - top_fraction
    return out.dropna(subset=[f"pct_{arm}" for arm in arms]).reset_index(drop=True)


def pooled_unit_genes(
    truth: pd.DataFrame,
    traits: Sequence[str],
    group_of: dict[str, str],
    priority: Sequence[str],
) -> dict[str, pd.DataFrame]:
    """Pick one representative locus per deduplicated unit in each trait group.

    Units are the checkpoint 0 group-level units (evaluable loci of a group's
    traits merged when they share a positive gene on a chromosome). The
    representative is the locus of the highest-priority trait in the unit.

    Parameters
    ----------
    truth
        Fine-mapping truth with ``trait_name``.
    traits
        Trait names with fine-mapping truth.
    group_of
        Trait name -> group.
    priority
        Trait names in priority order.

    Returns
    -------
    dict of str to pandas.DataFrame
        Group -> truth rows of the representative loci (column ``unit_id``).
    """
    evaluable = evaluable_loci(truth)
    name_of = truth.drop_duplicates("trait").set_index("trait")["trait_name"]
    evaluable["trait_name"] = evaluable["trait"].map(name_of)
    rank = {name: i for i, name in enumerate(priority)}
    out: dict[str, pd.DataFrame] = {}
    for group in sorted({group_of[t] for t in traits}):
        sub = evaluable[evaluable["trait_name"].map(group_of) == group]
        units = unique_loci(sub, dict.fromkeys(sub["trait"], group))
        units["rank"] = units["trait_name"].map(rank)
        chosen = units.sort_values(["unit_id", "rank"]).drop_duplicates("unit_id")
        rows = truth.merge(chosen[["locus_id", "unit_id"]], on="locus_id")
        out[group] = rows
    return out


def pooled_fine_mapping(
    rows: pd.DataFrame,
    arms: Sequence[str],
    samples: list[np.ndarray],
    level: float,
) -> dict[str, Any]:
    """Pooled AUPRC and CMH top-fraction enrichment with paired arm − A0 CIs.

    Parameters
    ----------
    rows
        One group's representative-locus genes with ``pct_*``/``top_*``.
    arms
        Arms other than A0.
    samples
        Chromosome resamples.
    level
        Confidence level.

    Returns
    -------
    dict
        Per-arm metrics and differences versus A0.
    """
    labels = rows["label"].to_numpy()
    strata = rows["locus_id"].to_numpy()
    blocks = rows["chromosome"].astype(str).to_numpy()

    def ap(arm: str, idx: np.ndarray) -> float:
        return average_precision(labels[idx], rows[f"pct_{arm}"].to_numpy()[idx])

    def lor(arm: str, idx: np.ndarray) -> float:
        top = rows[f"top_{arm}"].to_numpy()[idx]
        return mh_log_odds_ratio(labels[idx], top, strata[idx])[1]

    def locus_ap(arm: str) -> float:
        per = [
            average_precision(f["label"].to_numpy(), f[f"pct_{arm}"].to_numpy())
            for _, f in rows.groupby("locus_id")
        ]
        return float(np.nanmean(per))

    all_idx = np.arange(len(rows))
    out: dict[str, Any] = {
        "units": int(rows["unit_id"].nunique()),
        "genes": len(rows),
        "positives": int(labels.sum()),
        # Post hoc: expected AUPRC of a random ranking (share of positives)
        # and the mean of the per-locus shares (chance for mean_locus_ap).
        "chance_auprc": round(float(labels.mean()), 6),
        "chance_mean_locus_ap": round(
            float(rows.groupby("locus_id")["label"].mean().mean()), 6
        ),
        "arms": {},
    }
    for arm in ("A0", *arms):
        raw_or, log_or = mh_log_odds_ratio(
            labels, rows[f"top_{arm}"].to_numpy(), strata
        )
        entry: dict[str, Any] = {
            "auprc": round(ap(arm, all_idx), 6),
            "mean_locus_ap": round(locus_ap(arm), 6),
            "mh_or": round(raw_or, 6) if np.isfinite(raw_or) else str(raw_or),
            "mh_log_or_corrected": round(log_or, 6),
            "positives_in_top": int((labels * rows[f"top_{arm}"].to_numpy()).sum()),
        }
        if arm != "A0":

            def d_ap(idx: np.ndarray, arm: str = arm) -> float:
                return ap(arm, idx) - ap("A0", idx)

            def d_lor(idx: np.ndarray, arm: str = arm) -> float:
                return lor(arm, idx) - lor("A0", idx)

            entry["delta_auprc"] = _ci_dict(bootstrap_ci(d_ap, blocks, samples, level))
            entry["delta_mh_log_or"] = _ci_dict(
                bootstrap_ci(d_lor, blocks, samples, level)
            )
        out["arms"][arm] = entry
    return out


def positive_control_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Return the post hoc ``MAGMA_z`` arm: genes ranked by their raw MAGMA z.

    Parameters
    ----------
    scores
        Output of :func:`score_traits`.

    Returns
    -------
    pandas.DataFrame
        The A0 rows with ``arm`` set to :data:`MAGMA_Z_ARM` and ``yhat`` set
        to the observed z (``y``), so they cover the same genes as A0.
    """
    rows = scores[scores["arm"] == "A0"].copy()
    rows["arm"] = MAGMA_Z_ARM
    rows["yhat"] = rows["y"]
    return rows


def positive_control(
    truth: pd.DataFrame,
    scores: pd.DataFrame,
    arms: Sequence[str],
    traits: Sequence[str],
    group_of: dict[str, str],
    config: Week2Config,
    samples: list[np.ndarray],
) -> dict[str, Any]:
    """Pooled fine-mapping of the post hoc ``MAGMA_z`` arm against A0.

    Uses the same genes, units and chromosome resamples as the primary
    pooled evaluation (the fine-mapping table is built with every primary
    arm, so genes without a score in one of them are dropped as there).

    Parameters
    ----------
    truth
        Fine-mapping truth rows.
    scores
        Output of :func:`score_traits`.
    arms
        Primary arms other than A0.
    traits
        Trait names with fine-mapping truth.
    group_of
        Trait name -> group.
    config
        Week 2 configuration.
    samples
        Chromosome resamples.

    Returns
    -------
    dict
        Group -> :func:`pooled_fine_mapping` output for arms A0 and
        ``MAGMA_z`` (with ``chance_auprc``).
    """
    with_pc = pd.concat([scores, positive_control_scores(scores)], ignore_index=True)
    fm = fine_mapping_table(
        truth, with_pc, ["A0", *arms, MAGMA_Z_ARM], config.metrics.top_fraction
    )
    units = pooled_unit_genes(fm, traits, group_of, config.unit_priority)
    return {
        group: pooled_fine_mapping(
            rows, [MAGMA_Z_ARM], samples, config.metrics.ci_level
        )
        for group, rows in units.items()
    }


def per_trait_fine_mapping(fm: pd.DataFrame, arms: Sequence[str]) -> pd.DataFrame:
    """Descriptive per-trait AUPRC and MH odds ratio (no deduplication, no CI).

    Parameters
    ----------
    fm
        Output of :func:`fine_mapping_table` restricted to evaluable loci.
    arms
        Arms including A0.

    Returns
    -------
    pandas.DataFrame
        One row per trait.
    """
    rows: list[dict[str, Any]] = []
    for trait, frame in fm.groupby("trait_name", sort=False):
        row: dict[str, Any] = {
            "trait": trait,
            "loci": int(frame["locus_id"].nunique()),
            "positives": int(frame["label"].sum()),
        }
        for arm in arms:
            row[f"auprc_{arm}"] = average_precision(
                frame["label"].to_numpy(), frame[f"pct_{arm}"].to_numpy()
            )
            row[f"mh_or_{arm}"] = mh_log_odds_ratio(
                frame["label"].to_numpy(),
                frame[f"top_{arm}"].to_numpy(),
                frame["locus_id"].to_numpy(),
            )[0]
        rows.append(row)
    return pd.DataFrame(rows)


def noise_ceiling(
    config: Week2Config,
    cp0: Phase2Config,
    genes: pd.DataFrame,
    magma: dict[str, pd.DataFrame],
    gwps_profiles: np.ndarray,
    gwps_readout: pd.DataFrame,
    hgnc: pd.DataFrame,
) -> dict[str, Any]:
    """Agreement of arm-C scores between the essential and GWPS screens.

    Both screens are scored with the same arm-C recipe (cis-mask, in-fold PCA
    with the primary k, cross-fitted ridge) on the universe genes targeted in
    both screens only, so the two scores differ only by the screen.

    Parameters
    ----------
    config
        Week 2 configuration.
    cp0
        Checkpoint 0 configuration.
    genes
        Universe table (row order = ``gwps_profiles`` rows).
    magma
        Trait name -> MAGMA table.
    gwps_profiles
        GWPS rows of the universe genes.
    gwps_readout
        GWPS readout coordinates.
    hgnc
        HGNC table.

    Returns
    -------
    dict
        Shared-gene counts, per-trait score correlations and profile-level
        agreement.
    """
    fs = config.features
    path = source_path("essential_bulk", cp0.raw_dir)
    obs, var = read_bulk_metadata(path)
    collapsed = collapse_to_genes(obs)
    mapping, _ = map_ensembl_to_hgnc(collapsed.index, hgnc, collapsed["symbol"])
    row_of = pd.Series(
        collapsed.loc[mapping.index, "row_name"].to_numpy(), index=mapping
    )
    row_of = row_of[~row_of.index.duplicated()]
    shared = [g for g in genes.index if g in row_of.index]
    position = pd.Series(np.arange(len(genes)), index=genes.index)
    sub_genes = genes.loc[shared]
    folds = sub_genes["cv_group"].to_numpy()
    ess_profiles, _ = load_profiles(path, row_of.loc[shared].tolist())
    ess_readout = readout_coordinates(var, hgnc, magma[cp0.traits[0].name])
    targets = sub_genes[["chromosome", "start", "stop"]]
    pca = {"oversample": fs.pca_oversample, "n_iter": fs.pca_power_iterations}

    def masked_c(profiles: np.ndarray, readout: pd.DataFrame) -> np.ndarray:
        keep = readout["keep"].to_numpy()
        mask = proximity_mask(targets, readout.loc[keep], fs.cis_window_bp, "cis")
        return _masked(profiles[:, keep], mask)

    gwps_c = masked_c(gwps_profiles[position.loc[shared].to_numpy()], gwps_readout)
    ess_c = masked_c(ess_profiles, ess_readout)
    proj = {
        "gwps": fold_projections(gwps_c, folds, fs.pca_k, seed=config.seed, **pca),
        "essential": fold_projections(ess_c, folds, fs.pca_k, seed=config.seed, **pca),
    }
    per_trait: dict[str, dict[str, float]] = {}
    for trait in cp0.traits:
        cf = covariate_frame(sub_genes, magma[trait.name])
        res = {
            screen: cross_fit(
                cf[COVARIATES],
                cf["z"],
                folds,
                p,
                fs.pca_k,
                config.scoring.ridge_lambda_grid,
            ).frame
            for screen, p in proj.items()
        }
        a, b = res["gwps"]["score_resid"], res["essential"]["score_resid"]
        common = a.index.intersection(b.index)
        per_trait[trait.name] = {
            "score_correlation": round(
                partial_correlation(a.loc[common].to_numpy(), b.loc[common].to_numpy()),
                4,
            ),
            "delta_r2_gwps": round(
                delta_r2(
                    *(
                        res["gwps"][c].to_numpy()
                        for c in ("y", "y_resid", "score_resid")
                    )
                ),
                6,
            ),
            "delta_r2_essential": round(
                delta_r2(
                    *(
                        res["essential"][c].to_numpy()
                        for c in ("y", "y_resid", "score_resid")
                    )
                ),
                6,
            ),
        }
    # Profile-level agreement on readout genes present (and kept) in both screens.
    g_ids = gwps_readout.loc[gwps_readout["keep"], "ensembl_id"]
    e_ids = ess_readout.loc[ess_readout["keep"], "ensembl_id"]
    common_ids = [g for g in pd.unique(g_ids.dropna()) if g in set(e_ids.dropna())]
    g_pos = pd.Series(np.arange(len(g_ids)), index=g_ids.to_numpy())
    e_pos = pd.Series(np.arange(len(e_ids)), index=e_ids.to_numpy())
    g_pos = g_pos[~g_pos.index.duplicated()]
    e_pos = e_pos[~e_pos.index.duplicated()]
    ga = gwps_c[:, g_pos.loc[common_ids].to_numpy()]
    ea = ess_c[:, e_pos.loc[common_ids].to_numpy()]
    ga = ga - ga.mean(axis=1, keepdims=True)
    ea = ea - ea.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(ga, axis=1) * np.linalg.norm(ea, axis=1)
    prof_r = np.where(
        denom > 0, (ga * ea).sum(axis=1) / np.where(denom > 0, denom, 1), np.nan
    )
    strong = sub_genes["strong_phenotype"].to_numpy(dtype=bool)
    return {
        "shared_genes": len(shared),
        "common_readout_genes": len(common_ids),
        "profile_correlation_median": round(float(np.nanmedian(prof_r)), 4),
        "profile_correlation_median_strong": round(
            float(np.nanmedian(prof_r[strong])), 4
        ),
        "per_trait": per_trait,
    }


def peak_rss_mb() -> float:
    """Return the peak resident set size of this process in MiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024
    return round(peak * scale / 2**20, 1)


def decide(
    pooled: dict[str, Any],
    z_table: pd.DataFrame,
    contrast: dict[str, float],
    config: Week2Config,
) -> dict[str, Any]:
    """Apply the signed-off go/no-go 1 rule.

    Parameters
    ----------
    pooled
        Pooled fine-mapping results per group.
    z_table
        Output of :func:`z_metrics`.
    contrast
        Output of :func:`gain_contrast` for arm C.
    config
        Week 2 configuration.

    Returns
    -------
    dict
        Each condition's evidence and pass flag, and the verdict.
    """
    arm_c = pooled[DECISIVE_GROUP]["arms"]["C"]
    cond1 = bool(
        arm_c["delta_auprc"]["lower"] > 0 and arm_c["delta_mh_log_or"]["lower"] > 0
    )
    sub = z_table[
        (z_table["arm"] == "C") & z_table["trait"].isin(config.gonogo.condition2_traits)
    ]
    passing = sorted(sub.loc[sub["delta_r2_lower"] > 0, "trait"])
    cond2 = len(passing) >= config.gonogo.condition2_min_pass
    cond3 = bool(contrast["estimate"] > 0)
    return {
        "condition1_pooled_erythroid_megakaryocyte": {
            "delta_auprc": arm_c["delta_auprc"],
            "delta_mh_log_or": arm_c["delta_mh_log_or"],
            "pass": cond1,
        },
        "condition2_residualised_magma_z": {
            "traits_passing": passing,
            "required": config.gonogo.condition2_min_pass,
            "pass": cond2,
        },
        "condition3_blood_vs_non_blood": {**contrast, "pass": cond3},
        "verdict": "GO" if (cond1 and cond2 and cond3) else "NO-GO",
    }


def run_week2(config: Week2Config) -> dict[str, Any]:
    """Run week 2 end to end and write its outputs.

    Parameters
    ----------
    config
        Week 2 configuration.

    Returns
    -------
    dict
        The results (also written to ``results.json``).
    """
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    cp0 = Phase2Config.from_yaml(config.checkpoint0_config)
    out = config.out_dir
    out.mkdir(parents=True, exist_ok=True)
    genes = pd.read_parquet(cp0.out_dir / "universe.parquet")
    truth = pd.read_parquet(cp0.out_dir / "truth_finemap.parquet")
    raw = cp0.raw_dir
    hgnc = load_hgnc(source_path("hgnc", raw))
    magma_zip = source_path("magma_outputs", raw)
    magma = {t.name: read_magma_genes(magma_zip, t.magma) for t in cp0.traits}
    gwps_path = source_path("gwps_bulk", raw)
    _, gwps_var = read_bulk_metadata(gwps_path)
    profiles, var_names = load_profiles(gwps_path, genes["row_name"].tolist())
    readout = readout_coordinates(
        gwps_var.loc[var_names], hgnc, magma[cp0.traits[0].name]
    )

    feature_sets, feature_info = build_feature_sets(config, genes, profiles, readout)
    scores, chosen = score_traits(config, cp0, genes, magma, feature_sets)
    scores.to_parquet(out / "scores.parquet", index=False)

    level, n_boot = config.metrics.ci_level, config.metrics.n_bootstrap
    chromosomes = sorted(genes["chromosome"].astype(str).unique(), key=int)
    samples = bootstrap_blocks(chromosomes, n_boot, config.seed)
    z_table = z_metrics(scores, samples, level)

    group_of = {t.name: t.group for t in cp0.traits}
    blood = [t.name for t in cp0.traits if t.group in BLOOD_GROUPS]
    non_blood = [t.name for t in cp0.traits if t.group not in BLOOD_GROUPS]
    contrasts = {
        arm: gain_contrast(scores, arm, blood, non_blood, samples, level)
        for arm in PRIMARY_ARMS
    }

    fm_traits = [t.name for t in cp0.traits if t.finemap is not None]
    arms = [a for a in scores["arm"].unique() if a != "A0"]
    fm = fine_mapping_table(truth, scores, ["A0", *arms], config.metrics.top_fraction)
    units = pooled_unit_genes(fm, fm_traits, group_of, config.unit_priority)
    pooled = {
        group: pooled_fine_mapping(rows, arms, samples, level)
        for group, rows in units.items()
    }
    positive = positive_control(
        truth, scores, arms, fm_traits, group_of, config, samples
    )
    evaluable_ids = set(evaluable_loci(fm)["locus_id"])
    per_trait_fm = per_trait_fine_mapping(
        fm[fm["locus_id"].isin(evaluable_ids)], ["A0", *PRIMARY_ARMS]
    )
    ceiling = noise_ceiling(config, cp0, genes, magma, profiles, readout, hgnc)
    decision = decide(pooled, z_table, contrasts["C"], config)
    grid_max = max(config.scoring.ridge_lambda_grid)
    all_lams = [lam for arms_ in chosen.values() for v in arms_.values() for lam in v]
    results: dict[str, Any] = {
        "status": "week 2: measured arms only (A0, B, C); no predicted arm built",
        "features": feature_info,
        "z_metrics": json.loads(z_table.round(6).to_json(orient="records")),
        "gain_contrast_blood_minus_non_blood": contrasts,
        "fine_mapping_pooled": pooled,
        "fine_mapping_per_trait_descriptive": json.loads(
            per_trait_fm.round(6).to_json(orient="records")
        ),
        "post_hoc_exploratory": {
            "note": (
                "Added 2026-12-13 after the go/no-go 1 outcome; not part of the "
                "signed-off rule. chance_auprc is the AUPRC of a random ranking "
                "(share of positive genes). MAGMA_z ranks genes by their raw "
                "MAGMA z (positive control: can the test detect a known signal?)."
            ),
            "positive_control_magma_z": positive,
        },
        "noise_ceiling": ceiling,
        "ridge_lambda": {
            "fraction_at_grid_max": round(
                float(np.mean([lam == grid_max for lam in all_lams])), 4
            ),
            "per_trait": chosen,
        },
        "gonogo1": decision,
        "compute": {
            "cpu_seconds": round(time.process_time() - start_cpu, 1),
            "wall_seconds": round(time.perf_counter() - start_wall, 1),
            "peak_rss_mb": peak_rss_mb(),
        },
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    logger.info("Go/no-go 1: %s", decision["verdict"])
    return results


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point.

    Parameters
    ----------
    argv
        Arguments (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    run_week2(Week2Config.from_yaml(args.config))


if __name__ == "__main__":  # pragma: no cover
    main()
