# Analysis protocol

Working title: *What do single-cell foundation models buy you per GPU-hour? A
reproducible audit of perturbation prediction.*

This is an analysis protocol, not a pre-registration. Its phase-1 questions
were drafted before the first runs but were never frozen, and several
analysis choices were added or changed after results had been seen. Every
such change is listed with its commit in the change log at the end, and the
analyses it affects are labelled post hoc or exploratory in the results.

## Rules

- Questions, datasets, splits, gene selection, metrics and baselines are fixed
  in this document and in the committed YAML configs before any foundation
  model is scored on a test split (no foundation model has been fine-tuned or
  scored yet).
- A change after test results are seen requires a new experiment identifier
  and is reported as a deviation, together with the original result.
- Negative, inconclusive, failed and non-reproducing results are reported.
  They are not replaced by selected successes.
- Exploratory analyses are labelled exploratory and are not used as evidence
  for the questions below.

## Research questions (phase 1)

Status: drafted before the first runs, not frozen; see the change log.

- **Q1 Reproducibility.** Using released weights and the authors' published
  fine-tuning recipe, do we recover the perturbation-prediction numbers
  reported for each foundation model on the GEARS simulation split? A result
  reproduces if the published value lies inside our 95% bootstrap interval
  across seeds; otherwise the gap is reported with its probable causes.
- **Q2 Accuracy versus compute.** How does accuracy relate to GPU-hours
  (fine-tuning + inference), parameter count and fine-tuning budget, compared
  with the no-change, train-mean, additive and linear baselines, whose compute
  is measured on CPU? The primary comparison is each model against the best
  baseline per subgroup.

**Primary contrast (declared 2026-12-13, after the results were seen).** One
contrast is primary: `additive` minus GEARS, Pearson Δ on all genes, per
fit-set subgroup (`combo_fit_seen1`, `combo_fit_seen2`; `additive` is
undefined on `combo_fit_seen0` and `single_fit_seen0`), reported as the paired
mean difference with its 95% interval, win counts and the three per-seed
differences, next to the null references of Q3 (random ranking, oracle
ceiling). It makes Q2's per-subgroup comparison concrete for the one deep
model that was run. Every other comparison, metric and subgroup (including
`all_common`, GEARS' own subgroup labels and `combo_fit_seen0` with 12-14
pairs per split) is secondary or exploratory.
- **Q3 DEG calibration.** Do a model's predictions recover the genes that
  are differentially expressed in held-out cells, and, for models that
  generate cells, is the number of DE genes they imply calibrated to the
  number measured in held-out cells?
  - *Primary DE metric, all models:* DE recovery at matched size. The real DE
    set of each test perturbation is computed from real cells only (pdex
    Wilcoxon versus control, as in cell-eval, FDR < 0.05); its size `k` fixes
    how many genes of the prediction are scored. Genes are ranked by
    |predicted mean - control mean| and we report the fraction of the top `k`
    that are real DE genes (`de_overlap_at_k`, equal to recall at `k`) and the
    average precision of the full ranking (`de_average_precision`). The
    predicted DE count never enters, so mean-only baselines and cell-level
    models (scored on the pseudobulk of their cells) are compared on equal
    terms. Undefined when the real set is empty or the prediction has the
    same shift for every gene (`no_change`). Reference points on Norman split 1: a
    random ranking scores about 0.12 (both metrics, = k / n_genes); ranking
    by the true held-out pseudobulk shift scores 0.67 overlap and 0.78
    average precision (not 1, because the Wilcoxon test also weighs
    variance and detection rate).
  - *DE-count calibration, cell-level models only:* cell-eval's DE counts
    (`de_nsig_counts_pred` versus `de_nsig_counts_real`) and every cell-eval
    metric computed from the predicted cells' DE (overlap/precision at k, DE
    direction and rank agreement, DE p-value PR/ROC AUC). For mean-only
    predictors the cells are synthesised (see Metrics), so these numbers are
    set by the synthesis (on Norman, splits 1-3: 557-579 real DE genes per
    perturbation versus 0 for `no_change` and 913-3,794 for the other
    baselines' synthetic cells), not by the model. Results carry `cell_level_model` (false for all
    in-package baselines); reports show these metrics as `n/c` (not
    comparable) when it is false.

A null result (foundation models do not beat simple baselines per GPU-hour) is
a valid outcome.

## Data

scPerturb v1.4 (Zenodo 13350497): Norman 2019 (primary), Replogle 2022 RPE1
and K562 essential (secondary). Files are verified by MD5. Harmonisation,
normalisation (`log1p(normalize_total 1e4)`) and label conventions are
described in [docs/DATASETS.md](docs/DATASETS.md). No cells are removed beyond
the scPerturb "filtered" release.

## Splits

The GEARS `simulation` split (`PertData.prepare_split(split="simulation",
seed=1, train_gene_set_size=0.75, combo_seen2_train_frac=0.75)`) is
re-implemented in `sc_fm_bench.tasks.split_gears` with identical sampling
logic and RNG calls. Test perturbations fall into four subgroups:
`unseen_single`, `combo_seen0`, `combo_seen1`, `combo_seen2`. Train, val and
test perturbation sets are checked to be disjoint at runtime. Results are
always reported per subgroup as well as overall.

**Split fidelity.** With `split.gears_compat: true` (default) the split
equals, perturbation for perturbation, the split GEARS 0.1.2 computes on its
own copy of Norman 2019 (checked for seeds 1-5). This needs one symbol alias
(`RHOXF2` -> `RHOXF2BB`) and the exclusion of the six perturbations GEARS
drops because their genes are not in its GO perturbation graph (`IER5L`,
`IER5L+LYL1`, `KIAA1804`, `RHOXF2`, `RHOXF2+SET`, `RHOXF2+ZBTB25`). Excluded
perturbations are neither trained on nor evaluated. Details:
[docs/DATASETS.md](docs/DATASETS.md#split-fidelity-vs-gears).

**Seeds.** The Norman config uses `split.vary_with_seed: true` with seeds
1, 2, 3: each run seed is also the GEARS split seed, so intervals reflect
variation across splits, not only across stochastic fits. GEARS (Roohani et
al. 2024) reports means over five simulation splits (seeds 1-5); Ahlmann-Eltze
et al. (2025) use five seeds (1-5) for Norman, with their own random
double-perturbation split rather than the GEARS simulation split, and seeds
1-2 with the GEARS simulation split for the single-perturbation datasets.
Three is the minimum enforced by the config schema; seeds 4-5 can be added
for direct comparison with GEARS.

**Fitting data (`fit_on`).** Headline results use `fit_on: train`: every
model fits on the GEARS train perturbations only, the set GEARS itself trains
on. Val may be used only for early stopping and model or checkpoint
selection (GEARS selects its epoch on val; the in-package baselines have no
hyperparameters to select). The test perturbations are never used for
fitting, early stopping, selection or tuning. Models report in their sidecar
whether they used val. Every in-package predictor, including the additive
model's lookup of seen single perturbations, and the Systema perturbed
centroid use only the fit set. `fit_on: train_val` (baselines fitted on train
+ val, the setting of the first runs) is kept as a sensitivity analysis
(`configs/*-trainval.yaml`); see the change log.

**Seen genes and fit set.** The GEARS subgroup labels are GEARS' own: a test
gene counts as seen when its single perturbation is in train *or* val
(`gears/data_utils.py` L157-164 at GEARS commit f374e43: subgroups come from
the first split, before val is carved out). With `fit_on: train` some seen
genes therefore have no training single (Norman, seeds 1-3: 15 of 54
`combo_seen2` and 14 of 146 `combo_seen1` test pairs). Each per-perturbation
result stores `fit_seen`, the number of target genes with a single in the fit
set, and the primary subgroups are these fit-set groups (`report --by
fit_seen`: `combo_fit_seen0/1/2`, `single_fit_seen0`). GEARS' labels are kept
as a secondary grouping for comparison with the literature.

## Gene selection

`n_hvg` (default 5,000) genes are selected per split from **training cells
only** (control + train perturbations), always including perturbation target
genes present in the data. The same genes are used by every model.

## Baselines

`no_change` (control mean), `train_mean` (mean of training pseudobulks
including control), `additive` (control + sum of single-gene deltas) and
`linear` (bilinear ridge model with PCA gene/perturbation embeddings), ported
from Ahlmann-Eltze, Huber & Anders (Nat Methods 2025); deviations are listed
in the predictor docstrings. `additive_fallback` (added 2026-12-13, post hoc)
uses the `train_mean` change for a gene without a training single, so that an
additive prediction is defined on every test perturbation.

**Linear baseline audit.** On Norman, `linear` scores below `train_mean` on
unseen singles. An audit against the authors' R code found no porting bug
(details in the `sc_fm_bench.models.predictors` module docstring). Like the R
reference, the gene PCA is not centred per gene, so its first component
tracks expression level; a few unseen CRISPRa targets that are highly
expressed in control (CKS1B, SET, NCL) are extrapolated with the wrong sign
and drive the mean gap (the per-perturbation median difference is about
-0.02). The paper does not run the linear model on Norman singles; on its
single-perturbation datasets it reports linear within about 0.03 of the mean
baseline. We keep the paper's `ridge_penalty = 0.1` for fidelity;
`ridge_penalty = 100` closes the gap (sensitivity analysis, not used for
reported results). The paper fits on train only, as our headline runs do
(`fit_on: train`); the first runs fitted on train + val, and on Norman seed 1
that changed the linear unseen-single mean by less than 0.02.

## Metrics

Computed per held-out perturbation on pseudobulk (mean) profiles, then
averaged per subgroup:

- Pearson correlation of deltas versus the control mean, on all genes
  (`pearson_delta`) and on the top-20 DE genes (`pearson_delta_top20de`);
- MSE on all genes and on the top-20 DE genes;
- Systema metrics: Pearson delta against the perturbed centroid (mean of
  training perturbation profiles), all genes and top-20 DE genes, and centroid
  accuracy (how often a prediction is closer to its own ground truth than to
  other held-out perturbations);
- DE recovery at matched size (`de_overlap_at_k`, `de_average_precision`;
  see Q3), the primary DE metric for every model;
- cell-eval metrics (`MetricsEvaluator`, profile `full`) on cell-level
  predictions, including DE overlap, DE count and discrimination metrics.
  Mean-only predictors are expanded to cells by shifting resampled control
  cells by the predicted delta, so cell-to-cell noise is identical across
  models; their predicted-DE metrics are not comparable (see Q3).

The real-cell DE table (control plus test cells of a split) does not depend
on the model. It is computed once per split and cached next to the prepared
data (`cell_eval_real_de.csv`, with a sidecar recording cell-eval/pdex
versions, cells per perturbation and genes); DE recovery and cell-eval both
read it.

**DE genes used for evaluation** are the top 20 genes by absolute Welch
t-statistic of held-out ground-truth cells versus control cells (the GEARS
convention). They depend only on held-out data, are identical for every
model, and are used only to weight evaluation, never for training, gene
selection or model selection. This replaces the earlier rule of selecting DE
genes from training data. The reason is comparability: GEARS, Ahlmann-Eltze et
al. and Systema all report top-20 DE metrics defined this way, and Q1 requires
the same definition. Because no model sees these gene sets, using them does
not leak test information into any model.

## Uncertainty

Every comparison uses at least three run seeds. The reported value is the
unweighted mean of the per-seed means. Intervals are 95% percentile intervals
from a bootstrap over test perturbations, resampled within each split seed
(10,000 resamples); they describe the test perturbations of the observed
splits, not training variability (GEARS was trained once per split) or other
splits. Model comparisons are paired per perturbation (A − B, same
bootstrap) with win counts and the three per-seed differences. Because
perturbations share target genes, a bootstrap that resamples target genes is
reported as a sensitivity analysis for the main comparisons. The min-max range
of the per-seed means is available as `--interval seed_range`; with three
seeds a bootstrap over seeds is about that range, not a 95% interval.
Undefined metrics (for example Pearson correlation of a constant `no_change`
prediction) stay missing and are shown as such; subgroup means are over
defined values only and the number of defined values is stored (`n_defined`)
and shown as `(k/n)` in reports. Subgroups with fewer than 15 perturbations
per split are described, not tested.

Because skipping undefined values can make predictors average over different
perturbations, reports add an `all_common` row (secondary): per dataset, split
type, fit set, split seed and metric, the mean over the perturbations where
*every* predictor with at least one defined value is defined. A predictor with
no defined value at all (e.g. Pearson delta of `no_change`) is shown as
missing there and does not shrink the common set. With `additive` loaded,
this is the set where `additive` is defined, which favours it; its size also
differs by metric. Primary comparisons are per subgroup.

Each `run` or `evaluate` call writes to a new directory
`results/<dataset>/<run id>/<predictor>/`, with run id
`<UTC timestamp>_<config hash>`; files are never overwritten. When several
runs of the same configuration, predictor, seed and split seed are present,
reports use the newest one. Reports refuse results that mix split types or
fit sets, or contain one predictor from several configurations, unless
`--allow-mixed` is given (then each setting gets its own table).

## Compute reporting (mandatory)

Every result records: wall-clock fit and predict time, peak resident memory,
device, package versions, Python version, platform and git commit. External
models must also supply GPU-hours, parameter count, fine-tuning budget and the
weight revision (see [docs/PREDICTION_CONTRACT.md](docs/PREDICTION_CONTRACT.md));
a model without GPU-hours is excluded from Q2 and reported as such.

## Roadmap

- Phase 1: this protocol (perturbation prediction).
- Phase 2: genetics-oriented evaluation, closed with a no-go
  ([docs/PROTOCOL_phase2.md](docs/PROTOCOL_phase2.md)).

## Reporting

For every dataset x model, report completed and failed runs, resource
limits, deviations from published recipes and from this protocol, dataset
versions, gene counts and split composition.

## Change log

Dated changes to the analysis after work on phase 1 started (2026-12-09).
"Kept runs" are the run directories under `results/`; earlier runs from
uncommitted trees were not kept, so no change can be shown to precede every
result.

| Date | Commit | Change | Relative to results |
|---|---|---|---|
| 2026-12-09 | 5d4f602 | Systema Pearson Δ and centroid accuracy added | before the first kept run (`20261209T165205Z`) |
| 2026-12-09 | a018cb4 | `all_common` row added; GEARS split matched exactly; split varies with the seed | before the first kept run |
| 2026-12-09 | 8867d15 | DE recovery at matched size (`de_overlap_at_k`, `de_average_precision`) becomes the primary DE metric; predicted-cell DE counts flagged `n/c` for mean-only models | **after** the first kept run `20261209T165205Z` |
| 2026-12-11 | 0c839c8 | Headline baselines fit on GEARS train only (`fit_on: train`); train + val kept as a sensitivity analysis | after the GEARS and baseline results with train + val |
| 2026-12-11 | 517c663 | Intervals: perturbation-level bootstrap within split seeds replaces the bootstrap over 3 seeds; paired `compare` | after results |
| 2026-12-13 | f49d50a | Reports keep split types and fit sets apart (results record `fit_on`) | after results; fixes mixed reports, numbers of the cited runs unchanged |
| 2026-12-13 | 4064fe1 | `additive_fallback` predictor | post hoc |
| 2026-12-13 | 01b20fa | `fit_seen` per perturbation; fit-set subgroups become the primary grouping | post hoc |
| 2026-12-13 | 20dbb55 | Per-seed differences and gene-level bootstrap in `compare` | post hoc |
| 2026-12-13 | this document | Primary contrast declared (additive − GEARS, Pearson Δ, per fit-set subgroup) | post hoc |
