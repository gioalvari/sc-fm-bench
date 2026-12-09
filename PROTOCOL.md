# Pre-registration protocol

Working title: *What do single-cell foundation models buy you per GPU-hour? A
reproducible audit of perturbation prediction.*

## Rules that do not change after results are seen

- Questions, datasets, splits, gene selection, metrics and baselines are fixed
  in this document and in the committed YAML configs before any foundation
  model is scored on a test split.
- A change after test results are seen requires a new experiment identifier
  and is reported as a deviation, together with the original result.
- Negative, inconclusive, failed and non-reproducing results are reported.
  They are not replaced by selected successes.
- Exploratory analyses are labelled exploratory and are not used as evidence
  for the questions below.

## Research questions (Draft, phase 1)

Status: draft. These questions are not yet frozen; the rules above apply from
the moment they are.

- **Q1 Reproducibility.** Using released weights and the authors' published
  fine-tuning recipe, do we recover the perturbation-prediction numbers
  reported for each foundation model on the GEARS simulation split? A result
  reproduces if the published value lies inside our 95% bootstrap interval
  across seeds; otherwise the gap is reported with its probable causes.
- **Q2 Accuracy versus compute.** How does accuracy relate to GPU-hours
  (fine-tuning + inference), parameter count and fine-tuning budget, compared
  with the no-change, train-mean, additive and linear baselines, whose compute
  is measured on CPU? The primary comparison is each model against the best
  baseline per GEARS subgroup.
- **Q3 DEG calibration.** Is the number of differentially expressed genes
  implied by a model's predictions (predicted versus control) calibrated to
  the number measured in held-out cells (real versus control)? Measured with
  cell-eval's DE counts (`de_nsig_counts_pred` versus `de_nsig_counts_real`)
  and DE overlap/recall metrics on cell-level predictions. For mean-only
  predictors these counts come from synthesised cells (see Metrics) and depend
  on the number of synthetic cells; this is a known limitation of Q3 for
  mean-only baselines.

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

**Fitting data (`fit_on`).** By default (`fit_on: train_val`) every model,
foundation models included, may fit on the GEARS train + val perturbations.
Val may additionally be used for early stopping and model or checkpoint
selection. The test perturbations are never used for fitting, early
stopping, selection or tuning. Models report in their sidecar whether they
used val for early stopping/selection, refit on train + val, or both.
In-package baselines have no tuned hyperparameters and are fitted directly on
train + val. `fit_on: train` restricts fitting to the GEARS train set.

## Gene selection

`n_hvg` (default 5,000) genes are selected per split from **training cells
only** (control + train perturbations), always including perturbation target
genes present in the data. The same genes are used by every model.

## Baselines

`no_change` (control mean), `train_mean` (mean of training pseudobulks
including control), `additive` (control + sum of single-gene deltas) and
`linear` (bilinear ridge model with PCA gene/perturbation embeddings), ported
from Ahlmann-Eltze, Huber & Anders (Nat Methods 2025); deviations are listed
in the predictor docstrings.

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
- cell-eval metrics (`MetricsEvaluator`, profile `full`) on cell-level
  predictions, including DE overlap, DE count and discrimination metrics.
  Mean-only predictors are expanded to cells by shifting resampled control
  cells by the predicted delta, so cell-to-cell noise is identical across
  models.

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

Every comparison uses at least three run seeds. Reports give the per-seed
values, their mean and a 95% percentile bootstrap interval that resamples
seeds (not cells or perturbations). Undefined metrics (for example Pearson
correlation of a constant `no_change` prediction) stay missing and are shown
as such; subgroup means are over defined values only and the number of
defined values is stored (`n_defined`) and shown as `(k/n)` in reports.

Because skipping undefined values can make predictors average over different
perturbations, reports add an `all_common` row: per dataset, split seed and
metric, the mean over the perturbations where *every* predictor with at least
one defined value is defined. A predictor with no defined value at all (e.g.
Pearson delta of `no_change`) is shown as missing there and does not shrink
the common set. Comparisons between predictors use `all_common`.

Each `run` or `evaluate` call writes to a new directory
`results/<dataset>/<run id>/<predictor>/`, with run id
`<UTC timestamp>_<config hash>`; files are never overwritten. When several
runs of the same (dataset, predictor, seed, split seed) are present, reports
use the newest one.

## Compute reporting (mandatory)

Every result records: wall-clock fit and predict time, peak resident memory,
device, package versions, Python version, platform and git commit. External
models must also supply GPU-hours, parameter count, fine-tuning budget and the
weight revision (see [docs/PREDICTION_CONTRACT.md](docs/PREDICTION_CONTRACT.md));
a model without GPU-hours is excluded from Q2 and reported as such.

## Roadmap

- Phase 1: this protocol (perturbation prediction).
- Phase 2: genetics-oriented evaluation (in design). It will get its own
  pre-registered questions before any analysis.

## Reporting

For every dataset x model, report completed and failed runs, resource
limits, deviations from published recipes and from this protocol, dataset
versions, gene counts and split composition.
