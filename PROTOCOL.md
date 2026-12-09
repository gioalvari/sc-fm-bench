# Pre-registration protocol

## Question and hypotheses

The primary question is whether fixed, documented single-cell foundation-model
embeddings improve downstream generalization over transparent baselines when no
biological unit is shared between train and test data.

- **H1 annotation:** at least one foundation model exceeds the best baseline on
  macro-F1 and balanced accuracy in donor-/study-held-out evaluation.
- **H2 integration:** at least one foundation model improves biological
  separation (ARI, NMI, silhouette) without omitting batch-mixing measures once
  iLISI and kBET are available.
- **H3 perturbation:** at least one foundation model improves Pearson
  correlation of expression deltas and lowers MSE on the top-20 DE genes for
  perturbations unseen during fitting.

A null or negative outcome is a valid result. No hypothesis is confirmed by
within-cell random splits, a single seed, or selective dataset reporting.

## Data, splitting, and leakage controls

Annotation uses donor identifiers where available, otherwise study identifiers.
Cells are never randomly split independently. All preprocessing steps that fit
statistics (HVG selection, scaling, PCA, feature vocabulary selection) are fit
on each training fold only and then applied to its test fold. The split helper
checks that grouping values are disjoint and raises on leakage.

Integration split definitions are dataset-specific and must be committed before
the first result. They should hold out an entire study or batch when that is
compatible with the scientific question. Perturbation studies use Norman and
Replogle data with whole perturbation labels held out. Combination perturbations
must not be evaluated with constituent effects learned from their test cells.

## Comparators and model control

Annotation comparators are HVG + logistic regression, PCA + classifier, and
scVI. Integration comparators are PCA and scVI. Perturbation comparators are a
control-mean predictor and an additive single-effect predictor. Every
foundation-model run records upstream repository commit, model revision, weight
checksum, input gene mapping, tokenizer/version, normalization, model mode, and
any fine-tuning. Weights and preprocessing cannot change after inspecting a test
comparison without registering a new experiment identifier.

## Metrics and uncertainty

Annotation reports macro-F1 and balanced accuracy. Integration reports ARI,
NMI, and silhouette now; iLISI and kBET remain explicitly unavailable until
implemented. Perturbation reports Pearson correlation on expression deltas from
matched controls and MSE restricted to the top 20 DE genes selected from
training data or a pre-declared external reference, never from test labels.

Each planned comparison uses 3--5 independent seeds, preferably five. Reports
include all per-seed values, the arithmetic mean, and a 95% percentile bootstrap
confidence interval resampling independent runs rather than cells. Missing or
undefined metrics remain missing; they are not silently excluded.

## Reporting rules

Fine-tuned models consume the identical root-exported donor/study split as
baselines. Hyperparameters are frozen using validation donors only; test donors
remain untouched until final scoring. Results are reported if fine-tuning fails
to improve on, or loses to, simple baselines.

For every dataset/task/model combination, report completed runs, failed runs,
resource constraints, deviations, and negative results. State dataset versions,
QC filters, class/perturbation counts, excluded samples, split assignments, and
hardware. Exploratory analyses are labeled exploratory and are not presented as
confirmatory evidence for the registered hypotheses.
