# sc-fm-bench

**Do deep perturbation models beat simple baselines, and at what compute
cost? A reproducible audit on Norman 2019.**

Giordano Alvari · version 0.2.0 (2026-12-13) ·
[write-up](docs/blog/2026-12-perturbation-audit.md) ·
[full results](docs/RESULTS.md) · [methods](docs/METHODS.md) ·
[protocol](PROTOCOL.md)

---

## Abstract

Deep learning models, including single-cell foundation models, are proposed
for predicting how a cell's transcriptome responds to a genetic perturbation.
Recent benchmarks report that they do not beat simple baselines, but they
rarely report what the deep models cost to run. We built a harness that scores
every predictor on the same split with the same metric code and records CPU
time, parameters, code commit and package versions for every run. On the
Norman et al. 2019 CRISPRa screen (K562 cells), we reproduced the GEARS
simulation split exactly and compared GEARS with simple baselines and with
linear models built on pretrained scGPT embeddings, all fitted on the same
training perturbations. On gene pairs with at least one gene whose single
perturbation is in the training set, a training-free **additive** baseline
(control plus the two single-gene effects) had a higher Pearson Δ than GEARS:
+0.234 [95% CI +0.198, +0.277] when both genes were in training (39 of 39
pairs better) and +0.094 [+0.054, +0.132] when one was. It is not defined
elsewhere; scoring those cases as 0 makes it worse than GEARS on the full
test set, while a variant that uses the mean training effect for missing genes
is better than GEARS on the full set (+0.132 [+0.118, +0.147]). GEARS took
17.0-17.6 CPU hours per split; the additive model under 0.04 CPU seconds.
GEARS had the lowest top-20-DE error of all models except the post hoc
additive variant, and beat the trained linear model and the training mean on
4 of 7 metrics. We also
reproduced the published baseline numbers of Ahlmann-Eltze et al. (Nat
Methods 2025) exactly, per perturbation. A follow-up on GWAS gene
prioritisation with measured knockdown profiles was stopped by its go/no-go
rule; a positive control added afterwards shows the decisive test had little
power, so that result is inconclusive.

## 1. Introduction

**The problem.** A perturbation-prediction model takes a gene, or a pair of
genes, that is knocked down or switched on and predicts the resulting change
in expression of thousands of genes. If such models worked, they could screen
perturbations in silico before running expensive Perturb-seq experiments.
GEARS (a graph neural network) and fine-tuned foundation models such as scGPT
and scFoundation were proposed for this task.

**What is already known.** Ahlmann-Eltze, Huber and Anders (Nat Methods 2025)
showed that none of these models beat an additive or linear baseline on
gene pairs. Systema (Nat Biotechnol 2025) showed that common metrics reward
predicting the average perturbation effect, which a model can do without
learning anything gene-specific.

**What this repository adds.** Accuracy alone does not tell a team whether a
model is worth running. This audit asks three questions about the same
models, on one shared harness:

1. **Reproducibility.** Can published numbers be reproduced from the released
   code and data?
2. **Accuracy versus compute.** How much accuracy does each model buy per
   CPU/GPU hour, compared with baselines that cost almost nothing?
3. **DE recovery.** Do predictions recover the genes that are differentially
   expressed (DE) in held-out cells?

The questions were drafted in [PROTOCOL.md](PROTOCOL.md) before the first
runs but were not frozen. Several analysis choices were made after results
were seen (training set of the baselines, intervals, fit-set subgroups, the
primary contrast); the protocol's change log lists each with its commit.

## 2. Methods

Full definitions and formulas are in [docs/METHODS.md](docs/METHODS.md).

**Data.** Norman et al. 2019 from scPerturb (Zenodo 13350497, CC BY 4.0):
111,445 cells, 11,855 controls, 105 single-gene and 131 gene-pair CRISPRa
perturbations. Counts are normalised to 10,000 per cell and log-transformed.
The 5,000 most variable genes are chosen on training cells only, plus every
perturbed gene. Facts about each dataset are in
[docs/DATASETS.md](docs/DATASETS.md).

**Splits.** Two protocols:

- *GEARS simulation split* (main protocol). Re-implemented and checked against
  the GEARS sampling code; it matches GEARS' own split for seeds 1-5. 3 split
  seeds, 97-106 test perturbations per split (303 in total). Every model is
  fitted on the train perturbations only; GEARS uses validation to pick its
  epoch. Test perturbations are grouped by how many of their genes have a
  single perturbation in the training set: pairs with 0, 1 or 2 such genes
  (`combo_fit_seen0/1/2`; 39, 147 and 39 over the three splits) and single
  genes not in training (`single_fit_seen0`; 78). GEARS' own subgroup labels
  also count validation singles as seen; they are reported as a secondary
  grouping.
- *Ahlmann-Eltze double-perturbation protocol*. All singles and half of the
  pairs for training, the other pairs held out; L2 and Pearson Δ on the 1,000
  genes most expressed in controls. 5 split seeds, on the paper's own copy of
  the data and on the scPerturb copy.

**Predictors.**

| Predictor | What it predicts | Training |
|---|---|---|
| `no_change` | the control mean | none |
| `train_mean` | control + mean effect of the training perturbations | none |
| `additive` | control + effect of gene A + effect of gene B (0 for a gene without a training single) | none |
| `additive_fallback` | as `additive`, with the `train_mean` effect for a gene without a training single (added after the results, not a published model) | none |
| `linear` | ridge regression on PCA gene and perturbation embeddings (port of Ahlmann-Eltze's R code) | under 0.2 CPU s |
| `linear_scgpt_gene` / `_pert` / `_both` | `linear` with pretrained scGPT embeddings for genes, perturbations or both | under 0.6 CPU s |
| GEARS | graph neural network, default settings, 20 epochs, separate environment ([models/gears](models/gears/README.md)) | 17.0-17.6 CPU h |

A scGPT fine-tuning runner is included ([models/scgpt](models/scgpt/README.md))
but was not run: the estimate is 50-67 hours per seed on a laptop GPU.

**Metrics.**

- *Pearson Δ*: correlation between predicted and measured change from control,
  over all genes and over the 20 most DE genes.
- *Top-20-DE MSE*: mean squared error on the 20 most DE genes.
- *Systema Pearson Δ*: Pearson Δ measured from the average perturbed profile
  instead of the control, so that predicting the average effect scores no
  better than predicting no change.
- *Centroid accuracy* (Systema): whether the prediction is closer to its own
  measured profile than to other test perturbations'.
- *DE recovery*: overlap and average precision between the most-changed
  predicted genes and the DE genes in held-out cells (FDR < 0.05). Random
  ranking scores about 0.12, ranking by the true held-out change about 0.67
  (overlap) and 0.78 (average precision).
- *cell-eval* metrics (Arc Institute) on cell-level predictions.

DE genes used for scoring come from held-out cells versus controls, the same
for every model, and are never used for training.

**Primary contrast and statistics.** One contrast is primary: `additive`
minus GEARS, Pearson Δ, per fit-set subgroup. It was declared after the
results were seen (it makes the per-subgroup comparison of the protocol's
Q2 concrete); everything else is secondary or exploratory. Values are the
unweighted mean of the three per-split means. Comparisons are paired per
perturbation; we report the mean difference, a 95% interval from a bootstrap
over test perturbations within split seeds, win counts and the three per-seed
differences. These intervals describe the test perturbations of the three
observed splits, not training variability (GEARS was trained once per split).
Because perturbations share genes, a bootstrap over target genes is reported
as a sensitivity analysis. Undefined values (a Pearson correlation of a zero
predicted change) stay missing; `all_common`, the set where every predictor is
defined, is a secondary summary that favours `additive`.

**Compute.** Every run records fit and predict CPU time (user + system, all
threads), peak memory, device, parameters, code commit and package versions.
All runs used an Apple arm64 laptop, CPU only.

## 3. Results

All numbers come from clean reruns at commit `0f6599b`
([docs/RESULTS.md](docs/RESULTS.md) lists the run directories).

### 3.1 On pairs with a gene seen in training, additive beats GEARS

![Pearson delta per fit-set subgroup](docs/figures/subgroups.png)

*Pearson Δ by number of genes whose single perturbation is in the training
set. Mean of 3 split seeds, 95% bootstrap intervals over perturbations.*

Primary contrast, `additive` − GEARS, Pearson Δ:

| Subgroup | n pairs | additive | GEARS | difference [95% CI] | per seed | additive better / GEARS better |
|---|---:|---:|---:|---|---|---|
| pair, both genes in training | 39 | 0.931 | 0.697 | +0.234 [+0.198, +0.277] | +0.314 / +0.251 / +0.136 | 39 / 0 |
| pair, one gene in training | 147 | 0.695 | 0.602 | +0.094 [+0.054, +0.132] | +0.070 / +0.100 / +0.112 | 120 / 27 |
| pair, no gene in training | 39 | n/d | 0.555 | – | – | – |
| single gene, not in training | 78 | n/d | 0.472 | – | – | – |

*n/d: not defined (`additive` predicts no change). Resampling target genes
instead of perturbations widens the intervals to [+0.175, +0.329] and
[+0.009, +0.173].*

The advantage depends on the training set containing the singles. On all 303
test perturbations:

| Pearson Δ, all test perturbations | A | GEARS | A − GEARS [95% CI] |
|---|---:|---:|---|
| `additive`, undefined values scored as 0 | 0.458 | 0.574 | −0.115 [−0.158, −0.072] |
| `additive_fallback` (mean effect for genes without a training single) | 0.706 | 0.574 | +0.132 [+0.118, +0.147] |
| `additive`, only the 186 pairs where it is defined (`all_common`) | 0.747 | 0.620 | +0.127 [+0.092, +0.159] |

On perturbations with no gene in training, `additive_fallback` is the
training mean (or twice its effect for a pair), so there it says nothing
beyond `train_mean`.

### 3.2 What GEARS does better, and what it costs

![Pearson delta against CPU seconds per seed, log scale](docs/figures/accuracy_vs_compute.png)

*Pearson Δ on all 303 test perturbations against fit + predict CPU time per
seed (log scale). Plain `additive` is not shown (undefined on 117 of them).*

All test perturbations (303; 186 for `additive` on the Pearson and DE
columns):

| Predictor | Pearson Δ | top-20-DE Pearson Δ | top-20-DE MSE | Systema Pearson Δ | centroid acc. | DE AP | CPU per seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `additive` | 0.747 (186) | 0.769 (186) | 0.165 | 0.364 | 0.725 | 0.598 (186) | 0.003-0.039 s |
| `additive_fallback` | 0.706 | 0.667 | 0.117 | 0.451 | 0.772 | 0.577 | 0.004-0.051 s |
| GEARS | 0.574 | 0.630 | 0.141 | 0.264 | 0.685 | 0.466 | 17.0-17.6 h |
| linear + scGPT pert. emb. | 0.620 | 0.619 | 0.156 | 0.353 | 0.720 | 0.537 | 0.13-0.38 s |
| linear + scGPT both emb. | 0.581 | 0.661 | 0.208 | 0.191 | 0.581 | 0.464 | 0.14-0.30 s |
| `linear` | 0.585 | 0.568 | 0.200 | 0.177 | 0.594 | 0.546 | 0.01-0.17 s |
| linear + scGPT gene emb. | 0.568 | 0.570 | 0.229 | 0.051 | 0.529 | 0.496 | 0.15-0.60 s |
| `train_mean` | 0.592 | 0.545 | 0.229 | −0.094 | 0.500 | 0.543 | 0.002 s |
| `no_change` | n/d | n/d | 0.306 | −0.094 | 0.500 | n/d | 0.001 s |

GEARS has the lowest top-20-DE MSE of every arm except the post hoc
`additive_fallback`. Against the trained `linear` model and `train_mean` it
is better on 4 of 7 metrics (top-20-DE MSE, top-20-DE Pearson Δ, Systema
Pearson Δ, centroid accuracy; all paired intervals exclude 0) and worse on DE
recovery; on Pearson Δ over all genes it is level with `linear` and slightly
below `train_mean` (−0.019 [−0.036, −0.000]). The linear model with scGPT
perturbation embeddings is better than GEARS on Pearson Δ, Systema Pearson Δ,
centroid accuracy and DE recovery, level on top-20-DE Pearson Δ and worse on
top-20-DE MSE. GEARS recovers fewer held-out DE genes than every baseline
with a defined value.

GEARS used 61,300-63,500 CPU seconds per split (whole runner process, the 3
splits trained in parallel). `additive` needed 0.003-0.039 CPU s for fit and
predict (CPU times this small are noisy), so GEARS used roughly 1.6 million
times more; counting the 18 CPU s every baseline needs to prepare a split, the
ratio is about 3,400.

### 3.3 Unseen single genes: the mean is hard to beat on Pearson Δ only

For the 26 single genes per split that are not in training, no model beats
`train_mean` on Pearson Δ over all genes (0.552; GEARS 0.472, difference
−0.079 [−0.104, −0.053]). On other metrics it is beaten: GEARS is better on
top-20-DE Pearson Δ (+0.072 [+0.016, +0.131]) and centroid accuracy (+0.041
[+0.017, +0.068]). An audit of `linear` against the authors' R code found no
bug behind its low unseen-single score: a few highly expressed targets (CKS1B,
SET, NCL) are extrapolated with the wrong sign.

### 3.4 Pretrained scGPT embeddings help only as perturbation features

Using scGPT gene embeddings inside the linear model, as in Ahlmann-Eltze et
al., gives no gain (Pearson Δ 0.568 against 0.585 for `linear`). Using them to
describe the perturbed gene gives the best non-additive model on pairs with
both genes in training (0.829, `additive` 0.931). With embeddings on both
sides the top-20-DE Pearson Δ is the highest of the non-additive models, but
DE recovery is level with or below GEARS.

### 3.5 Published baselines reproduce exactly

![Published vs rerun L2 for no_change and additive](docs/figures/ahlmann_eltze_reproduction.png)

*Ahlmann-Eltze protocol, held-out test pairs, L2 (lower is better), mean ± SD
over 5 split seeds. GEARS and scGPT are published values, not rerun.*

On the paper's data copy and splits, `additive` scores L2 2.795 and Pearson Δ
0.892, and `no_change` L2 5.828, equal to the published values (rerun at
`0f6599b`). Per perturbation, both agree with the paper's Source Data on all
310 (seed, pair) values to within 8 × 10⁻⁶. The scPerturb copy of the same
experiment gives 7-8% lower L2 (more control cells, different top-1,000
genes). For reference, the paper reports GEARS at L2 4.114 / Pearson Δ 0.647
and scGPT at 4.726 / 0.541.

### 3.6 Follow-up: knockdown profiles and GWAS genes (no-go, inconclusive)

If predicted profiles are to help genetics, the measured profiles they imitate
must help first. We described each gene by its measured knockdown profile in
the Replogle 2022 K562 genome-wide screen (PCA, 50 components), fitted a ridge
model to gene-level MAGMA z, and asked whether this ranks fine-mapped causal
genes at blood-trait GWAS loci better than gene covariates. The go/no-go rule
was committed in git (5de2642, 2026-12-11) before any score was computed. The
profiles did not change locus rankings relative to covariates (pooled
erythroid and megakaryocyte loci: ΔAUPRC −0.0003, 95% CI [−0.0112, 0.0011]),
so predicted profiles were not tested. A positive control added afterwards
shows the test's limit: ranking genes by the raw MAGMA z roughly doubles the
AUPRC there (0.164 against 0.082 for covariates, chance 0.085), but its
interval also includes 0 (+0.083 [−0.011, 0.197]). The test could not detect
even that signal, so the result is inconclusive for the broader question.
Details: [docs/PHASE2_NOTE.md](docs/PHASE2_NOTE.md).

## 4. Discussion

On Norman 2019, the additive baseline is more accurate than GEARS whenever at
least one gene of a pair has a single perturbation in the training data, at
almost no cost. Where it has nothing to add, the mean training effect is as
good as any model on Pearson Δ, and GEARS is better on some other metrics.
GEARS' clearest advantage over the trained linear models and the mean is a
lower error on the most changed genes. For a team deciding what to run, a
simple baseline should be the first comparison, and compute cost should be
reported next to accuracy.

**Limitations.**

- **One dataset, one cell line.** Only Norman 2019 (K562, CRISPRa) has been
  run. Replogle K562 and RPE1 are registered but not run.
- **No fine-tuned foundation model.** scGPT enters only through its pretrained
  embeddings; the fine-tuning runner is ready but was not run (no GPU). So the
  question "what does a foundation model buy per GPU hour" is answered here
  only for GEARS and for embedding-based linear models.
- **Small subgroups and one training run.** 3 split seeds; 26 unseen single
  genes and 9-15 pairs with both genes in training per split; GEARS was
  trained once per split. Intervals cover the choice of test perturbations
  within these splits, not training variability; resampling genes instead of
  perturbations widens them, and some secondary differences (for example
  `additive`'s higher top-20-DE MSE than GEARS) are no longer significant.
- **Post hoc choices.** The fit-set subgroups, `additive_fallback`, the
  gene-level bootstrap and the primary contrast were defined after the results
  were seen. GEARS ran with default settings on a laptop CPU; its learning
  rate halves every epoch, and on seed 1 its selection rule kept the epoch-1
  model.
- **Data differences.** GEARS' own copy of Norman has 91,205 cells after a
  different QC; our split matches GEARS' but per-perturbation profiles differ.
- **Compute is CPU time on one laptop.** GPU hours for external models are
  self-reported; baseline CPU times below 0.1 s are noisy.

More caveats, including metric edge cases and how peak memory is measured,
are in [docs/RESULTS.md](docs/RESULTS.md).

**Next steps.** Fine-tune scGPT on a cloud GPU (estimated 3-5 A100 hours per
seed), run GEARS on the Ahlmann-Eltze protocol, and add Replogle K562 and
RPE1 single-gene screens.

## 5. Reproducing the results

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
make install                                   # uv sync --extra dev --extra eval
uv run scfmbench download norman2019           # ~700 MB into ./data/raw
uv run scfmbench run --config configs/norman2019-baselines.yaml
uv run scfmbench report results/norman2019/<run id> --by fit_seen
```

The baseline run takes about 7 minutes and 13 GB of memory on a laptop. Each
run writes one JSON result and one per-perturbation parquet file per seed
under `results/<dataset>/<run id>/<predictor>/`; runs never overwrite each
other, and `report` refuses to mix fit sets or split types unless
`--allow-mixed` is given. `scripts/run_v020.sh` reruns every v0.2.0 result
from a clean tree (GEARS predictions and scGPT embeddings must exist first).
`configs/synthetic-smoke.yaml` runs in seconds on synthetic data. The run
directories behind every number are listed in
[docs/figures/runs.json](docs/figures/runs.json); `make results-tarball`
packages them (result JSONs and per-perturbation tables), and `make figures
RESULTS_ROOT=<extracted folder>/results` redraws the figures from it.
[docs/figures/figure_data.csv](docs/figures/figure_data.csv) holds every
plotted value.

**Adding a model.** Deep models run in their own environments and exchange
files with the harness:

1. `scfmbench prepare --config <yaml>` (or `export-split --seed <s>`) writes
   the cells, genes and split.
2. The model trains on train (and optionally validation) cells and writes
   predictions for every test perturbation, plus a JSON file with its compute
   cost.
3. `scfmbench evaluate --config <yaml> --predictions <h5ad> --compute <json>
   --name <model>` scores it with the same code as the baselines.

The file format is in
[docs/PREDICTION_CONTRACT.md](docs/PREDICTION_CONTRACT.md); GEARS and scGPT
runners are in [models/](models/).

**Development.** `make check` runs ruff and mypy; `make full` adds pytest with
branch coverage of at least 80%. Tests that need network access are marked
`network` and skipped by default.

## Repository map

| Path | Contents |
|---|---|
| `src/sc_fm_bench/` | data, splits, predictors, metrics, runner, CLI (`scfmbench`) |
| `src/sc_fm_bench/genetics/` | follow-up study on GWAS gene prioritisation |
| `models/gears`, `models/scgpt` | external model runners, each with its own environment |
| `configs/` | run configurations |
| `scripts/run_v020.sh` | reruns every v0.2.0 result from a clean tree |
| `docs/METHODS.md` | definitions and formulas |
| `docs/RESULTS.md` | all numbers, run directories, compute, caveats |
| `docs/DATASETS.md` | dataset facts and label harmonisation |
| `PROTOCOL.md`, `docs/PROTOCOL_phase2.md` | analysis protocols with dated change logs |
| `docs/PHASE2_NOTE.md` | the genetics follow-up (no-go, partly inconclusive) |

An earlier multi-task scaffold (cell annotation and integration) is kept in
the git tag `v0-multitask-wip`.

## References

1. Norman TM, et al. Exploring genetic interaction manifolds constructed from
   rich single-cell phenotypes. *Science* 2019;365:786-793.
   doi:10.1126/science.aax4438
2. Roohani Y, Huang K, Leskovec J. Predicting transcriptional outcomes of
   novel multigene perturbations with GEARS. *Nat Biotechnol*
   2024;42:927-935. doi:10.1038/s41587-023-01905-6
3. Cui H, et al. scGPT: toward building a foundation model for single-cell
   multi-omics using generative AI. *Nat Methods* 2024;21:1470-1480.
   doi:10.1038/s41592-024-02201-0
4. Ahlmann-Eltze C, Huber W, Anders S. Deep-learning-based gene perturbation
   effect prediction does not yet outperform simple linear baselines.
   *Nat Methods* 2025. doi:10.1038/s41592-025-02772-6
5. Viñas Torné R, et al. Systema: a framework for evaluating genetic
   perturbation response prediction beyond systematic variation.
   *Nat Biotechnol* 2025. doi:10.1038/s41587-025-02777-8
6. Peidli S, et al. scPerturb: harmonized single-cell perturbation data.
   *Nat Methods* 2024;21:531-540. doi:10.1038/s41592-023-02144-y
7. Replogle JM, et al. Mapping information-rich genotype-phenotype landscapes
   with genome-scale Perturb-seq. *Cell* 2022;185:2559-2575.
   doi:10.1016/j.cell.2022.05.013

## Licence

- **Code** in this repository: MIT.
- **Norman 2019, scPerturb copy** (Zenodo 13350497): CC BY 4.0; cite the
  original study.
- **Norman 2019, scFoundation copy** used for the Ahlmann-Eltze reproduction
  (figshare article 24049200, file 44477939): the record states no licence.
  It is downloaded by the user and not redistributed; the results tarball
  contains only metrics computed from it.
- **GEARS** (`cell-gears` 0.1.2, run in its own environment): MIT (licence
  file in the PyPI distribution, copyright Roohani, Huang and Leskovec). Not
  redistributed.
- **scGPT** code (`scgpt` 0.2.4): MIT (licence file in the PyPI
  distribution). The pretrained `scGPT_human` weights are distributed through
  a Google Drive folder without a separate licence statement that we could
  find; they are not redistributed here. Only gene embeddings derived from
  them are used, locally.
- **Phase-2 inputs**: Replogle 2022 and the Perturbscape MAGMA outputs are
  CC BY 4.0; the UK Biobank fine-mapping release states no licence and is not
  redistributed.
