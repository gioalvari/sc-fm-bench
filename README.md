# sc-fm-bench

**Do deep perturbation models beat simple baselines, and at what compute
cost? A reproducible audit on Norman 2019.**

Giordano Alvari · [write-up](docs/blog/2026-12-perturbation-audit.md) ·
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
Norman et al. 2019 CRISPRa screen (105 single genes, 131 gene pairs, K562
cells), we reproduced the GEARS simulation split exactly and compared GEARS
with four baselines and with linear models built on pretrained scGPT
embeddings. A training-free **additive** baseline, which predicts a gene pair
as the sum of its two single-gene effects, scored a Pearson Δ of **0.746**
against **0.616** for GEARS. It ran in 0.04 CPU seconds; GEARS took
**17 CPU hours per seed**, about 250,000 times more. No model beat the
training-set mean on unseen single genes. We also reproduced the published
baseline numbers of Ahlmann-Eltze et al. (Nat Methods 2025) exactly, per
perturbation. A pre-registered follow-up asked whether measured knockdown
profiles help prioritise causal genes at blood-trait GWAS loci. They did not,
so predicted profiles were not tested.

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

These questions were written down before the runs, in
[PROTOCOL.md](PROTOCOL.md).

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
  the GEARS sampling code; it matches GEARS' own split for seeds 1-5. Test
  perturbations fall into four subgroups: unseen single genes, and pairs with
  0, 1 or 2 genes seen as singles in training. 3 split seeds.
- *Ahlmann-Eltze double-perturbation protocol*. All singles and half of the
  pairs for training, the other pairs held out; L2 and Pearson Δ on the 1,000
  genes most expressed in controls. 5 split seeds, on the paper's own copy of
  the data and on the scPerturb copy.

**Predictors.**

| Predictor | What it predicts | Training |
|---|---|---|
| `no_change` | the control mean | none |
| `train_mean` | control + mean effect of all training perturbations | none |
| `additive` | control + effect of gene A + effect of gene B | none |
| `linear` | ridge regression on PCA gene and perturbation embeddings (port of Ahlmann-Eltze's R code) | seconds |
| linear + scGPT gene / perturbation embedding | `linear` with pretrained scGPT embeddings in place of PCA | seconds |
| GEARS | graph neural network, default settings, 20 epochs, separate environment ([models/gears](models/gears/README.md)) | 17 CPU h |

A scGPT fine-tuning runner is included ([models/scgpt](models/scgpt/README.md))
but was not run: the estimate is 50-67 hours per seed on a laptop GPU.

**Metrics.**

- *Pearson Δ*: correlation between predicted and measured change from control,
  over all genes and over the 20 most DE genes.
- *Top-20-DE MSE*: mean squared error on the 20 most DE genes.
- *Systema Pearson Δ*: Pearson Δ measured from the average perturbed profile
  instead of the control, so that predicting the average effect scores zero.
- *Centroid accuracy* (Systema): whether the prediction is closer to its own
  measured profile than to other perturbations'.
- *DE recovery*: overlap and average precision between the most-changed
  predicted genes and the DE genes in held-out cells (FDR < 0.05).
- *cell-eval* metrics (Arc Institute) on cell-level predictions.

DE genes used for scoring come from held-out cells versus controls, the same
for every model, and are never used for training. Intervals are 95% bootstrap
intervals across split seeds. Comparisons across predictors use
`all_common`: the perturbations on which every predictor has a defined score.

**Compute.** Every run records fit and predict CPU time (user + system, all
threads), peak memory, device, parameters, code commit and package versions.
All runs used an Apple arm64 laptop, CPU only.

## 3. Results

### 3.1 The additive baseline is the most accurate and almost free

![Pearson delta against CPU seconds per seed, log scale](docs/figures/accuracy_vs_compute.png)

*Pearson Δ on `all_common` against fit + predict CPU time per seed (log
scale). Mean of 3 split seeds; vertical bars are 95% bootstrap intervals,
horizontal bars the range over seeds.*

| Predictor | Pearson Δ, `all_common` | Pearson Δ, pairs with both genes seen | Pearson Δ, unseen single genes | Top-20-DE MSE | CPU per seed |
|---|---:|---:|---:|---:|---:|
| `additive` | **0.746** | **0.916** | n/d | 0.154 | 0.04 s |
| linear + scGPT perturbation embedding | 0.692 | 0.811 | 0.488 | 0.147 | 0.10-0.26 s |
| `linear` | 0.631 | 0.732 | 0.482 | 0.201 | 0.22-0.28 s |
| GEARS | 0.616 | 0.649 | 0.472 | **0.141** | 17.0-17.6 h |
| `train_mean` | 0.602 | 0.590 | **0.549** | 0.227 | < 0.04 s |
| linear + scGPT gene embedding | 0.589 | 0.618 | 0.507 | 0.231 | 0.09-0.36 s |
| `no_change` | n/d | n/d | n/d | 0.306 | < 0.004 s |

*n/d: not defined (a constant prediction has no correlation; `additive` needs
at least one gene seen as a single). scGPT rows exclude scGPT pretraining.*

On gene pairs, `additive` beats every trained model. GEARS is roughly
250,000 times more expensive than any baseline. Its one clear win is the
lowest top-20-DE MSE (0.141 against 0.154 for `additive`), and it beats
`linear` and `train_mean` on Systema Pearson Δ (0.264 against 0.185 and
−0.083; `additive` 0.407).

### 3.2 Nothing beats the mean on unseen single genes

![Pearson delta per GEARS subgroup for five predictors](docs/figures/subgroups.png)

*Pearson Δ per GEARS test subgroup.*

For single genes never seen in training, `train_mean` (0.549) beats every
model, including GEARS (0.472). This rests on 26 test genes per split. An
audit of `linear` against the authors' R code found no bug: a few highly
expressed unseen targets (CKS1B, SET, NCL) are extrapolated with the wrong
sign. A stronger ridge penalty closes the gap; we keep the published one.

### 3.3 Pretrained scGPT embeddings help only as perturbation features

Using scGPT gene embeddings inside the linear model, as in Ahlmann-Eltze et
al., gives no gain (0.589 against 0.631 for `linear`). Using them to describe
the perturbed gene gives the best trained model (0.692), still below
`additive`.

### 3.4 DE recovery follows the same order

On `all_common`, DE overlap and average precision are 0.567 and 0.600 for
`additive`, 0.540 and 0.561 for `linear`, 0.530 and 0.555 for `train_mean`,
and 0.480 and 0.486 for GEARS. GEARS recovers fewer of the measured DE genes
than every baseline, in every subgroup.

### 3.5 Published baselines reproduce exactly

![Published vs rerun L2 for no_change and additive](docs/figures/ahlmann_eltze_reproduction.png)

*Ahlmann-Eltze protocol, held-out test pairs, L2 (lower is better), mean ± SD
over 5 split seeds. GEARS and scGPT are published values, not rerun.*

On the paper's data copy and splits, `additive` scores L2 2.795 and Pearson Δ
0.892, and `no_change` L2 5.828, equal to the published values. Per
perturbation, both agree with the paper's Source Data on all 310 (seed, pair)
values to within 8 × 10⁻⁶. The scPerturb copy of the same experiment gives
7-8% lower L2 (more control cells, different top-1,000 genes). For reference,
the paper reports GEARS at L2 4.114 / Pearson Δ 0.647 and scGPT at
4.726 / 0.541.

### 3.6 Follow-up: knockdown profiles do not help prioritise GWAS genes

If predicted profiles are to help genetics, the measured profiles they imitate
must help first. In a pre-registered test, we described each gene by its
measured knockdown profile in the Replogle 2022 K562 genome-wide screen and
asked whether this improves the ranking of fine-mapped causal genes at
blood-trait GWAS loci over simple gene covariates. It did not (pooled
erythroid and megakaryocyte loci: ΔAUPRC −0.0003, 95% CI [−0.0112, 0.0011]),
so the go/no-go rule stopped the study before predicted profiles were tested.
Details: [docs/PHASE2_NOTE.md](docs/PHASE2_NOTE.md).

## 4. Discussion

On Norman 2019, the expensive model buys one thing: slightly lower error on
the most changed genes. Everything else is matched or beaten by baselines
that need no training. For a team deciding what to run, a simple baseline
should be the first comparison, and compute cost should be reported next to
accuracy.

**Limitations.**

- **One dataset, one cell line.** Only Norman 2019 (K562, CRISPRa) has been
  run. Replogle K562 and RPE1 are registered but not run.
- **No fine-tuned foundation model.** scGPT enters only through its pretrained
  embeddings; the fine-tuning runner is ready but was not run (no GPU). So the
  question "what does a foundation model buy per GPU hour" is answered here
  only for GEARS and for embedding-based linear models.
- **Small subgroups.** 3 split seeds; 26 unseen single genes per split; 4-12
  pairs with no seen gene per split, so those intervals are wide.
- **Different training sets.** Baselines fit on train + validation; GEARS fits
  on train and uses validation to pick its epoch, as in its own code. GEARS
  ran with default settings; on seed 1 it kept its epoch-1 model.
- **Data differences.** GEARS' own copy of Norman has 91,205 cells after a
  different QC; our split matches GEARS' but per-perturbation profiles differ.
- **Compute is CPU time on one laptop.** GPU hours for external models are
  self-reported.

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
uv run scfmbench report results/
```

The baseline run takes about 8 minutes and 6.5 GB of memory on a laptop. Each
run writes one JSON result and one per-perturbation parquet file per seed
under `results/<dataset>/<run id>/<predictor>/`; runs never overwrite each
other. `configs/synthetic-smoke.yaml` runs in seconds on synthetic data.
The commands and run directories behind every number above are listed in
[docs/RESULTS.md](docs/RESULTS.md); `make figures` regenerates the figures
and [docs/figures/figure_data.csv](docs/figures/figure_data.csv) holds every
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
| `docs/METHODS.md` | definitions and formulas |
| `docs/RESULTS.md` | all numbers, run directories, compute, caveats |
| `docs/DATASETS.md` | dataset facts and label harmonisation |
| `PROTOCOL.md`, `docs/PROTOCOL_phase2.md` | pre-registered protocols |
| `docs/PHASE2_NOTE.md` | negative result of the genetics follow-up |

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

Code: MIT. scPerturb data are CC BY 4.0; cite the original studies when
using them. The UK Biobank fine-mapping release used in the follow-up states
no licence and is not redistributed here.
