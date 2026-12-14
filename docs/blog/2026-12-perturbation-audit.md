# 17 CPU-hours vs 0.04 seconds: what a deep model buys you for perturbation prediction on Norman 2019

*Giordano Alvari, December 2026 (updated 2026-12-13 for v0.2.0: all models
fitted on the same training set, results by genes seen in training, paired
intervals). Code and every number below:
[github.com/gioalvari/sc-fm-bench](https://github.com/gioalvari/sc-fm-bench).*

## Why I did this

The "virtual cell" is one of the most cited goals in computational biology
right now: a model that, given a cell and a genetic perturbation, predicts how
the transcriptome will respond [1]. Deep models such as GEARS [2] and
single-cell foundation models such as scGPT [3] and scFoundation [4] have been
presented as steps in that direction, and perturbation-response prediction is
one of the standard tasks they are evaluated on.

Two recent papers made me want to check this myself. Ahlmann-Eltze, Huber and
Anders [5] compared several of these models with deliberately simple
baselines and found that none of them beat an additive model on double
perturbations, or a mean or linear baseline on unseen single perturbations.
The Systema paper [6] showed that common metrics reward *systematic
variation*, the part of the response that is shared by all perturbed cells
compared with controls, so a model can score well just by predicting the
average shift.

Few of these comparisons report the cost side. If a deep model is a little
better on one metric, what did that point of accuracy cost in compute? And
before comparing anything, can I reproduce the published numbers exactly?
I built `sc-fm-bench` to answer those two questions on one dataset first:
Norman et al. 2019 [7], CRISPR activation of single genes and gene pairs in
K562 cells, from the scPerturb release [8].

## What I built

A harness with three properties I care about.

**Exact splits.** I re-implemented the GEARS "simulation" split rather than
importing it, then checked it against GEARS' own split of its copy of the
data. The subtle part: before splitting, GEARS silently drops perturbations
whose genes are outside its Gene Ontology graph (three genes here), and
because the split samples 75% of the perturbed *genes*, removing three genes
changes the whole random draw. Without that step, 87 of 231 perturbations
land in a different partition on seed 1. With the same exclusions
and one symbol alias, train, validation, test and every test subgroup match
GEARS exactly for seeds 1-5. For the second protocol, the held-out doubles of
my Ahlmann-Eltze split match the paper's Source Data exactly for all five
seeds.

**One scoring path.** Baselines run inside the package; deep models run in
their own environments (GEARS and scGPT pin different versions of the GEARS
library and its dependencies) and hand back predictions as files, which are scored by the same
code as the baselines. Metrics include Pearson correlation of predicted and
observed expression changes (Pearson Δ), MSE on the top 20 differentially
expressed (DE) genes, the Systema-corrected Pearson Δ, and recovery of the
held-out DE genes. When a metric is undefined (the Pearson correlation of a
constant "no change" prediction, for example) it is stored as missing, not as
zero, and every comparison is paired per perturbation, with a bootstrap
interval, win counts and the per-seed differences.

**Compute accounting.** Every result records CPU time (user + system over all
threads, from `getrusage`), wall time, peak memory, parameters, git commit and
package versions, with the same CPU definition for GEARS and for the
baselines. Data preparation is recorded separately. All runs were done on a
laptop CPU, and every number below comes from a rerun from a clean checkout of
the committed code, which reproduced the earlier per-perturbation values
exactly.

One thing I got wrong at first: the baselines were fitted on the training
*and* validation perturbations, while GEARS trains on training perturbations
only and uses validation to pick its epoch. That gives the baselines extra
single-gene profiles. All numbers below fit every model on the same training
set; the old setting is kept as a sensitivity analysis.

## Results

The test perturbations fall into groups by how many of their genes have a
single-gene perturbation in the training set. That is what the additive
baseline (control expression plus the two single-gene effects) needs, so I
made the comparison between it and GEARS per group, the one primary contrast
(declared after I had seen the results, which I should say plainly).

![Pearson delta per fit-set subgroup](../figures/subgroups.png)

| Pairs with ... in training | n | additive | GEARS | difference [95% CI] | additive better |
|---|---:|---:|---:|---|---|
| both genes | 39 | 0.931 | 0.697 | +0.234 [+0.198, +0.277] | 39 of 39 |
| one gene | 147 | 0.695 | 0.602 | +0.094 [+0.054, +0.132] | 120 of 147 |

When neither gene, or the single gene itself, was in training, the additive
model predicts no change and its Pearson Δ is undefined. Scoring those cases
as 0 makes it clearly worse than GEARS over all 303 test perturbations
(−0.115 [−0.158, −0.072]). Replacing a missing gene's effect with the mean
training effect (a variant I added afterwards, not a published model) makes it
better than GEARS on the full set (+0.132 [+0.118, +0.147]), but on the
perturbations with nothing seen that variant is just the training mean. So the
honest headline is conditional: additive beats GEARS when the training data
contain the singles.

![Pearson delta against CPU seconds per seed](../figures/accuracy_vs_compute.png)

The cost side: GEARS took 17.0-17.6 CPU hours per split for 2.3 million
parameters and 20 epochs (the three splits trained in parallel). The additive
model fits and predicts in under 0.04 CPU seconds (at that scale CPU time is
noisy), roughly 1.6 million times less; even counting the 18 CPU seconds every
baseline needs to prepare a split, GEARS costs about 3,400 times more.

GEARS is not worse everywhere. Of all models except the post hoc additive
variant it has the lowest error on the 20 most changed genes, and against the
trained linear model and the training mean it is better on 4 of 7 metrics
(top-20-DE MSE, top-20-DE Pearson Δ, the Systema-corrected Pearson Δ and
centroid accuracy), so it does learn something perturbation-specific beyond the
average shift. It recovers fewer of the held-out DE genes than any baseline.

On the 26 single genes per split that are not in training, no model beats the
training mean on Pearson Δ over all genes (0.552 against 0.472 for GEARS). That
statement is narrower than I first wrote it: GEARS does beat the mean there on
top-20-DE Pearson Δ and on centroid accuracy.

The best model that is not additive is a linear model that embeds the perturbed
gene with scGPT's pretrained gene embeddings (0.829 on pairs with both genes
seen, against 0.931 for additive), for well under a CPU second plus a one-off
embedding export. With scGPT embeddings on both sides, the linear model has the
highest top-20-DE Pearson Δ of the non-additive models but recovers DE genes no
better than GEARS.

A note on the intervals: they come from resampling test perturbations within
each of the three splits, so they say how much the result depends on which
perturbations were held out, not on training randomness (GEARS was trained
once per split). Perturbations also share genes. Resampling genes instead
widens the primary intervals ([+0.175, +0.329] and [+0.009, +0.173]; both
still above 0) and makes some secondary differences, such as additive's higher
top-20-DE error, no longer significant.

## Reproducing published numbers

![Published vs rerun L2](../figures/ahlmann_eltze_reproduction.png)

The GEARS paper reports Norman results only as normalised plots, so there was
nothing numeric to check there. Ahlmann-Eltze et al. publish per-perturbation
Source Data, so I implemented their double-perturbation protocol: all singles
and half of the doubles for training, the other 62 doubles held out, five
split seeds, metrics on the 1,000 most expressed control genes.

On the paper's own data copy, my rerun (repeated for v0.2.0) gives the
published numbers: L2 2.795
for `additive` and 5.828 for `no_change` on the test doubles, and the match
holds per perturbation, within 8e-6 on all 310 (seed, double) pairs. One
detail I had to get right: the paper's "L2" is the Euclidean distance, not
the sum of squares; the squared version differs from the Source Data by up
to 130.

On the scPerturb copy of the same experiment, with the same split, Pearson Δ
is unchanged (0.893 vs 0.892) but L2 is 7-8% lower. That copy keeps 26% more
cells and 63% more control cells, so observed means are less noisy, and L2
includes that noise; the gene sets also differ slightly. I did not separate
the two effects. The practical point: an absolute L2 is only comparable
within one copy of the data.

The published GEARS (4.114) and scGPT (4.726) values are shown as reference
lines; I have not rerun either model on this protocol. My linear baseline,
which the paper does not run on doubles, scores 4.253 on the paper's copy.

## What surprised me, and the caveats

- **Model selection can hide an untrained model.** GEARS halves its learning
  rate after every epoch, so it effectively stops learning around epoch 8. On
  seed 1 its validation loss never improved after epoch 1, so its own
  selection rule kept a one-epoch model (30.7% of its predicted means were
  negative; I score the means as they are). It still scored close to the other
  seeds on test (Pearson Δ 0.549 against 0.563 and 0.609). I kept it, since
  that is what GEARS' procedure produces.
- **Which genes count as "seen" matters.** GEARS labels a gene as seen if its
  single is in train or validation. With a train-only fit, 15 of the 54 pairs
  GEARS calls "both seen" have a gene the models never saw. Grouping by the
  actual training set moved additive's score on "both seen" pairs from 0.870
  to 0.931.
- **A report that silently mixed runs.** My report command once picked the
  newest run per predictor and seed across different settings, mixing
  train-only and train+validation runs and another protocol's seeds into one
  row. It now refuses to mix settings.
- **Linear below the mean on unseen genes.** I audited this against the
  authors' R code and found no porting bug: the uncentred gene PCA
  extrapolates a few highly expressed targets with the wrong sign. A stronger
  ridge penalty closes the gap, but I kept the paper's setting.

The limits of what I can claim are real. This is one dataset, three splits
with one GEARS run each, and a test set that is mostly gene pairs (26 unseen
single genes per split). Several analysis choices, including the primary
contrast and the grouping by training set, were made after seeing results;
the protocol's change log lists them. Everything ran on a laptop CPU. scGPT
entered only through its embeddings: I wrote and tested a fine-tuning runner,
but a full fine-tune is estimated at about 50-67 hours per seed on the laptop
GPU, so no foundation model has been fine-tuned yet. GEARS used its default
settings. The Replogle datasets are registered but not yet run.

## What's next

The immediate steps are scGPT fine-tuning on a GPU, GEARS on the
Ahlmann-Eltze protocol, and the Replogle K562 and RPE1 screens.

**Postscript (phase 2).** I tested the genetics question on blood traits,
starting from the upper bound: measured K562 genome-wide Perturb-seq
knockdown profiles (50 principal components, ridge regression to gene-level
MAGMA z). They did not change the ranking of fine-mapped causal genes relative
to simple gene covariates (pooled erythroid and megakaryocyte loci: ΔAUPRC
−0.0003, 95% CI [−0.0112, 0.0011]), so the go/no-go rule, committed before
any score was computed, stopped the study before predicted profiles were
tested. A positive control I added afterwards shows that the test had little
power: ranking by the raw MAGMA z roughly doubles the AUPRC on those loci, yet
its interval also includes 0. So this is inconclusive for the broader question
of whether knockdown profiles help prioritise GWAS genes. The note is
[here](https://github.com/gioalvari/sc-fm-bench/blob/main/docs/PHASE2_NOTE.md).

Code, configs, result manifests and the figure script are at
[github.com/gioalvari/sc-fm-bench](https://github.com/gioalvari/sc-fm-bench);
the full tables are in `docs/RESULTS.md`.

## References

1. Bunne C, et al. How to build the virtual cell with artificial
   intelligence: priorities and opportunities. *Cell* 2024;187(25):7045-7063.
   doi:10.1016/j.cell.2024.11.015
2. Roohani Y, Huang K, Leskovec J. Predicting transcriptional outcomes of
   novel multigene perturbations with GEARS. *Nat Biotechnol* 2024;42:927-935.
   doi:10.1038/s41587-023-01905-6
3. Cui H, et al. scGPT: toward building a foundation model for single-cell
   multi-omics using generative AI. *Nat Methods* 2024;21:1470-1480.
   doi:10.1038/s41592-024-02201-0
4. Hao M, et al. Large-scale foundation model on single-cell transcriptomics.
   *Nat Methods* 2024;21:1481-1491. doi:10.1038/s41592-024-02305-7
5. Ahlmann-Eltze C, Huber W, Anders S. Deep-learning-based gene perturbation
   effect prediction does not yet outperform simple linear baselines.
   *Nat Methods* 2025. doi:10.1038/s41592-025-02772-6
6. Viñas Torné R, et al. Systema: a framework for evaluating genetic
   perturbation response prediction beyond systematic variation.
   *Nat Biotechnol* 2025. doi:10.1038/s41587-025-02777-8
7. Norman TM, et al. Exploring genetic interaction manifolds constructed from
   rich single-cell phenotypes. *Science* 2019;365:786-793.
   doi:10.1126/science.aax4438
8. Peidli S, et al. scPerturb: harmonized single-cell perturbation data.
   *Nat Methods* 2024;21:531-540. doi:10.1038/s41592-023-02144-y

---

## LinkedIn post (short)

I spent the last weeks auditing perturbation-prediction models on the Norman
2019 Perturb-seq screen, with one question: what does a deep model buy you,
and at what compute cost?

On the exact GEARS split, with every model trained on the same perturbations,
GEARS took 17 CPU-hours per split. A training-free additive baseline (sum of
the two single-gene effects) took under 0.04 seconds and had a higher Pearson
Δ on gene pairs with at least one gene seen in training: +0.23 when both genes
were seen (39 of 39 pairs), +0.09 when one was. Where nothing was seen it has
nothing to offer, and GEARS does better than the simple baselines on some
metrics, such as error on the most changed genes.

I also reproduced the published baselines of Ahlmann-Eltze et al. (Nat
Methods 2025) exactly, per perturbation. Every run records its CPU time,
git commit and package versions, and the figures are regenerated from the
published result files.

Limits: one dataset, three splits, CPU only, scGPT only via embeddings (no
fine-tune yet), and some analysis choices made after seeing results (listed
in the protocol's change log).

Follow-up: do measured knockdown profiles help prioritise GWAS genes? They
did not beat simple covariates, but a positive control shows the test had
little power, so the answer is open. Note:
https://github.com/gioalvari/sc-fm-bench/blob/main/docs/PHASE2_NOTE.md

Code and write-up: https://github.com/gioalvari/sc-fm-bench
