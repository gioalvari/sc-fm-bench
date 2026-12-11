# 17 CPU-hours vs 0.04 seconds: what a deep model buys you for perturbation prediction on Norman 2019

*Giordano Alvari, December 2026. Code and every number below:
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
zero, and the report includes an `all_common` row that compares every model
on the same set of perturbations.

**Compute accounting.** Every result records CPU time (user + system over all
threads, from `getrusage`), wall time, peak memory, parameters, git commit and
package versions, with the same CPU definition for GEARS and for the
baselines. Data preparation is recorded separately. All runs were done on a
laptop CPU, and the headline runs were repeated from a clean checkout of the
committed code and reproduced the earlier numbers.

## Results

![Pearson delta against CPU seconds per seed](../figures/accuracy_vs_compute.png)

On the GEARS split (3 seeds), GEARS took 17.0-17.6 CPU hours per seed for
2.3 million parameters and 20 epochs. Every baseline fits and predicts in
under 0.3 CPU seconds: about 250,000 times less than GEARS for the linear
model, and 0.04 seconds for the additive one.

The figure uses `all_common`: gene pairs with at least one gene seen in
training, where every model has a defined Pearson Δ. There, the additive
baseline (control expression plus the two single-gene effects) scores 0.746;
GEARS 0.616, close to the linear model (0.631) and to predicting the training
mean (0.602). The best model that is not additive is a linear model that
embeds the perturbed gene with scGPT's pretrained gene embeddings: 0.692, for
0.1-0.3 CPU seconds plus a one-off 5-second embedding export.

![Pearson delta per GEARS subgroup](../figures/subgroups.png)

By subgroup, the picture is consistent with Ahlmann-Eltze et al. When both
genes of a pair were seen as single perturbations, `additive` reaches 0.916
against 0.649 for GEARS. On unseen single genes, where additive has nothing to
add, the training mean scores 0.549 and every other model 0.472-0.525.

GEARS is not worse everywhere, and I want to be precise about that. It has
the lowest top-20-DE MSE overall (0.141 against 0.154 for `additive`), and on
the Systema-corrected Pearson Δ it clearly beats the mean and linear
baselines (0.264 against -0.083 and 0.185), so it does learn something
perturbation-specific beyond the average shift. It is still below `additive`
(0.407) on that metric.

## Reproducing published numbers

![Published vs rerun L2](../figures/ahlmann_eltze_reproduction.png)

The GEARS paper reports Norman results only as normalised plots, so there was
nothing numeric to check there. Ahlmann-Eltze et al. publish per-perturbation
Source Data, so I implemented their double-perturbation protocol: all singles
and half of the doubles for training, the other 62 doubles held out, five
split seeds, metrics on the 1,000 most expressed control genes.

On the paper's own data copy, my rerun gives the published numbers: L2 2.795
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

- **Model selection can hide an untrained model.** On seed 1, GEARS'
  validation loss never improved after epoch 1, so its own selection rule kept
  a one-epoch model (30.7% of its predicted means were negative). It still
  scored close to the other seeds on test (Pearson Δ 0.549 against 0.563 and
  0.609). I kept it, since that is what GEARS' procedure produces.
- **DE recovery.** GEARS recovers fewer of the held-out DE genes than every
  baseline with a defined value, the training mean included (overlap 0.466
  against 0.522; random ranking is about 0.12).
- **Linear below the mean on unseen genes.** I audited this against the
  authors' R code and found no porting bug: the uncentred gene PCA
  extrapolates a few highly expressed targets with the wrong sign. A stronger
  ridge penalty closes the gap, but I kept the paper's setting.
- **Pretrained embeddings help only one way.** scGPT gene embeddings in place
  of the PCA gene embedding (the paper's arm) do not help (0.589 against
  0.631); as perturbation features they do. I did not tune the ridge penalty
  for 512-dimensional embeddings.

The limits of what I can claim are real. This is one dataset, three seeds on
the GEARS split, and one split family whose test set is mostly gene pairs (26
unseen single genes per split). Everything ran on a laptop CPU. scGPT entered
only through its embeddings: I wrote and tested a fine-tuning runner, but a
full fine-tune is estimated at about 50-67 hours per seed on the laptop GPU,
so it has not been run, and no foundation model has been fine-tuned yet.
GEARS used its default settings. The Replogle datasets are registered but not
yet run.

## What's next

The immediate steps are scGPT fine-tuning on a GPU, GEARS on the
Ahlmann-Eltze protocol, and the Replogle K562 and RPE1 screens.

The question I actually care about is downstream. Perturbation models are
often motivated by genetics: if we could predict what knocking a gene up or
down does to a cell, we could use that to decide which gene at a GWAS locus
is the causal one. The second phase of this project, still in design, will
test that directly on blood traits: for genes that were never perturbed in
training, how much of the GWAS signal that measured Perturb-seq profiles
(Replogle et al. K562 genome-wide screen) carry is recovered by predicted
profiles, and at what compute cost? The measured profiles set the upper
bound, and the input embeddings alone are the control a predictor has to
beat. If simple baselines match deep models on held-out expression, the
useful test is whether either one helps with a genetic decision.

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

On the exact GEARS split, GEARS took 17 CPU-hours per seed. A training-free
additive baseline (sum of the two single-gene effects) took 0.04 seconds and
scored higher on gene pairs: Pearson Δ 0.746 vs 0.616. On unseen single
genes, nothing beat predicting the training mean. GEARS does have the lowest
top-20-DE error, so it is not useless, just expensive for what it adds here.

I also reproduced the published baselines of Ahlmann-Eltze et al. (Nat
Methods 2025) exactly, per perturbation. Every run records its CPU time,
git commit and package versions, and the figures are regenerated from the
result files.

Limits: one dataset, CPU only, scGPT only via embeddings (no fine-tune yet).

Next: do predicted perturbations help prioritise GWAS genes?

Code and write-up: https://github.com/gioalvari/sc-fm-bench
