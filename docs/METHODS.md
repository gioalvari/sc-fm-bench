# Methods

This document describes, with formulas, what the benchmark computes and how the
external models it evaluates work. It complements `PROTOCOL.md` (rules and
research questions) and `docs/PREDICTION_CONTRACT.md` (file formats).

Notation used throughout:

- $G$: number of measured genes (5,000 highly variable genes by default;
  §6 uses the 1,000 most expressed control genes plus targets).
- $\tilde x_i \in \mathbb{R}^G$: log-normalised profile of cell $i$.
- $y_p \in \mathbb{R}^G$: mean profile (pseudobulk) of perturbation $p$.
- $\bar c \in \mathbb{R}^G$: mean profile of the control cells.
- $\delta_p = y_p - \bar c$: true effect of $p$; $\hat\delta_p = \hat y_p - \bar c$:
  predicted effect.
- $\mathcal T$: set of training perturbations: the fit set, GEARS train
  only in the headline runs (`fit_on: train`), train + validation in the
  sensitivity runs (`fit_on: train_val`).

## 1. Data

Norman et al. 2019 (Perturb-seq, K562 CRISPRa) is taken from scPerturb (Zenodo
record 13350497, CC-BY 4.0): 111,445 cells x 33,694 genes, 105 single and 131
double perturbations. Labels are harmonised to `control`, `A` and `A+B` (genes
sorted alphabetically). Each cell is normalised as

$$
\tilde x_{ig} = \log\left(1 + 10^4 \cdot \frac{n_{ig}}{\sum_{g'} n_{ig'}}\right),
$$

where $n_{ig}$ are raw UMI counts (kept in `layers["counts"]`). Highly variable
genes are selected on training cells only (control and training perturbations);
perturbation target genes present in the data are always kept. Pseudobulks are
$y_p = \frac{1}{n_p}\sum_{i \in p} \tilde x_i$.

## 2. Split: GEARS "simulation"

Let $U$ be the set of perturbed genes. With seed $s$, GEARS samples a training
gene set

$$
T \subset U,\qquad |T| = \lfloor 0.75\,|U| \rfloor,
$$

without replacement. Then:

- **train**: singles in $T$, plus 75% of the doubles with both genes in $T$;
- **test**, in four subgroups:
  - `combo_seen2`: the remaining 25% of doubles with both genes in $T$;
  - `combo_seen1`: doubles with exactly one gene in $T$;
  - `combo_seen0`: doubles with no gene in $T$;
  - `unseen_single`: singles not in $T$;
- **validation**: carved out of train with the same procedure.

GEARS assigns the subgroups *before* carving out validation, so a gene counts
as seen when its single is in train **or** validation. Models fitted on train
only see fewer of them. Every per-perturbation result therefore also stores
`fit_seen`, the number of target genes whose single perturbation is in the
fit set $\mathcal T$, and reports can group by it (`report --by fit_seen`):
`combo_fit_seen0/1/2` and `single_fit_seen0`. With `fit_on: train`, Norman
seeds 1-3 have 39 / 147 / 39 / 78 test perturbations in these groups against
25 / 146 / 54 / 78 in GEARS' `combo_seen0/1/2` / `unseen_single` (15 of the
54 `combo_seen2` pairs have a gene whose single is only in validation). The
fit-set groups are the primary ones; GEARS' labels are kept for comparison
with the literature.

`tasks/split_gears.py` is a port of `DataSplitter.get_simulation_split` and
matches GEARS' own split for seeds 1-5 once GEARS' exclusion of genes without a
Gene Ontology annotation is reproduced (`split.gears_compat: true`). Each
benchmark seed uses a different split.

## 3. Baselines

| Name | Prediction |
|---|---|
| `no_change` | $\hat y_p = \bar c$ |
| `train_mean` | $\hat y_p = \frac{1}{\lvert\mathcal T\rvert + 1}\left(\bar c + \sum_{q \in \mathcal T} y_q\right)$ (control counted as a training condition, as in the R reference) |
| `additive` | $\hat y_{A+B} = \bar c + \delta_A + \delta_B$ over training singles; a gene without a training single adds 0, so a perturbation with no such gene is predicted as $\bar c$ and its Pearson $\Delta$ is undefined |
| `additive_fallback` | as `additive`, but a gene without a training single adds the `train_mean` change $\bar\delta = \hat y^{\text{mean}} - \bar c$; an unseen single equals `train_mean`. Not a published model; added (2026-12-13) so that an additive prediction exists for every test perturbation |
| `linear` | bilinear ridge model, below |

### Linear model (Ahlmann-Eltze, Huber & Anders, Nat Methods 2025)

The training effect matrix $Y \in \mathbb{R}^{G \times |\mathcal T|}$ is modelled as

$$
Y \approx \mathbf{G}\, K\, \mathbf{P} + b\,\mathbf{1}^\top,
$$

- $\mathbf{G} \in \mathbb{R}^{G \times 10}$: PCA scores of the genes in the
  training pseudobulk matrix (each condition centred across genes, as in
  `prcomp_irlba` in the R code);
- $\mathbf{P}$: perturbation embeddings; the embedding of perturbation $A$ is the
  row of $\mathbf{G}$ for gene $A$; the control embedding is zero;
- $b$: per-gene mean of $Y$;
- $K$: double ridge solution with $\lambda = 0.1$:

$$
K = (\mathbf{G}^\top\mathbf{G} + \lambda I)^{-1}\,\mathbf{G}^\top (Y - b\mathbf{1}^\top)\,
\mathbf{P}^\top (\mathbf{P}\mathbf{P}^\top + \lambda I)^{-1}.
$$

The prediction is $\hat y_p = \mathbf{G} K p + b + \bar c$. For doubles we use
$p_{A+B} = p_A + p_B$ (a documented deviation; the reference returns `NA`).

Audit result: the port matches a literal transcription of the R code to
$10^{-8}$. The model scores below `train_mean` on some unseen singles because the
PCA is centred per condition rather than per gene, so highly expressed target
genes (CKS1B, SET, NCL) receive very large embeddings. This is a property of the
reference model, not a bug.

### Linear model with scGPT embeddings

Following Ahlmann-Eltze, Huber & Anders (2025; `run_linear_pretrained_model.R`,
arm `lpm_scgptGeneEmb` in `run_perturbation_benchmark.R:35`), we refit the
bilinear ridge model $Y - b \approx \mathbf{G} K P$ of the `linear` baseline with a
pretrained gene embedding. scGPT's data-independent gene encoder output,
`LayerNorm(token embedding)` of the `scGPT_human` checkpoint (512 dimensions,
`extract_gene_embedding_scgpt.py:103-112`), replaces the PCA gene embedding
$\mathbf{G}$, while the perturbation embedding $P$ remains the PCA embedding of the
target gene (`linear_scgpt_gene`). Two extensions that are not paper arms use
the scGPT embedding of the target gene as $P$ with a PCA $\mathbf{G}$
(`linear_scgpt_pert`) or on both sides (`linear_scgpt_both`). Centring, the
zero-embedding control condition, `pca_dim = 10` and the ridge penalty 0.1 on
both sides are unchanged. Embeddings are used without rescaling. Genes without
an scGPT token (about 10% of the 5,000 HVGs, 3.3% of top-20 DE genes) receive a
zero row in $\mathbf{G}$, which predicts them as the mean training change; the
reference leaves them unpredicted. Combinations use $p_{A+B} = p_A + p_B$ as for
`linear`. The embedding export (4.8 CPU s, once) and scGPT pretraining are not
part of our fit cost (< 1 CPU s per seed). In the paper the linear arms run only
on single-perturbation datasets (Adamson, Replogle K562/RPE1); on Norman this is
our extension.

## 4. GEARS (Roohani, Huang & Leskovec, Nat Biotechnol 2023)

Formulas follow the `cell-gears` 0.1.2 source (`gears/model.py`, `utils.py`,
`gears.py`), with $d = 64$ hidden units. GEARS learns
$\hat y = f_\theta(x, S)$, mapping one control cell $x$ and a set of perturbed
genes $S$ to the perturbed profile.

### Graphs

Co-expression graph, from training control and single-perturbation cells:

$$
w_{ij} = \left|\operatorname{corr}(\tilde X_{\cdot i}, \tilde X_{\cdot j})\right|,
$$

keeping the 20 strongest neighbours of each gene with $w_{ij} > 0.4$.

Gene Ontology graph, over all GO-annotated genes:

$$
s_{ij} = \frac{|\mathrm{GO}(i) \cap \mathrm{GO}(j)|}{|\mathrm{GO}(i) \cup \mathrm{GO}(j)|},
$$

keeping edges with $s_{ij} > 0.1$, at most the 21 strongest per gene (self
included). Because this graph covers genes that were never perturbed, GEARS can
embed unseen perturbations; genes without GO terms cannot be predicted.

Both graphs are used through one SGConv layer:

$$
H' = \tilde D^{-1/2} \tilde A \tilde D^{-1/2} H W,\qquad \tilde A = A + I.
$$

### Forward pass

Gene embeddings (shared by all cells):

$$
h_g = \mathrm{MLP}_1\!\left(\mathrm{ReLU}(\mathrm{BN}(E_g)) + 0.2 \cdot
\mathrm{SGConv}_{\text{coexpr}}(E^{\text{pos}})_g\right).
$$

Perturbation embeddings, propagated on the GO graph:

$$
z_k = \mathrm{SGConv}_{\text{GO}}(Z)_k.
$$

Composition of the perturbation set, added to every gene embedding of the cell:

$$
\Delta_S = \mathrm{MLP}_{\text{fuse}}\!\left(\sum_{k \in S} z_k\right),\qquad
\tilde h_g = h_g + \Delta_S.
$$

The sum is additive; the non-linear MLP can learn interactions.

Decoder:

$$
u_g = \mathrm{MLP}_{\text{rec}}\big(\mathrm{ReLU}(\mathrm{BN}(\tilde h_g))\big),\qquad
o_g = w^{(1)\top}_g u_g + b^{(1)}_g,
$$

$$
c = \mathrm{MLP}_{\text{cross}}(o_1, \dots, o_G),\qquad
\hat y_g = x_g + w^{(2)\top}_g [\,o_g;\, c\,] + b^{(2)}_g.
$$

GEARS predicts a shift from the input control cell. With 5,000 genes the model
has 2,293,016 parameters.

### Loss

For each perturbation $p$ in the batch, over its non-zero genes $\mathcal G_p$:

$$
\mathcal L = \frac{1}{|P|}\sum_p \left[
\frac{1}{n_p |\mathcal G_p|}\sum_{i,g} (\hat y_{ig} - y_{ig})^{4}
+ \frac{\lambda}{n_p |\mathcal G_p|}\sum_{i,g}
\Big(\operatorname{sign}(y_{ig} - \bar c_g) - \operatorname{sign}(\hat y_{ig} - \bar c_g)\Big)^2
\right],
$$

with exponent $2 + \gamma$, $\gamma = 2$, and direction weight $\lambda = 0.1$.

### Training and prediction

Adam, learning rate $10^{-3}$, weight decay $5 \cdot 10^{-4}$, batch size 32,
20 epochs, learning rate halved after every epoch
(`StepLR(step_size=1, gamma=0.5)`: $\eta_e = 10^{-3} \cdot 0.5^{e-1}$ in epoch
$e$). By epoch 8 the rate is below $10^{-5}$, so later epochs change the
weights very little and training effectively stops around epoch 8. The kept
model is the epoch with the lowest validation MSE on the top-20 DE genes
(seeds 1-3: epochs 1, 10 and 7). GEARS is fitted on train only; the headline
baselines are too (`fit_on: train`). A prediction for $S$ averages $f_\theta$
over sampled control cells, so GEARS is treated as a mean-only model
(`cell_level_model: false`) and scored on its raw predicted means: negative
predicted means are not clipped (30.7% of the entries on seed 1, 2.7-3.0% on
seeds 2-3). Clipping happens only in the synthetic cells used by cell-eval.
Each seed was trained once, with random, numpy and torch seeded with the
split seed; the 3 seeds trained in parallel on the same laptop.

## 5. Metrics

DE gene sets used for scoring are computed from held-out ground truth against
control cells. They are used for evaluation only, are identical for every model,
and are never used for training or model selection.

**Pearson delta**, over all genes or the top-20 DE genes (Welch t-test of the
perturbation's cells against control, ranked by $|t|$):

$$
r_p = \operatorname{corr}_g\left(\hat\delta_{pg}, \delta_{pg}\right).
$$

**MSE on the top-20 DE genes:**

$$
\mathrm{MSE}_p = \frac{1}{20}\sum_{g \in \mathrm{DE}_{20}(p)} (\hat y_{pg} - y_{pg})^2.
$$

**Systema Pearson delta** (Viñas Torné et al., Nat Biotechnol 2025). The
reference is the centroid of the training perturbations,
$r = \frac{1}{|\mathcal T|}\sum_{q \in \mathcal T} y_q$, which removes the
variation shared by all perturbations:

$$
r^{\text{sys}}_p = \operatorname{corr}_g\left(\hat y_{pg} - r_g,\; y_{pg} - r_g\right).
$$

`train_mean` and `no_change` get identical values here. Because `train_mean`
averages the control profile with the training profiles,
$\hat y^{\text{mean}} - r = (\bar c - r) / (|\mathcal T| + 1)$, a positive
multiple of the `no_change` term $\bar c - r$, and a correlation ignores the
scale.

**Centroid accuracy** (Systema), with Euclidean distance $d$ over the $n$ test
perturbations of a split; 0.5 is chance. The decoys $q$ are all other test
perturbations, from every subgroup, so a subgroup's value also depends on how
far its perturbations lie from those of the other subgroups:

$$
\mathrm{CA}_p = \frac{\#\{q \neq p : d(\hat y_p, y_q) > d(\hat y_p, y_p)\}}{n - 1}.
$$

**DE recovery at matched size** (primary DE metric). Let $D_p$ be the real DE
genes (FDR < 0.05, cell-eval test) and $k = |D_p|$. Genes are ranked by
$|\hat\delta_{pg}|$:

$$
\mathrm{overlap@}k = \frac{|\mathrm{top}_k(|\hat\delta_p|) \cap D_p|}{k},
$$

plus the average precision of the same ranking. On Norman, random ranking scores
0.117 and the ceiling is about 0.67.

**cell-eval** (Arc Institute) needs cells. For mean-only models we synthesise
them from control cells:

$$
\tilde x^{\text{pred}}_i = \max\left(0,\; x^{\text{ctrl}}_i + \hat\delta_p\right).
$$

For these models the number of predicted DE genes reported by cell-eval is not
comparable and is shown as `n/c`.

**Summaries.** Each metric is averaged over the defined perturbations of a
subgroup within each split seed; the reported value is the unweighted mean of
the 3 per-seed means (subgroups of different size per seed count equally).
`all` averages each predictor over its own defined perturbations. `all_common`
(secondary) averages, per split seed and metric, over the perturbations where
every predictor with at least one defined value is defined. On the headline
runs that is where `additive` is defined (pairs with at least one gene with a
training single), so `all_common` favours `additive`, and its size differs by
metric: 186 (perturbation, seed) pairs for Pearson Δ and DE recovery, all 303
for MSE, Systema Pearson Δ and centroid accuracy.

**Uncertainty.** Intervals are 95% percentile intervals from a bootstrap over
perturbations, resampled within each split seed (10,000 resamples), of the
mean of per-seed means. The population they describe is the test
perturbations of the three observed splits; they do not include training
variability (one GEARS run per split) or the choice of split beyond these
three. Paired comparisons (`compare`) bootstrap the per-perturbation
difference A − B the same way and also report win counts and the three
per-seed differences. Perturbations share target genes (a pair shares each
gene with singles and other pairs), so they are not independent units; as a
sensitivity analysis, `compare --gene-bootstrap` resamples target genes
instead, a pair entering with the product of its two genes' multiplicities.
`report --interval seed_range` gives the min-max of the per-seed means.

## 6. Second protocol: Ahlmann-Eltze double perturbations

Ahlmann-Eltze, Huber & Anders (Nat Methods 22, 1657, 2025) benchmark
double-perturbation prediction on Norman with a protocol different from §2.
`split.type: ahlmann_eltze_double` is a port of their code
(`const-ae/linear_perturbation_prediction-Paper`; line numbers below), run
with `configs/norman2019-ahlmann-eltze.yaml` (their data copy) and
`configs/norman2019-ahlmann-eltze-scperturb.yaml` (ours).

**Data.** The paper uses the scFoundation reprocessing of Norman
(`norman_from_scfoundation`, figshare file 44477939;
`benchmark/src/prepare_perturbation_data.py` L42-64), registered here as
`norman2019_scfoundation`: 84,986 cells x 19,264 genes, already
log-normalised and used as distributed. Differences from our scPerturb copy
are in `docs/DATASETS.md`.

**Split** (`tasks/split_ahlmann_eltze.py`, `prepare_perturbation_data.py`
L100-115). With $D$ the sorted list of double conditions and one
`RandomState(seed)` stream:

- **train**: control, every single perturbation, and $\lfloor |D|/2 \rfloor$
  doubles drawn without replacement;
- **test**: half (floor) of the remaining doubles, a second draw;
- **val** (`double_holdout`): the rest.

Seeds 1-5 (`benchmark/submission/run_perturbation_benchmark.R` L92). Both
`test` and `val` are scored (`notebooks/double_perturbation_analysis.Rmd`
L171-172), so here all held-out doubles are test perturbations, with
subgroups `ae_test` / `ae_val`, and `val` is empty (no baseline fits on an
evaluated perturbation). The doubles are drawn from the sorted *GEARS
condition strings* in the source gene order (`CEBPE+CEBPB`), so labels keep
the source orientation.

Before splitting, the paper's GEARS 0.0.2 fork drops conditions whose genes
are outside its GO graph. The code does not show which; from the paper's
Source Data (`suppl-pearson_delta_performance.xlsx`, Panel A, held-out sets
of all 5 seeds) the split is reproduced exactly when the only excluded double
is `LYL1+IER5L`, so `split.gears_compat` drops every condition with `IER5L`
(`AE_COMPAT`). That leaves 100 singles and 124 doubles: 62 train, 31 test,
31 val per seed. On scPerturb, also dropping the conditions with
`C19orf26`, `C3orf72`, `ELMSAN1` or `KIAA1804` (absent from the scFoundation
copy) leaves the same 124 doubles in the same orientation, and the split
again equals the paper's for all 5 seeds.

**Genes.** `gene_selection: top_control_mean`: the 1,000 genes with the
highest control mean plus the perturbation targets (1,093 genes on Norman).

**Metrics** (`metrics/ahlmann_eltze.py`, `double_perturbation_analysis.Rmd`
L103-143). Let $\mathcal G$ be the 1,000 genes with the highest control mean
$\bar c_g$ (ties in gene order, R `ties = "first"`), computed over all genes
of the dataset (hence `n_hvg >= 1000` above). For each held-out double $p$:

$$
L_2(p) = \sqrt{\sum_{g \in \mathcal G} (\hat y_{pg} - y_{pg})^2},\qquad
r^{\text{AE}}_p = \operatorname{corr}_{g \in \mathcal G}\left(\hat y_{pg} - \bar c_g,\; y_{pg} - \bar c_g\right),
$$

on pseudobulks of the log-normalised expression
(`run_ground_truth_for_combinatorial_perturbations.py` L39-41). They are
reported as `ae_l2` and `ae_pearson_delta` next to the metrics of §5 (which
are computed on all 1,093 selected genes). The published value is the mean
over the 62 held-out doubles of all 5 splits (310 values); every split has
62, so it equals our mean over seeds. We report the paper's `test` doubles
alone (subgroup `ae_test`, 31 per split) as the primary comparison and the
pooled value (`all`) as secondary. $L_2$ is the Euclidean distance (with the
square root, L142), matching the Source Data `l2` column. For `no_change`,
$\hat y_p - \bar c = 0$ and $r^{\text{AE}}_p$ is undefined (NA in the
paper).

**Predictors.** The paper runs `no_change` and `additive` (its
`run_additive_model.py`; all singles are training perturbations here, so our
`additive` is the same model) and the deep models on doubles; its linear
model is run only on single-perturbation data (`run_perturbation_benchmark.R`
L56-75: no `linear_pretrained_model_prediction` job for doubles). We add
`train_mean` and `linear` (`combo_strategy: sum_embeddings`, default) for
reference.
