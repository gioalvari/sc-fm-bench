# Methods

This document describes, with formulas, what the benchmark computes and how the
external models it evaluates work. It complements `PROTOCOL.md` (rules and
research questions) and `docs/PREDICTION_CONTRACT.md` (file formats).

Notation used throughout:

- $G$: number of measured genes (5,000 highly variable genes by default).
- $\tilde x_i \in \mathbb{R}^G$: log-normalised profile of cell $i$.
- $y_p \in \mathbb{R}^G$: mean profile (pseudobulk) of perturbation $p$.
- $\bar c \in \mathbb{R}^G$: mean profile of the control cells.
- $\delta_p = y_p - \bar c$: true effect of $p$; $\hat\delta_p = \hat y_p - \bar c$:
  predicted effect.
- $\mathcal T$: set of training perturbations.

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

`tasks/split_gears.py` is a port of `DataSplitter.get_simulation_split` and
matches GEARS' own split for seeds 1-5 once GEARS' exclusion of genes without a
Gene Ontology annotation is reproduced (`split.gears_compat: true`). Each
benchmark seed uses a different split.

## 3. Baselines

| Name | Prediction |
|---|---|
| `no_change` | $\hat y_p = \bar c$ |
| `train_mean` | $\hat y_p = \frac{1}{\lvert\mathcal T\rvert + 1}\left(\bar c + \sum_{q \in \mathcal T} y_q\right)$ (control counted as a training condition, as in the R reference) |
| `additive` | $\hat y_{A+B} = \bar c + \delta_A + \delta_B$; undefined when a constituent single is not in training |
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
20 epochs, learning rate halved every epoch ($\eta_e = 10^{-3} \cdot 0.5^e$). The
kept model is the epoch with the lowest validation MSE on the top-20 DE genes.
GEARS is fitted on train only (the baselines use train + validation). A
prediction for $S$ averages $f_\theta$ over sampled control cells, so GEARS is
treated as a mean-only model (`cell_level_model: false`) and scored on its raw
predicted means.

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

**Centroid accuracy** (Systema), with Euclidean distance $d$ over the $n$ test
perturbations; 0.5 is chance:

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

**Uncertainty.** Each metric is averaged per subgroup, then summarised as the
mean over seeds with a 95% bootstrap interval. With three seeds the interval is
indicative only.
