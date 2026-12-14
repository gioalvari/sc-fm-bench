# Do measured knockdown profiles help prioritise GWAS genes? A negative, partly inconclusive result

Phase 2 of sc-fm-bench. Status: closed, no-go. The full protocol, every
deviation and all tables are in [`PROTOCOL_phase2.md`](PROTOCOL_phase2.md).

## Question and why

Perturbation-prediction models are often motivated by genetics. If a model
can predict what knocking down a gene does to a cell, that prediction might
help decide which gene at a GWAS locus is causal, including for genes that
were never perturbed. We wanted to test this on blood traits with a
PoPS-style design: describe each candidate gene by its own knockdown profile,
learn how those features relate to gene-level GWAS association, and check
whether the resulting scores rank causal genes higher.

A predicted profile can only be as useful as the measured one it imitates.
We therefore tested the measured K562 genome-wide Perturb-seq profiles
(Replogle et al. 2022, GWPS) first, as the upper bound. Predicted arms were
worth building only if the measured arm passed a go/no-go rule committed in
git before any score was computed (5de2642, 2026-12-11; first scores at
836f570). It did not. A positive control added afterwards shows that the
decisive test had little power (see "Post hoc").

## Relation to Perturbscape

Perturbscape (Turhan ... Dey, bioRxiv, doi:10.64898/2026.11.03.762080) links
gene programs learned on the readout side of measured screens to disease
genetics. Our design is target-side: each gene is described by what happens
when it is knocked down. The two approaches are complementary. This result
says nothing about readout-side programs and makes no claim against
Perturbscape. We used its released MAGMA gene-level results (Zenodo
22959154, CC BY 4.0).

## Data

- **Gene universe:** 7,091 genes, the GWPS perturbed targets that are also
  GWPS readout genes and MAGMA genes, mapped through HGNC. No mapping step
  lost more than 1%.
- **GWAS:** MAGMA v1.08 gene z-scores for the `UKB_460K` analyses: 8 blood
  traits (RBC, MCH, MPV, PLT, WBC, EOS, LYM, MONO) and 5 non-blood controls
  (LDL, TG, T2D, SBP, GGT), all on GRCh37.
- **Fine-mapping truth:** the UK Biobank 94-trait fine-mapping release
  (Finucane lab). A gene is a positive when a variant with SuSiE PIP > 0.5
  has a protein-altering consequence on its canonical transcript; 258 such
  variant-gene pairs exist across the 12 fine-mapped traits. Loci are credible
  sets padded by ±500 kb, and other universe genes in a locus are negatives.
  MPV has no fine-mapped truth.
- **Loci:** evaluable loci per trait are RBC 15, MCH 13, PLT 17, WBC 11,
  EOS 9, LYM 11, MONO 8, LDL 8, TG 1, T2D 2, SBP 3 and GGT 8. After merging
  loci that share a positive gene across correlated traits, there are 39
  units for erythroid/megakaryocyte, 28 for lymphoid/myeloid and 19 for
  non-blood.

## Design and the go/no-go rule

- **Arms:**
  - **A0:** covariates only (log control expression, essential flag,
    knockdown, log DE count, log gene length, log NSNPS, NPARAM, local gene
    density).
  - **C:** the measured knockdown profile of the gene. Readout genes within
    ±1 Mb are masked, then PCA with k = 50.
  - **B:** the gene's own readout response across perturbations, also
    masked, PCA k = 50.
- **Fitting:** PCA and a ridge regression of MAGMA z (covariates
  unpenalised) are fitted on six fixed chromosome groups, and genes on the
  held-out group are scored.
- **Uncertainty:** a chromosome block bootstrap with 2,000 resamples.

The go/no-go rule was committed on 2026-12-11 (5de2642), before any score
was computed; it was not registered outside this repository. C had to beat A0 on all three conditions:

1. on the pooled erythroid/megakaryocyte loci (39 units): AUPRC and
   top-decile CMH enrichment, with the 95% CI of C − A0 excluding 0;
2. on held-out-chromosome prediction of covariate-residualised MAGMA z: a CI
   excluding 0 in at least 2 of RBC, MCH, PLT and MPV;
3. a larger C − A0 gain on blood traits than on the non-blood controls.

## Results

**Go/no-go 1:**

| Condition | Evidence | Result |
|---|---|---|
| 1. Pooled erythroid/megakaryocyte | ΔAUPRC −0.0003 [−0.0112, 0.0011]; Δlog MH-OR −0.06 [−0.31, 0.07] | fail |
| 2. ΔR² CI > 0 in ≥ 2 of 4 traits | 0 of 4 | fail |
| 3. Blood minus non-blood gain | +0.10 × 10⁻³ [−0.40, 0.67] × 10⁻³ | pass (point estimate only) |

**Verdict: NO-GO.**

**Arm C, out-of-fold incremental R² over A0 on residualised MAGMA z
(×10⁻³, 95% CI):**

| Trait | ΔR² | Trait | ΔR² |
|---|---|---|---|
| RBC | 0.5 [−0.4, 1.6] | LYM | −0.3 [−1.4, 0.8] |
| MCH | 0.6 [−0.7, 2.1] | MONO | −0.3 [−1.2, 0.4] |
| MPV | −1.1 [−3.8, 0.4] | LDL | −0.2 [−0.5, 0.0] |
| PLT | −0.6 [−1.2, −0.1] | TG | −0.3 [−0.7, 0.0] |
| WBC | −0.0 [−0.1, 0.0] | T2D | −0.8 [−1.7, −0.1] |
| EOS | −0.1 [−0.5, 0.3] | SBP | −0.2 [−0.5, 0.0] |
| | | GGT | 0.0 [−0.1, 0.1] |

All C variants stay within ±1.3 × 10⁻³ of A0: k = 20, k = 100, no mask, the
whole-chromosome mask, and a random gene split. The partial correlation of C
with residualised z has a CI above 0 for RBC (0.024 [0.004, 0.046]) and MCH
(0.025 [0.003, 0.052]). That is a weak signal that does not survive as
better prediction. The inner cross-validation chose the largest penalty
(λ = 10⁶, which in effect reduces C to A0) in 42% of C fits.

**Pooled fine-mapping (Δ = C − A0, 95% CI):**

| Group (units / genes / positives) | AUPRC A0 | AUPRC C | ΔAUPRC | MH OR A0 | MH OR C | Δlog MH-OR |
|---|---|---|---|---|---|---|
| Erythroid/megakaryocyte (39 / 457 / 39) | 0.0816 | 0.0813 | −0.0003 [−0.0112, 0.0011] | 2.30 | 2.12 | −0.06 [−0.31, 0.07] |
| Lymphoid/myeloid (28 / 316 / 29) | 0.0979 | 0.0986 | 0.0007 [−0.0052, 0.0045] | 1.98 | 1.92 | −0.02 [−0.07, 0.00] |
| Non-blood (19 / 220 / 19) | 0.0846 | 0.0843 | −0.0003 [−0.0011, 0.0001] | 1.35 | 1.35 | 0.00 [0.00, 0.00] |

**Noise ceiling.** Arm C was refitted on each of the K562 essential and
GWPS screens, restricted to the 1,707 universe genes targeted in both.
- Score correlation between the two screens across the 13 traits: median
  0.42 (range 0.01 for SBP to 0.67 for RBC).
- Profile correlation between the screens, median per gene: 0.31, and 0.47
  in the strong-phenotype subset.

The two screens agree moderately on what C encodes. Noise in the profiles
alone does not explain the missing genetic signal.

## Post hoc: chance level and a positive control

Added on 2026-12-13, after the verdict; exploratory and not part of the rule.
The positive-control arm ranks genes by their raw MAGMA z, the quantity the
arms are fitted to predict. Same genes, units and resamples as above:

| Group (units / genes / positives) | Chance AUPRC | A0 | raw MAGMA z | ΔAUPRC MAGMA z − A0 [95% CI] |
|---|---|---|---|---|
| Erythroid/megakaryocyte (39 / 457 / 39) | 0.085 | 0.082 | 0.164 | +0.083 [−0.011, 0.197] |
| Lymphoid/myeloid (28 / 316 / 29) | 0.092 | 0.098 | 0.363 | +0.266 [+0.165, 0.358] |
| Non-blood (19 / 220 / 19) | 0.086 | 0.085 | 0.213 | +0.128 [+0.004, 0.439] |

The covariates alone (A0) rank causal genes at about chance level. On the
decisive erythroid/megakaryocyte group even the raw MAGMA z, which doubles the
AUPRC, has an interval that includes 0: with 39 units the test cannot reliably
detect a gain of that size. A failure of condition 1 is therefore weak
evidence against a small effect of arm C.

## Exploratory: arm B

Arm B describes a gene by how it responds as a readout across perturbations.
It was not part of the decision rule. It carries a small, consistent signal:
- ΔR² with a CI above 0 for PLT, WBC, LYM, MONO, LDL and GGT;
- partial correlation with a CI above 0 for 11 of 13 traits;
- a blood-minus-non-blood gain of +2.1 × 10⁻³ [0.45, 3.70] × 10⁻³.

Its pooled fine-mapping gains are positive, but every CI includes 0.

We do not pursue B, for two reasons:
- It also helps LDL and GGT, which points to generic gene-level information
  (co-expression, expression breadth) rather than perturbation biology.
- B describes how a gene responds to other perturbations, which is not
  something a model that predicts a gene's own knockdown profile provides.
  So it does not transfer to the predicted arms this phase was built to
  test.

## Deviations

1. The GWPS normalised pseudobulk contains 4,424 `+inf` entries in 73 readout
   columns (gem-group control SD of 0). They were set to 0, the control
   level. This was fixed after a crash and before any score existed.
2. 684 autosomal readout genes without GRCh37 coordinates could not be
   cis-masked and were dropped from C. 252 readout genes on X, Y or MT were
   kept, so C uses 7,564 of 8,248 readout genes.
3. B was cis-masked as well, which the protocol had left unspecified.
4. The inner cross-validation for λ reuses the outer-fold PCA and covariate
   residualisation. This affects the choice of λ only.

## Conclusion

Target-side PCA-50 K562 GWPS profiles, fitted with ridge to MAGMA z, did not
change locus rankings relative to covariates. On the decisive group the test
could not detect even the raw-MAGMA signal (positive-control CI includes 0),
so the result is inconclusive for the broader question of whether knockdown
profiles help prioritise GWAS genes.

## Limitations

- **Power:** 39 erythroid/megakaryocyte units can detect only large effects;
  the positive control (raw MAGMA z) is not significant there either. The
  CIs above do not exclude small gains.
- **One cell type:** K562 is erythroleukaemic. Other cell types might carry
  signal that K562 lacks.
- **MAGMA as released:** we used the Perturbscape MAGMA gene analysis
  without re-running it. Its gene coordinates appear to be gene bodies
  without flanking windows (0 kb), and we did not vary that choice.
- **FINEMAP not run:** the planned FINEMAP sensitivity analysis of the truth
  set was not run.
- **Condition 3:** the signed rule gives no CI for it, so it was judged on
  the point estimate. Its CI includes 0, and the verdict does not depend on
  it.
- **Condition 2 metric:** it was judged on incremental R². On partial
  correlation, two traits would pass, but condition 1 fails either way.

## What would change the conclusion

- A measured arm C that beats A0 on a larger truth set, for example more
  fine-mapped loci or other cohorts.
- Another cell type or screen where measured target-side profiles do carry
  signal.
- A target-side representation of knockdown profiles that captures
  trait-relevant programs better than PCA with a ridge.

Any of these would reopen the question of predicted arms. They would need a
new protocol committed before scoring, with a power check such as the
positive control above.

## Reproducibility

```bash
python -m sc_fm_bench.genetics.checkpoint --config configs/phase2/checkpoint0.yaml
python -m sc_fm_bench.genetics.gonogo --config configs/phase2/week2.yaml
```

| Item | Value |
|---|---|
| Configs | `configs/phase2/checkpoint0.yaml`, `configs/phase2/week2.yaml` |
| Code | `src/sc_fm_bench/genetics/` at commit 836f570 (decision); 70c53cc (rerun with the post hoc block, identical primary values) |
| Outputs | `data/phase2/week2/results.json`, `data/phase2/week2/scores.parquet` |
| Input data | URLs, licences and checksums in `src/sc_fm_bench/genetics/registry.py`; the fine-mapping release states no licence and is not redistributed |
| Compute, week-2 run | 154.8 s CPU, 154.7 s wall, peak RSS 2,865 MiB (about 3.0 GB), CPU only; rerun at 70c53cc 156.0 s CPU, 154.5 s wall, 2,868 MiB |
