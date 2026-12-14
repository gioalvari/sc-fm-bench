# Phase 2 protocol

Status: **Closed (no-go)**, 2026-12-11; post hoc additions dated 2026-12-13.

History. The sections up to "Go/no-go 1" were written on 2026-12-11 during
weeks 0-1 (data assembly and checkpoint 0, commit 3f53a61), before any arm
was scored against genetic truth. The go/no-go rule was committed in git at
5de2642 (2026-12-11), before any score was computed; the first scores were
committed at 836f570. The document was not registered with an external
registry, so its timing rests on the git history only. The general rules of
[`PROTOCOL.md`](../PROTOCOL.md) apply; changes after scoring are reported as
deviations or labelled post hoc.

## Question

Do predicted perturbation profiles carry GWAS gene-prioritisation signal for
genes that were never perturbed in training?

The design is target-side and PoPS-style: each candidate gene `g` is
described by features of *its own knockdown* (measured or predicted), and a
cross-fitted ridge model scores how well those features rank causal genes at
GWAS loci. This complements Perturbscape (Turhan ... Dey, bioRxiv,
doi:10.64898/2026.11.03.762080), which works on the readout side, using
programs learned from measured screens. We make no claim over PoPS or
Perturbscape unless the predicted arm beats its own input embeddings (D > E,
below).

## Data sources and licences

Checksums, sizes and URLs are in `src/sc_fm_bench/genetics/registry.py`.
Files live under `data/phase2/raw/` (git-ignored).

| Source | Content | Licence |
|---|---|---|
| Replogle et al. 2022, figshare 20029387 | K562 GWPS and K562 essential pseudobulk, gemgroup z-normalised (`*_normalized_bulk_01.h5ad`) | CC BY 4.0 |
| Perturbscape, Zenodo 22959154 | `MAGMA_outputs.zip` (MAGMA v1.08, 57 GWAS, Entrez IDs, GRCh37 NCBI 37.3); `Perturbscape_TRS_pathways.txt` (context only) | CC BY 4.0 |
| UK Biobank 94-trait fine-mapping, release 1.1 (Finucane lab data page, Dropbox) | SuSiE + FINEMAP PIPs and 95% credible sets, hg19 | **No licence stated: unverified, do not redistribute.** Used for private analysis only |
| Open Targets Genetics gold standards 191108 | Curated GWAS causal genes | Apache-2.0 |
| HGNC complete set (official Google Cloud Storage copy, last modified 2026-12-08) | Entrez / Ensembl / symbol mapping | CC0 |
| Ensembl VEP REST, GRCh37 (`grch37.rest.ensembl.org`) | Canonical-transcript consequences of fine-mapped variants (cached) | Ensembl terms of use |

The EBI FTP mirror of HGNC could not be reached, so the official GCS
download linked from genenames.org was used.

### Facts established from the data

- **GWPS pseudobulk:** 11,258 rows x 8,248 readout genes (Ensembl IDs, with
  `gene_name`). There are 585 non-targeting rows and 10,673 targeting rows;
  17 targeting rows have no Ensembl ID. The rows cover 9,852 unique target
  genes, and 785 genes have more than one row (`P1` and `P2` stored
  separately, or explicit transcript accessions such as `NM_001159524`).
- **Per-row metadata in both screens:** `UMI_count_unfiltered`,
  `num_cells_unfiltered`, `num_cells_filtered`, `control_expr`, `fold_expr`
  (target expression remaining; knockdown = 1 − `fold_expr`), `pct_expr`,
  `core_control`, `mean_leverage_score`, `std_leverage_score`,
  `energy_test_p_value`, `anderson_darling_counts`, `mann_whitney_counts`
  (DE counts), `z_gemgroup_UMI`, `mitopercent`, `TE_ratio`, `cnv_score_z`.
  Knockdown efficiency and strong-phenotype inputs are therefore available in
  the bulk files. No separate summary table is needed.
- **There is no essential flag in the GWPS file.** `essential` = the gene is
  a target in the K562 essential screen (2,057 unique target genes).
- **MAGMA:** the blood and non-blood traits used here are the
  `UKB_460K.*` analyses (median N ≈ 422k-459k). There is no height trait in
  the archive.
- **Fine-mapping:** GWAS on up to 361,194 white-British UK Biobank
  participants (BOLT-LMM or SAIGE), hg19; the MHC is excluded. MAGMA and the
  fine-mapping are both UK Biobank on GRCh37/hg19. **The samples overlap but
  are not identical (UKB_460K Europeans vs white British).** MAGMA z is a
  feature, so the residual winner's-curse coupling with the truth is limited
  to arm A1 and is the same for every arm compared against A1.
- **There is no mean platelet volume in the fine-mapping release.**
  MPV is kept for MAGMA-based analyses only.

## Gene universe

U = GWPS perturbed targets ∩ GWPS readout genes ∩ MAGMA genes, all mapped to
HGNC Ensembl IDs.

- **One row per target gene:** keep the `P1P2` row; otherwise the row with
  the lowest `fold_expr`; ties go to the row with more filtered cells.
- **ID mapping:** Ensembl IDs that are not in HGNC are rescued by an
  unambiguous approved symbol, then by a previous symbol. Entrez IDs map
  through HGNC `entrez_id`.
- **Stop rule:** stop if any ID-mapping step loses more than 15%. Set
  intersections are design attrition and are reported, not gated.

## Arms

| Arm | Features of gene `g` |
|---|---|
| A0 | Covariates only (below) |
| A1 | A0 + context: MAGMA raw z, nearest-gene indicator, PoPS score if available |
| B | Readout row of `g` (how `g` responds to all perturbations), PCA fitted in-fold |
| C | Measured knockdown profile Δ_g with cis-mask: readout genes within ±1 Mb of `g` removed. Whole-chromosome mask as robustness, unmasked once. PCA in-fold. Upper bound |
| D1 | `train_mean` predicted Δ_g (null predictor) |
| D2 | `linear` predicted Δ_g |
| D3 | `linear_scgpt_pert` predicted Δ_g |
| E2 / E3 | The input embeddings of D2 / D3 themselves (attribution control) |

GEARS is excluded; only a cost estimate is reported.

**Headline contrasts:**
- C − A0: does a measured knockdown carry signal?
- D − E: does the predictor add anything beyond its inputs?
- D / C: share of the measured signal that is recovered.

**Unpenalised covariates (all arms):**
- log control expression of `g`
- essential flag
- knockdown efficiency
- ‖Δ_g‖ or DE count (`anderson_darling_counts`)
- log gene length
- log NSNPS and NPARAM (MAGMA)
- local gene density (genes within ±1 Mb)

## Strong-phenotype subset (fixed a priori, measured data only)

`energy_test_p_value < 0.05` and `anderson_darling_counts >= 50`. This
approximates the "strong transcriptional phenotype" set of Replogle et al.
2022.

## Cross-fitting

- **Folds:** six chromosome groups (K = 6), balanced greedily by universe
  gene count and fixed now:

  | Group | Chromosomes |
  |---|---|
  | 0 | 1, 9, 13 |
  | 1 | 2, 6, 14 |
  | 2 | 7, 15, 19, 21 |
  | 3 | 4, 5, 17, 20 |
  | 4 | 3, 10, 16, 22 |
  | 5 | 8, 11, 12, 18 |

- **What is fitted in-fold:** PCA, embeddings and the D predictors are
  refitted with the held-out group's genes removed from training.
- **Scoring:** a LOCO ridge (leave one chromosome group out) on out-of-fold
  features.
- **Robustness:** a random gene split, reported once.

## Truth

**Primary:**
- **Positives:** Weeks-style genes hit by a fine-mapped coding variant.
  - SuSiE PIP > 0.5; variants flagged `LD_HWE` or `LD_SV` are dropped.
  - The consequence on the gene's canonical transcript (Ensembl VEP GRCh37)
    must be in {missense, stop gained/lost, start lost, frameshift, in-frame
    insertion/deletion, protein altering, splice donor/acceptor}.
  - Variants hitting more than one gene are dropped as ambiguous.
- **Loci:** each SuSiE 95% credible set (and each PIP > 0.5 variant outside a
  credible set) spans [min, max] position, padded by ±500 kb. Overlapping
  windows are merged per trait.
- **Negatives:** every other universe gene overlapping the locus.
- **Evaluable locus:** at least one positive and at least one negative in U.
- **Sensitivity:** FINEMAP PIPs instead of SuSiE.

**Secondary:** Open Targets gold standards restricted to U, with a
sentinel ±500 kb locus.

**Excluded:** any K562-derived truth (for example ENCODE-rE2G), because it
would be circular.

## Traits and expected ordering (fixed before scoring)

| Group | MAGMA (`UKB_460K.*`) | Fine-mapping code |
|---|---|---|
| erythroid / megakaryocyte | blood_RED_COUNT, blood_MEAN_CORPUSCULAR_HEMOGLOBIN, blood_MEAN_PLATELET_VOL, blood_PLATELET_COUNT | RBC, MCH, —, Plt |
| lymphoid / myeloid | blood_WHITE_COUNT, blood_EOSINOPHIL_COUNT, blood_LYMPHOCYTE_COUNT, blood_MONOCYTE_COUNT | WBC, Eosino, Lym, Mono |
| non-blood controls | biochemistry_LDLdirect, biochemistry_Triglycerides, disease_T2D, bp_SYSTOLICadjMEDz, biochemistry_GammaGlutamyltransferase | LDLC, TG, T2D, SBP, GGT |

Bilirubin is not used as a non-blood control, because red-cell turnover
drives it.

**Ordering of the effect, fixed before scoring:** erythroid/megakaryocyte >
lymphoid/myeloid > non-blood.

**Correlated-trait clusters used for deduplication:**
- erythroid: RBC, MCH
- megakaryocyte: Plt (MPV)
- leukocyte: WBC, Eosino, Lym, Mono
- lipid: LDLC, TG
- T2D, SBP and GGT: one cluster each

## Statistical unit and power rule (checkpoint 0 picks the primary metric)

- **Unit:** a unique locus. Evaluable loci from traits in the same cluster
  (pooled across clusters for the overall count) are merged when they share a
  positive gene on the same chromosome.
- **Uncertainty:** chromosome block bootstrap.
- **Rule**, applied to the count of unique blood loci (both blood groups,
  traits with fine-mapping):
  - ≥ 150: locus top-1 / top-2 accuracy is primary.
  - 50-150: gene-level AUPRC + top-decile enrichment is primary, pooled with
    Cochran-Mantel-Haenszel across traits.
  - < 50: held-out-chromosome prediction of covariate-residualised MAGMA z is
    primary (about 7k genes x traits).

## Decision rules

- **Go/no-go 1 (week 2, not now; signed off 2026-12-11):** proceed only if
  all three hold:
  1. on the pooled erythroid/megakaryocyte group (39 unique loci; CMH-pooled
     gene-level AUPRC and top-decile enrichment), C beats A0 with a
     chromosome-block bootstrap 95% CI excluding 0;
  2. on held-out-chromosome prediction of covariate-residualised MAGMA z, C
     beats A0 with a CI excluding 0 in at least 2 of the 4
     erythroid/megakaryocyte traits (RBC, MCH, PLT, MPV);
  3. the C - A0 gain is larger on blood traits than on the non-blood
     controls.

  Per-trait fine-mapping results are reported as descriptive only. With 39
  loci only large effects are detectable; if any condition fails, stop and
  write a negative note.
- **Checkpoint 2:** D2/D3 beat D1 on profile metrics in the strong subset.
- **Noise ceiling:** agreement of measured-profile (arm C) scores between the
  K562 essential and GWPS screens on the genes in both.

## Fixed before any predicted-arm result is seen

The universe, the row-collapse rule, the strong-subset rule, the covariate
list, the cis-mask, the chromosome groups, the truth definitions (thresholds,
consequence set, padding), the trait list and ordering, the dedupe clusters,
the power rule and the decision rules above. All are encoded in
`configs/phase2/checkpoint0.yaml` and `src/sc_fm_bench/genetics/`.

## Checkpoint 0 results

Reproduce with `python -m sc_fm_bench.genetics.checkpoint --config
configs/phase2/checkpoint0.yaml`. This writes `data/phase2/checkpoint0.json`,
`universe.parquet` and `truth_finemap.parquet`.

**Universe construction:**

| Step | In | Out | Loss | Note |
|---|---:|---:|---:|---|
| GWPS target Ensembl → HGNC | 9,852 | 9,849 | 0.03% | 12 rescued by symbol |
| GWPS readout Ensembl → HGNC | 8,248 | 8,191 | 0.7% | 7 rescued |
| MAGMA Entrez → HGNC Ensembl | 16,893 | 16,756 | 0.8% | |
| targets ∩ readout genes | 9,849 | 7,683 | 22% | design attrition (readout = expressed genes) |
| ∩ MAGMA genes | 7,683 | 7,091 | 7.7% | |

- **|U| = 7,091**, and no mapping step crossed the 15% stop rule.
- **Strong-phenotype subset in U:** 1,719 genes (24.2%).
- **Genes in U that are also essential-screen targets (noise ceiling):**
  1,707, of which 1,092 are strong.
- **Chromosome-group sizes:** 1,197 / 1,090 / 1,150 / 1,257 / 1,233 / 1,164.

**Fine-mapping truth (SuSiE, PIP > 0.5):**
- 2,021 unique high-PIP variants across the 12 traits.
- 1,603 of them have a canonical-transcript consequence.
- 258 variant-gene pairs are coding.

| Trait | MAGMA genes in U | FM loci | Coding PIP>0.5 variants | Positive genes (any / in U) | Loci with ≥1 positive in U | Evaluable loci |
|---|---:|---:|---:|---:|---:|---:|
| RBC | 7,091 | 368 | 37 | 35 / 16 | 16 | 15 |
| MCH | 7,091 | 355 | 32 | 28 / 13 | 13 | 13 |
| MPV | 7,091 | — | — | — | — | — |
| PLT | 7,091 | 453 | 47 | 41 / 17 | 17 | 17 |
| WBC | 7,091 | 366 | 35 | 31 / 11 | 11 | 11 |
| EOS | 7,091 | 344 | 25 | 24 / 9 | 9 | 9 |
| LYM | 7,091 | 353 | 30 | 29 / 12 | 11 | 11 |
| MONO | 7,091 | 340 | 35 | 30 / 8 | 8 | 8 |
| LDL | 7,091 | 232 | 38 | 32 / 8 | 8 | 8 |
| TG | 7,091 | 235 | 25 | 20 / 1 | 1 | 1 |
| T2D | 7,091 | 39 | 2 | 2 / 2 | 2 | 2 |
| SBP | 7,091 | 220 | 13 | 11 / 3 | 3 | 3 |
| GGT | 7,091 | 303 | 33 | 27 / 8 | 8 | 8 |

**Unique loci after deduplication:**

| Level | Units |
|---|---|
| Cluster | erythroid 27, megakaryocyte 17, leukocyte 28, lipid 9, liver enzyme 8, blood pressure 3, T2D 2 |
| Group | erythroid/megakaryocyte 39, lymphoid/myeloid 28, non-blood 19 |
| Blood, pooled | 56 |

**Positives in U that fall in the strong subset:** 1-2 per blood trait
(11 trait-gene pairs across all traits).

**Open Targets secondary set, restricted to U (genes / evaluable loci):**

| Group | Genes in U | Evaluable loci |
|---|---:|---:|
| erythroid/megakaryocyte | 6 | 5 |
| lymphoid/myeloid | 0 | 0 |
| non-blood | 18 | 18 |

It is too small to serve as more than a sanity check for blood traits.

**Recommended primary metric (power rule, 56 pooled blood units):**
gene-level AUPRC + top-decile enrichment, CMH-pooled across traits.

### Open issues for sign-off

1. **Go/no-go 1 is per trait, but per-trait truth is thin.** Each
   erythroid/megakaryocyte trait has 13-17 evaluable loci, so per-trait
   chromosome-bootstrap CIs will be wide. Options:
   - (a) keep the per-trait rule and accept low power;
   - (b) evaluate go/no-go on the CMH-pooled erythroid/megakaryocyte group
     (39 units);
   - (c) use the residualised-MAGMA-z arm per trait for go/no-go.

   **Resolved 2026-12-11:** (b) as primary, combined with (c) on at least
   2 of 4 traits and the blood-versus-control condition; see Decision rules.
2. **The strong subset holds very few fine-mapped positives** (about 1-2 per
   trait), so genetics metrics inside the strong subset are not powered. The
   strong subset is used for checkpoint 2 (profile metrics) only.
3. **MPV has no fine-mapped truth.** It is MAGMA-only.
4. **The MAGMA and fine-mapping samples overlap but differ** (UKB_460K vs
   white British); see the data facts above.
5. **The fine-mapping licence is unverified.** No derived per-variant tables
   may be redistributed.
6. **PoPS scores for A1 are not yet assembled.** They are optional per the
   design.

## Week 2: measured upper bound and go/no-go 1

Run 2026-12-11. Measured arms only (A0, B, C); no predicted arm (D, E) was
built or scored. Reproduce with `python -m sc_fm_bench.genetics.gonogo
--config configs/phase2/week2.yaml`. This writes
`data/phase2/week2/results.json` and `scores.parquet`. All choices below were
fixed in that config and in `src/sc_fm_bench/genetics/` before the first
scored run; the only change after a run was the handling of non-finite values
(deviation 1), made after a crash and before any score existed.

**Verdict: NO-GO.** The measured knockdown profile (arm C) adds no
detectable GWAS gene-prioritisation signal over the covariates. Under the
signed-off rule, phase 2 stops here and the next step is a negative note.

### Method as run

- **Folds:** the six chromosome groups fixed above. PCA, covariate
  residualisation and the ridge are fitted on the training groups only. Genes
  in the held-out group are scored.
- **A0:** OLS of MAGMA z on standardised covariates plus an intercept:
  - log control expression
  - essential flag
  - knockdown
  - log(1 + DE count) (the DE count was chosen over ‖Δ_g‖)
  - log gene length
  - log NSNPS and NPARAM (from that trait's MAGMA run)
  - local gene density
- **C:** the GWPS pseudobulk row Δ_g of the target. Readout genes whose body
  lies within ±1 Mb of the target body are set to 0, the control level of the
  z-normalised data. PCA uses k = 50, fitted in-fold (randomised SVD).
  - Sensitivity: k = 20 and k = 100.
  - Robustness: unmasked, whole-chromosome mask, and a random six-fold gene
    split.
- **B:** the readout column of `g` across the 7,091 universe perturbations,
  with the same ±1 Mb mask applied to the perturbed targets, and PCA k = 50
  in-fold.
- **Score:** a ridge of MAGMA z on standardised PCs, with covariates
  unpenalised. It is implemented exactly via Frisch-Waugh-Lovell: z and the
  PCs are residualised on the covariates in-fold.
  - λ comes from a 15-value grid (0.1 to 10⁶) chosen by
    leave-one-group-out CV on the training groups.
  - The score is the out-of-fold predicted z.
- **z metric (conditions 2 and 3):** out-of-fold incremental R² over A0,
  `ΔR² = (Σỹ² − Σ(ỹ − s̃)²) / Σ(z − z̄)²`. Here ỹ is the in-fold
  covariate-residualised z and s̃ = ŷ_arm − ŷ_A0. ΔR² can be negative when the
  arm predicts worse than A0. The partial correlation r(ỹ, s̃) is reported as
  secondary.
- **Fine-mapping metric (condition 1):** for each deduplicated unit (group
  level, as in checkpoint 0), take the locus of the highest-priority trait
  (RBC > MCH > PLT > …).
  - Scores are converted to within-trait universe percentiles.
  - Pooled AUPRC is computed over all genes of the representative loci.
  - Top-decile enrichment is the Cochran-Mantel-Haenszel odds ratio with
    loci as strata; 0.5 is added to the pooled MH numerator and denominator
    for the paired log difference.
- **Uncertainty:** 2,000 chromosome block resamples (22 autosomes), paired
  across arms, percentile 95% CIs, seed 20261211.
- **Decision operationalisation:**
  - Condition 1 requires the lower CI of both ΔAUPRC and Δlog MH-OR
    (C − A0) to be above 0.
  - Condition 2 requires the lower CI of ΔR² to be above 0 in at least 2 of
    RBC, MCH, PLT and MPV.
  - Condition 3 requires the point estimate of (mean ΔR² over the 8 blood
    traits − mean over the 5 non-blood traits) to be above 0, since the rule
    states no CI.

### Deviations and data handling

1. **Non-finite values:** the GWPS normalised pseudobulk holds 4,424 `+inf`
   entries in 73 readout columns, where the gem-group control SD is 0. They
   are set to 0, the control level. The essential screen has none.
2. **Readout genes without coordinates:** 684 autosomal readout genes have
   no GRCh37 coordinates (not in MAGMA), so they cannot be cis-masked. They
   are dropped from C.
   - 252 readout genes on X, Y or MT (from the HGNC location) are kept,
     because they can never be cis to an autosomal target.
   - C therefore uses 7,564 of the 8,248 readout genes. On average 13.2
     readout genes per target are masked (408.8 with the whole-chromosome
     mask).
3. **B is cis-masked as well,** on its perturbation axis, which the protocol
   left unspecified. This keeps B and C symmetric.
4. **λ selection reuses outer-fold PCA and residualisation** inside the
   inner CV. Both are unsupervised or covariate-only, so this affects only the
   choice of λ, not out-of-fold scores.

### Results

**Residualised MAGMA z, out-of-fold ΔR² over A0 (×10⁻³) [95% CI]**, with the
partial r over A0 [95% CI] in the last two columns:

| Trait | C (k=50) | B | C partial r | B partial r |
|---|---|---|---|---|
| RBC | 0.5 [−0.4, 1.6] | 1.4 [−0.5, 3.2] | 0.024 [0.004, 0.046] | 0.038 [0.014, 0.060] |
| MCH | 0.6 [−0.7, 2.1] | 1.0 [−0.3, 2.1] | 0.025 [0.003, 0.052] | 0.033 [0.015, 0.049] |
| MPV | −1.1 [−3.8, 0.4] | 3.7 [−0.0, 7.0] | 0.004 [−0.008, 0.021] | 0.062 [0.038, 0.088] |
| PLT | −0.6 [−1.2, −0.1] | 5.4 [2.2, 8.6] | −0.038 [−0.060, −0.005] | 0.075 [0.053, 0.096] |
| WBC | −0.0 [−0.1, 0.0] | 3.2 [0.5, 5.7] | −0.012 [−0.021, 0.007] | 0.058 [0.036, 0.079] |
| EOS | −0.1 [−0.5, 0.3] | 2.6 [−0.1, 4.9] | −0.001 [−0.020, 0.019] | 0.052 [0.021, 0.077] |
| LYM | −0.3 [−1.4, 0.8] | 3.0 [0.5, 5.5] | 0.001 [−0.020, 0.034] | 0.056 [0.034, 0.083] |
| MONO | −0.3 [−1.2, 0.4] | 2.1 [0.2, 3.9] | −0.003 [−0.022, 0.022] | 0.047 [0.024, 0.069] |
| LDL | −0.2 [−0.5, 0.0] | 2.5 [0.7, 4.1] | −0.014 [−0.040, 0.005] | 0.052 [0.030, 0.072] |
| TG | −0.3 [−0.7, 0.0] | 0.3 [−0.9, 1.3] | −0.023 [−0.055, 0.009] | 0.019 [0.001, 0.039] |
| T2D | −0.8 [−1.7, −0.1] | −0.4 [−1.5, 0.4] | −0.019 [−0.038, 0.001] | −0.001 [−0.026, 0.022] |
| SBP | −0.2 [−0.5, 0.0] | −0.5 [−1.9, 0.7] | −0.018 [−0.043, 0.006] | 0.003 [−0.020, 0.026] |
| GGT | 0.0 [−0.1, 0.1] | 1.7 [0.1, 3.2] | 0.001 [−0.026, 0.027] | 0.042 [0.021, 0.062] |

The C robustness and sensitivity variants (k = 20, k = 100, unmasked,
whole-chromosome mask, random split) all have ΔR² within ±1.3 × 10⁻³, and
none has a lower CI above 0 on any erythroid/megakaryocyte trait except
whole-chromosome-masked RBC (ΔR² 1.0 × 10⁻³, lower bound 0.02 × 10⁻³; one
trait, so it would not meet condition 2 either). The ridge chose the largest
λ (10⁶, effectively A0) in 42% of C fits, against 1% of B fits.

**Fine-mapping, pooled over deduplicated units (Δ = arm − A0, [95% CI]):**

| Group (units / genes / positives) | Arm | AUPRC | ΔAUPRC | MH OR (top decile) | Δlog MH-OR |
|---|---|---|---|---|---|
| erythroid/megakaryocyte (39 / 457 / 39) | A0 | 0.0816 | — | 2.30 | — |
| | B | 0.0863 | 0.0047 [−0.0013, 0.0497] | 3.42 | 0.36 [−0.36, 1.61] |
| | C | 0.0813 | −0.0003 [−0.0112, 0.0011] | 2.12 | −0.06 [−0.31, 0.07] |
| lymphoid/myeloid (28 / 316 / 29) | A0 | 0.0979 | — | 1.98 | — |
| | B | 0.1085 | 0.0106 [−0.0012, 0.0384] | 1.86 | −0.06 [−0.22, 0.08] |
| | C | 0.0986 | 0.0007 [−0.0052, 0.0045] | 1.92 | −0.02 [−0.07, 0.00] |
| non-blood (19 / 220 / 19) | A0 | 0.0846 | — | 1.35 | — |
| | B | 0.0868 | 0.0022 [−0.0149, 0.0091] | 1.56 | 0.11 [−0.18, 0.29] |
| | C | 0.0843 | −0.0003 [−0.0011, 0.0001] | 1.35 | 0.00 [0.00, 0.00] |

Per-trait fine-mapping AUPRC and MH odds ratios are descriptive only. They
are in `results.json` (`fine_mapping_per_trait_descriptive`), with 1-17 loci
per trait.

**Noise ceiling:**
- Scope: arm C was refitted separately on each screen, restricted to the
  1,707 universe genes targeted in both the K562 essential and GWPS screens.
- Correlation of the two screens' residual scores, per trait: 0.01 (SBP) to
  0.67 (RBC), median 0.42.
- Δ_g profile correlation between screens on 7,524 common readout genes,
  median per gene: 0.31 overall, 0.47 in the strong subset.

The screens therefore agree moderately on what C encodes. The lack of
genetic signal is not explained by profile noise alone.

### Go/no-go 1 evaluation

| Condition | Evidence | Result |
|---|---|---|
| 1. Pooled erythroid/megakaryocyte, C − A0 | ΔAUPRC −0.0003 [−0.0112, 0.0011]; Δlog MH-OR −0.06 [−0.31, 0.07] | **fail** |
| 2. ΔR², C − A0, CI > 0 in ≥ 2 of RBC, MCH, PLT, MPV | 0 of 4 pass | **fail** |
| 3. Mean C − A0 gain, blood minus non-blood | +0.10 × 10⁻³ [−0.40, 0.67] × 10⁻³ (blood −0.18, non-blood −0.28) | pass (point estimate only) |

**Verdict: NO-GO.** The verdict does not depend on how condition 2 is
operationalised. With the secondary partial correlation, RBC and MCH would
pass condition 2, but condition 1 fails either way.

### Exploratory (not part of the decision)

Arm B (how gene `g` responds across perturbations) carries a small but
consistent signal:
- ΔR² CI above 0 for PLT, WBC, LYM, MONO, LDL and GGT.
- Partial r CI above 0 for 11 of 13 traits.
- Blood-minus-non-blood ΔR² gain of +2.1 × 10⁻³ [0.45, 3.70] × 10⁻³.

Its pooled fine-mapping gains are positive but have CIs including 0. Because
B also helps the non-blood traits LDL and GGT, part of it is probably generic
gene-level information (co-expression, expression breadth) rather than
perturbation biology. Following up on this would be a new, separately
question written down before it is scored; it does not rescue go/no-go 1,
which is about arm C.

### Post hoc: chance level and positive control (added 2026-12-13)

Added after the go/no-go outcome, at a reviewer's request; exploratory, not
part of the rule (`results.json`, key `post_hoc_exploratory`; code at
70c53cc). Same genes, units and chromosome resamples as the pooled table
above. *Chance* is the AUPRC of a random ranking (share of positive genes).
The positive-control arm `MAGMA_z` ranks genes by their raw MAGMA z, the
quantity arms A0-C are fitted to predict; it asks whether this test can
detect a signal that is known to be there.

| Group (units / genes / positives) | Chance | AUPRC A0 | AUPRC MAGMA_z | ΔAUPRC MAGMA_z − A0 [95% CI] | Δlog MH-OR [95% CI] |
|---|---|---|---|---|---|
| erythroid/megakaryocyte (39 / 457 / 39) | 0.085 | 0.082 | 0.164 | +0.083 [−0.011, 0.197] | +1.03 [−0.16, 2.22] |
| lymphoid/myeloid (28 / 316 / 29) | 0.092 | 0.098 | 0.363 | +0.266 [+0.165, 0.358] | +1.82 [+0.85, 3.68] |
| non-blood (19 / 220 / 19) | 0.086 | 0.085 | 0.213 | +0.128 [+0.004, 0.439] | +1.11 [−0.62, 2.85] |

A0 ranks causal genes at about chance level in every group. **Power:** on
the decisive erythroid/megakaryocyte group, even the raw MAGMA z, which
roughly doubles the AUPRC, has a ΔAUPRC interval that includes 0. With 39
units and 39 positive genes, the pooled test cannot reliably detect a gain of
that size, so condition 1 could only have passed for an effect larger than
the one carried by the GWAS signal itself.

### Compute

| Item | Value |
|---|---|
| CPU time | 155 s, single process |
| Wall time | 155 s |
| Peak RSS | 2,865 MiB (about 3.0 GB) |
| Machine | Apple-silicon laptop, CPU only |

The rerun with the post hoc block (70c53cc, 2026-12-13) took 156.0 s CPU,
154.5 s wall and 2,868 MiB; every value of the original run (z metrics,
contrasts, pooled fine-mapping, noise ceiling, verdict) is identical.

## Status: closed (no-go)

Closed 2026-12-11. Go/no-go 1 failed (conditions 1 and 2), so phase 2 stops
at the measured upper bound. Predicted arms D and E were not built or scored.
Arm B is not pursued; it stays exploratory.

Conclusion. Target-side PCA-50 K562 GWPS profiles, fitted with ridge to
MAGMA z, did not change locus rankings relative to covariates. On the
decisive group the test could not detect even the raw-MAGMA signal (the
positive-control CI includes 0), so the result is inconclusive for the
broader question of whether knockdown profiles help prioritise GWAS genes.
The write-up is [`PHASE2_NOTE.md`](PHASE2_NOTE.md).
