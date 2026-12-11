# Phase 2 pre-registration protocol (DRAFT)

Status: **DRAFT pre-registration**, 2026-12-11. Weeks 0-1 only (data assembly
and checkpoint 0). Nothing in this document has been informed by any score of
a measured or predicted arm against genetic truth; no model has been fitted.
Once signed off, the general rules of [`PROTOCOL.md`](../PROTOCOL.md) apply.
Changing something after that is a deviation and is reported with the
original result.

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

## Traits and pre-registered ordering

| Group | MAGMA (`UKB_460K.*`) | Fine-mapping code |
|---|---|---|
| erythroid / megakaryocyte | blood_RED_COUNT, blood_MEAN_CORPUSCULAR_HEMOGLOBIN, blood_MEAN_PLATELET_VOL, blood_PLATELET_COUNT | RBC, MCH, —, Plt |
| lymphoid / myeloid | blood_WHITE_COUNT, blood_EOSINOPHIL_COUNT, blood_LYMPHOCYTE_COUNT, blood_MONOCYTE_COUNT | WBC, Eosino, Lym, Mono |
| non-blood controls | biochemistry_LDLdirect, biochemistry_Triglycerides, disease_T2D, bp_SYSTOLICadjMEDz, biochemistry_GammaGlutamyltransferase | LDLC, TG, T2D, SBP, GGT |

Bilirubin is not used as a non-blood control, because red-cell turnover
drives it.

**Pre-registered ordering of the effect:** erythroid/megakaryocyte >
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
