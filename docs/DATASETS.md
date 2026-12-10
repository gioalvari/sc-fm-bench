# Datasets

All datasets come from the scPerturb harmonised collection on Zenodo,
record [13350497](https://zenodo.org/records/13350497) (version 1.4,
CC-BY-4.0). Files are downloaded with `scfmbench download <key>` into
`$SCFMBENCH_DATA_DIR` (default `./data/raw`), streamed to a `.part` file that
is resumed on interruption, and verified by size and MD5 before use.

| Key | File | Bytes | MD5 | Inspected |
| --- | --- | ---: | --- | --- |
| `norman2019` | `NormanWeissman2019_filtered.h5ad` | 698,680,199 | `c870e6967d91c017d9da827bab183cd6` | yes |
| `replogle2022_rpe1` | `ReplogleWeissman2022_rpe1.h5ad` | 1,236,886,900 | `cc7f1ec50aeb3a3e1b4a6cfa713d80fa` | no |
| `replogle2022_k562_essential` | `ReplogleWeissman2022_K562_essential.h5ad` | 1,546,729,675 | unknown (logged on first download) | no |
| `norman2019_scfoundation` | `gse133344_k562gi_oe_pert227_84986_19264_withtotalcount.h5ad.zip` (figshare) | 614,079,631 | `f9c76065fafa43303dae3f80fe4587a8` | yes |

`norman2019_scfoundation` is the exception to the scPerturb source: the
scFoundation reprocessing of Norman et al. 2019 on figshare (article
[24049200](https://doi.org/10.6084/m9.figshare.24049200) v3, file 44477939;
no license stated on the record), the copy used by Ahlmann-Eltze, Huber &
Anders (Nat Methods 2025). The zip holds one 2.18 GB `.h5ad`, extracted next
to the archive on first use. See "norman2019_scfoundation" below.

The two Replogle files use the same scPerturb harmoniser as Norman (`obs`
column `perturbation`, control label `control`, combination separator `_`).
That assumption has **not** been checked against the files yet; inspect them
and update this page before using them.

## Shared convention after harmonisation

- `.X`: `log1p(normalize_total(target_sum=1e4))`, sparse float32
  (implemented with numpy/scipy, equivalent to the scanpy recipe). CSC input
  such as the scPerturb files stays CSC; the prepared hand-off file is CSR.
- `layers["counts"]`: raw counts as distributed (not copied: the same matrix
  object as the source `.X`).
- `obs["total_counts"]`: library size per cell over all genes.
- `obs["perturbation"]`: `control`, `A` (single) or `A+B` (combination, gene
  symbols sorted alphabetically). The source label is kept in
  `obs["perturbation_raw"]`.
- `var_names`: gene symbols (made unique).

## norman2019 (inspected)

Norman et al. 2019, *Science*: CRISPRa single and pairwise perturbations in
K562 cells. Facts read from the downloaded file:

- 111,445 cells x 33,694 genes. `.X` is a CSC float32 matrix holding raw
  integer UMI counts (361,582,621 non-zeros, max 1,497 in the first cells
  sampled). No layers, `obsm` or `uns`.
- `var` index: gene symbols (no duplicates). Columns: `ensemble_id`,
  `ncounts`, `ncells`.
- `obs` columns: `guide_id`, `read_count`, `UMI_count`, `coverage`,
  `gemgroup` (8 groups), `good_coverage`, `number_of_cells`, `tissue_type`,
  `cell_line`, `cancer`, `disease`, `perturbation_type`, `celltype`,
  `organism`, `perturbation`, `nperts`, `ngenes`, `ncounts`, `percent_mito`,
  `percent_ribo`.
- `obs["perturbation"]`: 237 labels = `control` (11,855 cells, four NegCtrl
  guide pairs) + 105 single-gene + 131 two-gene labels. Combinations use `_`
  as separator, e.g. `CEBPE_RUNX1T1`; 56 of the 131 are not in alphabetical
  order. `nperts` is 0/1/2 accordingly. Cells per label: min 54, median 354.
- 105 distinct target genes; 102 are present in `var`. `C19orf26`,
  `C3orf72` and `KIAA1804` are missing (outdated symbols: current names
  CBARP, FOXL2NB, MAP3K21). They are therefore not force-included in the
  gene set, and the `linear` baseline is configured with
  `on_missing_gene: control` for them.
- `guide_id` looks like `ARID1A_NegCtrl0;ARID1A_NegCtrl0`.
- 6,938 cells have `good_coverage == False` and `number_of_cells == 0` but
  still carry a perturbation label (672 of them control). All cells in the
  scPerturb "filtered" file are kept; no additional QC is applied.
- Total counts per cell (`ncounts`): min 3,679, median 13,855, max 64,352.

These counts (105 singles, 131 combinations) match GEARS' Norman dataset;
the condition sets are compared in the next section.

## Split fidelity vs GEARS

Reference: GEARS 0.1.2 `PertData.load("norman")`, which downloads
`norman.zip` from Harvard Dataverse (file 6154020, 168,758,985 bytes, MD5
`cdc41d6050e619c37fd9dd44d440e2b4`; contains `norman/perturb_processed.h5ad`
and `norman/go.csv`) plus the GO graph files `gene2go_all.pkl` (6153417) and
`essential_all_data_pert_genes.pkl` (6934320). The zip ships **no
precomputed split**: GEARS writes `splits/norman_simulation_<seed>_0.75.pkl`
locally on first use, so the comparison is against GEARS' split code run on
GEARS' own condition list. `sc_fm_bench.data.gears_reference` fetches these
files into `$SCFMBENCH_DATA_DIR/gears/` (only `obs` is read) and ports
`filter_pert_in_go`; the end-to-end check is the `network` test
`tests/data/test_gears_reference.py::test_norman_split_matches_gears_own_data`,
and the GEARS split code was additionally run verbatim (`DataSplitter` from
`gears/data_utils.py`) on GEARS' conditions.

**Condition sets.** GEARS' file has 91,205 cells (scPerturb: 111,445; GEARS
applied different cell QC) and 284 distinct condition strings. Mapping
`A+ctrl`/`ctrl+A` to `A` and `A+B` to sorted `A+B` gives 237 labels, the
same 237 as ours except for one symbol:

| Ours (scPerturb) | GEARS | Labels affected |
| --- | --- | --- |
| `RHOXF2` | `RHOXF2BB` | `RHOXF2`, `RHOXF2+SET`, `RHOXF2+ZBTB25` |

- Pair orientation: every combination has the same gene order in both
  sources (e.g. `CEBPE_RUNX1T1` / `CEBPE+RUNX1T1`), so seen-2 sampling, which
  depends on the sorted condition strings, sees identical strings.
- 48 single-gene perturbations occur in GEARS as both `A+ctrl` and `ctrl+A`
  (separate condition strings, cells split between them). They always fall in
  the same partition, so assignments are unaffected, but GEARS counts them
  twice in its subgroup sizes (e.g. 36 `unseen_single` conditions = 26
  genes at seed 1) and evaluates them as separate conditions.
- `C19orf26`, `C3orf72` and `KIAA1804` use the same (outdated) symbols in
  both sources.

**GO-graph filter.** Before splitting, GEARS drops every condition with a
gene outside its perturbation graph (`gene2go_all` restricted to the
essential-gene list). For Norman this removes `IER5L`, `KIAA1804` and
`RHOXF2BB`, i.e. 7 GEARS conditions = 6 of our labels: `IER5L`,
`IER5L+LYL1`, `KIAA1804`, `RHOXF2`, `RHOXF2+SET`, `RHOXF2+ZBTB25`. Because
the split samples 75% of the *perturbed genes*, splitting 105 instead of 102
genes changes the whole RNG draw: without the filter, 87 of the 231 shared
labels (seed 1; 74 and 93 for seeds 2 and 3) are assigned to a different
partition (train/val/test) than in GEARS.

**Fix.** `GEARS_COMPAT["norman2019"]` in `sc_fm_bench.tasks.split_gears`
holds the alias `RHOXF2 -> RHOXF2BB` and the excluded GEARS symbols
`{IER5L, KIAA1804, RHOXF2BB}`; `split.gears_compat: true` (default) applies
it. The six labels are then excluded from the split and from the prepared
data (listed in `split.json["excluded"]`), and train/val/test and all test
subgroups equal GEARS' exactly for seeds 1-5 (0 mismatches). Our labels keep
the scPerturb symbols. Resulting split sizes (our labels, singles counted
once):

| Split seed | train | val | test | unseen_single | combo_seen0 | combo_seen1 | combo_seen2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 108 | 26 | 97 | 26 | 9 | 43 | 19 |
| 2 | 106 | 19 | 106 | 26 | 12 | 52 | 16 |
| 3 | 101 | 30 | 100 | 26 | 4 | 51 | 19 |

`train` includes `control`. Remaining difference from GEARS: the cells
(and therefore pseudobulk profiles) come from scPerturb, not from GEARS'
filtered copy.

## norman2019_scfoundation (inspected)

GEARS-format file (`obs["condition"]`: `ctrl`, `A+ctrl`, `A+B`), harmonised
by `harmonize_gears_lognorm`: `.X` is kept as distributed (it is already
log-normalised, there are no raw counts), so the prepared hand-off has no
`layers["counts"]`.

| | scPerturb `norman2019` | scFoundation copy |
| --- | ---: | ---: |
| cells | 111,445 | 84,986 |
| control cells | 11,855 | 7,275 |
| genes | 33,694 | 19,264 (scFoundation gene list) |
| singles / doubles | 105 / 131 | 101 / 125 |
| `.X` | raw UMI counts | `log1p(normalize_total 1e4)` |

Checked against our scPerturb file (cells matched by barcode + `-gemgroup`):

- **Cells.** 79,860 of the 84,986 cells are in scPerturb; perturbation labels
  agree for every matched cell. The other 5,126 cells, and 31,585 scPerturb
  cells, are only in one copy (different cell filtering, origin not
  documented). The copy has 39% fewer control cells.
- **Normalisation.** `.X` equals `log1p(1e4 * n_ig / sum over all 33,694
  scPerturb genes)` restricted to the 19,264 genes, i.e. the same recipe as
  ours, with library sizes over the full gene set (row sums of `expm1(X)` are
  about 9,300, not 1e4). `obs["total_count"]` is not that library size (off by
  up to 2,898 counts).
- **Genes.** 18,092 symbols are shared. 1,172 scFoundation genes are absent
  from scPerturb and almost always zero; scPerturb symbols outside the list
  include older names (e.g. `ATP5A1`, renamed `ATP5F1A`), 73 of which are
  among the 1,000 most expressed control genes on scPerturb. For 132 shared
  symbols (e.g. `AMD1`, `AMDHD1`, `ARL13A`) the values differ from
  scPerturb's for the same cells, consistent with columns shifted between
  neighbouring names in the scFoundation copy; not investigated further, as
  it is part of the data the paper used.
- **Conditions.** The 10 extra scPerturb conditions all involve
  `C19orf26`, `C3orf72`, `ELMSAN1` or `KIAA1804`; the doubles of both copies
  have the same gene order (e.g. `CEBPE+CEBPB`).

## Gene selection

`n_hvg` genes (default 5,000) are selected per split on **training cells only**
(control + GEARS-train perturbations) by a simple dispersion criterion on the
log-normalised data: per-gene `log(var / mean)`, z-scored within 20
equal-width bins of the mean (Seurat-v1 style; single-gene bins score 1,
zero-mean genes are excluded). All perturbation target genes present in `var`
are forced in first; remaining slots are filled by rank. On Norman with the
default split this yields 5,000 genes with 100 forced targets (102 targets
are in `var`; `IER5L` and `RHOXF2` belong only to excluded perturbations).

`gene_selection: top_control_mean` (Ahlmann-Eltze protocol) keeps instead the
`n_hvg` genes with the highest mean in control cells (stable sort, so ties
keep column order), plus all perturbation targets. Control cells are training
cells in every split, so this uses no held-out data.

## Memory

`prepare` loads the dataset with raw counts in `.X`
(`load_dataset(..., normalize=False)`) and never materialises a
log-normalised copy of all genes: HVG statistics are computed in column
blocks with on-the-fly normalisation over a training-row mask, and only the
selected genes of the kept cells are copied, converted to CSR and
normalised (with library sizes over all genes). Normalisation shares index
arrays with the counts. Results are unchanged: on Norman seed 1 the selected
genes and top-DE sets are identical to the previous implementation and
pseudobulks agree to 4e-8. `scfmbench prepare` loads the raw file once for
all split seeds.

Peak RSS on Norman (macOS arm64, `/usr/bin/time -l`):

| Run | Before | After |
| --- | ---: | ---: |
| prepare + write, one split | 13.7 GB | 5.5 GB (4.1 GB with `MallocLargeCache=0`) |
| `scfmbench prepare`, splits 1-3 | n/a | 8.0 GB (4.4 GB with `MallocLargeCache=0`) |

The live allocation peak (tracemalloc) is about 4.0 GiB, roughly the raw
count matrix (2.9 GB) plus one prepared split. On macOS, `ru_maxrss` also
counts freed large blocks that libmalloc keeps cached; `MallocLargeCache=0`
disables that cache and gives figures close to the live peak.
