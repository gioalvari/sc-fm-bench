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

The two Replogle files use the same scPerturb harmoniser as Norman (`obs`
column `perturbation`, control label `control`, combination separator `_`).
That assumption has **not** been checked against the files yet; inspect them
and update this page before using them.

## Shared convention after harmonisation

- `.X`: `log1p(normalize_total(target_sum=1e4))`, sparse CSR float32
  (implemented with numpy/scipy, equivalent to the scanpy recipe).
- `layers["counts"]`: raw counts as distributed.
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

These counts (105 singles, 131 combinations) match those reported for the
GEARS Norman dataset, but the files are processed independently, so the
condition sets have not been verified to be identical.

## Gene selection

`n_hvg` genes (default 5,000) are selected per split on **training cells only**
(control + GEARS-train perturbations) by a simple dispersion criterion on the
log-normalised data: per-gene `log(var / mean)`, z-scored within 20
equal-width bins of the mean (Seurat-v1 style; single-gene bins score 1,
zero-mean genes are excluded). All perturbation target genes present in `var`
are forced in first; remaining slots are filled by rank. On Norman with the
default split this yields 5,000 genes with 102 forced targets.
