# Prediction file contract

Foundation models run in their own environments (they often need different
Python, CUDA or PyTorch versions than this package). They exchange data with
the core package only through files.

## 1. Inputs written by `scfmbench prepare --config <yaml>`

Directory:
`<prepared_dir>/<dataset>/gears_simulation_seed<S>_genes<f>_combo<g>_hvg<N>[_gearscompat]/`
(suffix `_gearscompat` when GEARS label compatibility applies, see
`docs/DATASETS.md`)

- `prepared.h5ad`: all cells except those of excluded perturbations,
  restricted to the selected genes.
  - `.X`: `log1p(normalize_total 1e4)` expression (CSR).
  - `layers["counts"]`: raw counts (for models that tokenise counts).
  - `obs["perturbation"]`: `control`, `A` or `A+B` (sorted symbols).
  - `obs["perturbation_raw"]`: source label.
  - `obs["total_counts"]`: library size over all genes (before gene
    selection).
  - `obs["split"]`: `train`, `val` or `test` (GEARS simulation split).
  - `obs["subgroup"]`: GEARS subgroup for val/test perturbations
    (`combo_seen0`, `combo_seen1`, `combo_seen2`, `unseen_single`), empty
    for train.
- `split.json`: `train`, `val`, `test` label lists, `test_subgroup`,
  `val_subgroup`, `excluded` (perturbations left out, as GEARS does),
  `genes` (column order), `split_seed`, and `top_de`
  (evaluation-only DE genes; **must not** be used for training or model
  selection).

Models may fit on `train` and `val` cells (and `control`); `val` may also be
used for early stopping and model/checkpoint selection. State in the sidecar
`notes` which of these were done (early stopping on val, refit on
train + val). `test` cells must not be read before predictions are final.

## 2. Predictions: one `.h5ad` per (model, seed)

- One row per predicted cell. Any number of cells per perturbation (at least
  2 for cell-eval; 100 is a reasonable default). Mean-only models should
  expand predictions to cells, e.g. with
  `sc_fm_bench.models.synthesize_cells`.
- `obs["perturbation"]`: labels in the package convention. Every label in
  `split.json["test"]` must be present. Extra labels (e.g. val) are ignored.
  `control` cells are optional; if absent, real control cells from the
  prepared data are sampled for cell-eval.
- `var_names`: must include every gene in `split.json["genes"]`; extra genes
  are dropped and columns are re-ordered.
- `.X`: predicted expression on the same scale, i.e.
  `log1p(normalize_total 1e4)`, non-negative, finite, not integer counts
  (cell-eval rejects count-like input). Dense or sparse.

## 3. Compute sidecar JSON

```json
{
  "model": "scgpt",
  "model_revision": "<weights id or checksum>",
  "seed": 0,
  "gpu_hours": 3.2,
  "n_parameters": 51000000,
  "finetune_budget": {"epochs": 15, "train_cells": 60000, "gpu": "A100-40GB"},
  "device": "cuda:A100-40GB",
  "fit_seconds": 10800,
  "predict_seconds": 120,
  "peak_memory_mb": 30000,
  "cell_level_model": true,
  "notes": ["anything reviewers should know"]
}
```

All fields are optional except that unknown fields are rejected. `seed`
(default 0) selects the split seed when `split.vary_with_seed` is true.
`gpu_hours` should include fine-tuning and inference, excluding
pre-training. Values are reported as given; they are not verified.
`cell_level_model` (default `true`) states that the model generated the
predicted cells; set it to `false` when cells were synthesised from a mean
prediction (e.g. with `synthesize_cells`). It is copied to the result.

## 4. Scoring

```bash
scfmbench evaluate --config configs/norman2019-baselines.yaml \
  --predictions preds/scgpt_seed0.h5ad --compute preds/scgpt_seed0.json \
  --name scgpt
```

Predictions are averaged per perturbation and scored with exactly the same
code as the in-package baselines.

**DE metrics.** The primary DE metric for every model is DE recovery at
matched size: the real DE genes of each test perturbation (FDR < 0.05, pdex
Wilcoxon of real cells versus real control cells, as in cell-eval; cached per
split) fix `k`, the pseudobulk of the predicted cells is ranked by
|predicted mean - control mean|, and `de_overlap_at_k` (fraction of the top
`k` that are real DE genes) and `de_average_precision` are reported. The
number of DE genes in the predicted cells never enters. cell-eval's DE-count
calibration (`de_nsig_counts_pred` versus `de_nsig_counts_real`) and the other
cell-eval metrics computed from predicted-cell DE are interpreted only for
models that generate cells (`cell_level_model: true`); for mean-only
predictors `report` shows them as `n/c`. Results go to
`<output_dir>/<dataset>/<run id>/<name>/seed<seed>_split<split_seed>.json`
(run id = UTC timestamp + config hash) plus a per-perturbation parquet file
and, if enabled, cell-eval's `results.csv`/`agg_results.csv`
(`--keep-celleval-artifacts` keeps its DE tables too).
