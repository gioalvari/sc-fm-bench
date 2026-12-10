# sc-fm-bench

**What do single-cell foundation models buy you per GPU-hour? A reproducible
audit of perturbation prediction.**

This repository is phase 1 of a larger project: a perturbation-prediction
benchmark. A genetics-oriented phase 2 is in design (see Roadmap).

`sc-fm-bench` evaluates predictions of transcriptional responses to genetic
perturbations (single genes and gene pairs) on public Perturb-seq data. It
compares single-cell foundation models with simple baselines under the GEARS
simulation split, and records the compute each model needs.

## Research questions (Draft, phase 1)

These questions are a draft and may change before the protocol is frozen.

1. **Reproducibility.** Do released foundation-model weights reproduce the
   published perturbation-prediction numbers?
2. **Accuracy versus compute.** How does accuracy relate to GPU-hours,
   parameter count and fine-tuning budget, compared with no-change, mean,
   additive and linear baselines?
3. **DEG calibration.** Do predictions recover the genes that are
   differentially expressed in held-out cells (DE recovery at matched size,
   every model), and does the number of DE genes implied by generated cells
   match the number measured in held-out cells (cell-level models only)?

The pre-registered protocol is in [PROTOCOL.md](PROTOCOL.md).

## Status

- Implemented: dataset download and verification (scPerturb, Zenodo
  13350497), harmonisation, GEARS simulation split (re-implemented, checked
  against a verbatim port of the GEARS sampling logic), training-only HVG
  selection, four baselines, delta / Systema / DE-recovery / cell-eval
  metrics, compute
  accounting, external prediction scoring, reporting with bootstrap
  intervals across seeds.
- Run so far: baselines and GEARS (first external model, not a foundation
  model) on Norman 2019 (CPU, laptop); see [docs/RESULTS.md](docs/RESULTS.md).
- Not yet run: any foundation model; the Replogle datasets.

## Quickstart

Python 3.11+ and `uv`.

```bash
make install                                   # uv sync --extra dev --extra eval
uv run scfmbench list-datasets
uv run scfmbench download norman2019           # ~700 MB into ./data/raw
uv run scfmbench run --config configs/norman2019-baselines.yaml
uv run scfmbench report results/
```

cell-eval metrics need the optional `eval` extra (`cell-eval`, which
requires `anndata>=0.12.10`); without it, set `run_cell_eval: false` or the
cell-eval failure is recorded in each result's `notes`.
`SCFMBENCH_DATA_DIR` changes the download directory. `run` prepares the data
(cached under `data/prepared/`), fits every baseline for every seed, and writes
one JSON result plus a per-perturbation parquet file per run under
`results/<dataset>/<run id>/<predictor>/` (run id = UTC timestamp + config
hash, so runs never overwrite each other). cell-eval output is pruned to
`results.csv` and `agg_results.csv`; pass `--keep-celleval-artifacts` to `run`
or `evaluate` to keep its full DE tables (~90 MB per run on Norman). `report`
prints mean and 95% bootstrap interval across seeds per predictor and GEARS
subgroup, plus `all_common` (all subgroups, restricted to the perturbations
every predictor has a defined value for), using the newest run per
predictor and seed; add `--metric mse --metric centroid_accuracy` for other
metrics and `--show-defined` to always print `(defined/total)`. A second
table lists cell-eval metrics; those computed from predicted-cell DE are shown
as `n/c` for mean-only predictors (see Limitations). The real-cell DE table is
computed once per split and cached as `cell_eval_real_de.csv` next to the
prepared data; set `run_de_recovery: false` to skip DE recovery.
`configs/synthetic-smoke.yaml` runs in seconds on an in-memory synthetic
dataset.

## Adding a foundation model

Foundation models run in separate environments (their Python/PyTorch
requirements differ from this package's) and communicate through files:

1. `scfmbench prepare --config <yaml>` writes `prepared.h5ad` (cells, selected
   genes, split and subgroup columns) and `split.json`
   (`scfmbench export-split --seed <s> --out <dir>` does it for one seed).
2. The model is fine-tuned on the train (and optionally val) cells and writes
   cell-level predictions for every test perturbation to an `.h5ad`, plus a
   compute JSON (GPU-hours, parameters, fine-tuning budget).
3. `scfmbench evaluate --config <yaml> --predictions <h5ad> --compute <json>
   --name <model>` scores them with the same code as the baselines.

The full contract is in
[docs/PREDICTION_CONTRACT.md](docs/PREDICTION_CONTRACT.md). `scfmbench report
<baseline run dir> <model results dirs...>` puts external models next to the
baselines. [models/gears](models/gears/README.md) is the first such runner
(GEARS, its own uv environment).

## Limitations

- No foundation model has been evaluated yet, so none of the three questions
  is answered.
- The GEARS split is re-implemented, not imported. On Norman it matches
  GEARS' split of its own data exactly (seeds 1-5) only after a symbol alias
  and the exclusion of six perturbations GEARS drops
  (`split.gears_compat`, see docs/DATASETS.md). GEARS' cells differ (91,205
  vs 111,445 cells, different QC), so per-perturbation profiles are not
  identical to GEARS'.
- The Norman config varies the split with the seed (`vary_with_seed: true`);
  with a single fixed split the deterministic baselines would have
  zero-width intervals.
- `no_change` predicts a zero delta, so its delta Pearson correlations are
  undefined (reported as missing, not as zero). The same holds for `additive`
  on perturbations with no seen single gene. Subgroup means skip undefined
  values; the report marks such cells with `(k/n)` defined perturbations, so
  compare predictors on those rows with care.
- DE counts from cell-eval for mean-only baselines are computed on
  synthesised cells (control cells shifted by the predicted delta, 100 per
  perturbation). They depend on that noise model and cell number, not on the
  model, so results carry `cell_level_model: false` and `report` shows
  cell-eval metrics derived from predicted-cell DE as `n/c`. DE recovery at
  matched size (`de_overlap_at_k`, `de_average_precision`) is the DE metric
  compared across all models.
- `linear` scores below `train_mean` on Norman unseen singles. An audit
  against the authors' R code found no bug: the uncentred gene PCA (as in R)
  extrapolates a few highly expressed unseen targets (CKS1B, SET, NCL) with
  the wrong sign. The paper reports linear within about 0.03 of the mean
  baseline on its single-perturbation datasets (not Norman). We keep its
  `ridge_penalty = 0.1`; `ridge_penalty = 100` closes the gap. Our baselines
  fit on train + val, the paper's on train only. See PROTOCOL.md.
- Gene selection uses a simple dispersion criterion, not scanpy's
  implementation; HVG sets will differ slightly from published pipelines.
- Peak memory is the process-wide high-water mark (including data
  preparation), not per-model memory. On macOS it also counts freed memory
  that libmalloc keeps cached; run with `MallocLargeCache=0` for figures close
  to the live peak (Norman `prepare`, three splits: 4.4 GB vs 8.0 GB).
- GPU-hours of external models are self-reported in the sidecar JSON.
- CPU hours are process user + system time (all threads, from
  `getrusage`). For baselines `compute.cpu_hours` covers fit + predict
  (also split into `fit_cpu_seconds` / `predict_cpu_seconds`); data
  preparation is recorded separately as `prepare_cpu_seconds`, shared by all
  predictors on a split and small on a cache hit. The GEARS runner reports
  its whole process (GEARS preprocessing, training, prediction, cell
  synthesis), excluding sc-fm-bench's `prepare`/`export-split`.
- The Replogle files are registered but have not been inspected.

## Roadmap

- Phase 1: perturbation-prediction audit (this repository; baselines done,
  foundation models pending).
- Phase 2: genetics-oriented evaluation (in design). Working idea: test
  whether perturbation predictions are useful for interpreting GWAS and
  trans-eQTL signals. Nothing is implemented yet.

## Development

```bash
make check   # ruff format --check, ruff, mypy src
make full    # check + pytest with branch coverage >= 80%
```

Tests that need network access are marked `network` and deselected by
default (`uv run pytest -m network` runs them). Raw data, prepared data and
results are ignored by git. The earlier multi-task scaffold (annotation and
integration) is preserved in the git tag `v0-multitask-wip`.

## Data licence

scPerturb data are CC-BY-4.0 (Peidli et al. 2024, *Nature Methods*); cite the
original studies (Norman et al. 2019; Replogle et al. 2022) when using them.
