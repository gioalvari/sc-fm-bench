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
3. **DEG calibration.** Does the number of differentially expressed genes
   implied by a prediction match the number measured in held-out cells?

The pre-registered protocol is in [PROTOCOL.md](PROTOCOL.md).

## Status

- Implemented: dataset download and verification (scPerturb, Zenodo
  13350497), harmonisation, GEARS simulation split (re-implemented, checked
  against a verbatim port of the GEARS sampling logic), training-only HVG
  selection, four baselines, delta / Systema / cell-eval metrics, compute
  accounting, external prediction scoring, reporting with bootstrap
  intervals across seeds.
- Run so far: baselines on Norman 2019 (CPU, laptop).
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
`results/<dataset>/<predictor>/`. `report` prints mean and 95% bootstrap
interval across seeds per predictor and GEARS subgroup; add
`--metric mse --metric centroid_accuracy` for other metrics.
`configs/synthetic-smoke.yaml` runs in seconds on an in-memory synthetic
dataset.

## Adding a foundation model

Foundation models run in separate environments (their Python/PyTorch
requirements differ from this package's) and communicate through files:

1. `scfmbench prepare --config <yaml>` writes `prepared.h5ad` (cells, selected
   genes, split and subgroup columns) and `split.json`.
2. The model is fine-tuned on the train (and optionally val) cells and writes
   cell-level predictions for every test perturbation to an `.h5ad`, plus a
   compute JSON (GPU-hours, parameters, fine-tuning budget).
3. `scfmbench evaluate --config <yaml> --predictions <h5ad> --compute <json>
   --name <model>` scores them with the same code as the baselines.

The full contract is in
[docs/PREDICTION_CONTRACT.md](docs/PREDICTION_CONTRACT.md).

## Limitations

- No foundation model has been evaluated yet, so none of the three questions
  is answered.
- The GEARS split is re-implemented, not imported. Its sampling logic is
  tested against a verbatim port, but the scPerturb Norman labels have not
  been compared with GEARS' own Norman files; combination label orientation
  and gene symbol updates can change which seen-2 combinations land in test.
- With the default single split, the deterministic baselines have
  zero-width intervals across seeds; variation across splits needs
  `split.vary_with_seed: true`.
- `no_change` predicts a zero delta, so its delta Pearson correlations are
  undefined (reported as missing, not as zero). The same holds for `additive`
  on perturbations with no seen single gene. Subgroup means skip undefined
  values; the report marks such cells with `(k/n)` defined perturbations, so
  compare predictors on those rows with care.
- DE counts from cell-eval for mean-only baselines are computed on
  synthesised cells (control cells shifted by the predicted delta, 100 per
  perturbation). They depend on that noise model and cell number, so Q3
  comparisons between mean-only baselines and models that generate cells
  need care.
- Gene selection uses a simple dispersion criterion, not scanpy's
  implementation; HVG sets will differ slightly from published pipelines.
- Peak memory is the process-wide high-water mark, not per-model memory.
- GPU-hours of external models are self-reported in the sidecar JSON.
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
