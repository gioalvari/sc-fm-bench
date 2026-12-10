# GEARS runner (separate environment)

Trains GEARS (Roohani et al., *Nat Biotech* 2024; PyPI `cell-gears==0.1.2`)
on the exact sc-fm-bench split and writes predictions that follow
[docs/PREDICTION_CONTRACT.md](../../docs/PREDICTION_CONTRACT.md). It is a
separate uv project with its own lock (PyTorch, PyG, GEARS' pinned numpy 1.26
/ pandas 2.2 / scanpy 1.10); the core package does not depend on it. The core
is installed here as an editable path dependency only for
`synthesize_cells`.

## Setup

```bash
cd models/gears
UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv sync
```

GEARS downloads its gene-ontology files from Harvard Dataverse with
`requests` on first use. They are fetched once into `data/gears/`
(git-ignored) and checked by SHA-256 before every run:

```bash
mkdir -p data/gears && cd data/gears
U=https://dataverse.harvard.edu/api/access/datafile
curl -sSL -o gene2go_all.pkl $U/6153417
curl -sSL -o essential_all_data_pert_genes.pkl $U/6934320
curl -sSL -o go_essential_all.tar.gz $U/6934319 && tar -xzf go_essential_all.tar.gz
```

## Run (from the repository root)

```bash
# 1. core environment: export the split of each run seed
uv run scfmbench export-split --config configs/norman2019-baselines.yaml \
  --seed 1 --out data/exports/norman2019/seed1
# 2. GEARS environment: train, predict, synthesise cells, write the sidecar
uv run --project models/gears scfmbench-gears --seed 1 \
  --input data/exports/norman2019/seed1 --out data/gears/runs/seed1 \
  --data-dir data/gears --device cpu
# 3. core environment: score like any external model
uv run scfmbench evaluate --config configs/norman2019-baselines.yaml \
  --predictions data/gears/runs/seed1/predictions.h5ad \
  --compute data/gears/runs/seed1/compute.json \
  --means data/gears/runs/seed1/predicted_means.parquet --name gears
```

## What the runner does

- Labels are mapped to GEARS conditions (`control` -> `ctrl`, `A` ->
  `A+ctrl`, `A+B` unchanged); `obs["cell_type"]` is `K562`.
- Preprocessing is `PertData.new_data_process` (DE genes, non-dropout
  genes, one cell graph per cell with a random control cell as input), run
  step by step so the multi-GB cell-graph pickle is not written.
- The split is passed as a GEARS `custom` split (train incl. `ctrl`, val,
  test), so GEARS does not re-split; the sets and the cells in every data
  loader are checked against `split.json`. Every perturbed gene must be in
  GEARS' GO perturbation graph, otherwise the run stops (on Norman with
  `gears_compat` none is missing).
- Training uses GEARS' defaults: `hidden_size=64`, `epochs=20`,
  `batch_size=32`, `lr=1e-3`, `weight_decay=5e-4`, learning rate halved every
  epoch, best epoch by validation top-20-DE MSE (`gears/gears.py`,
  `README.md` of the GEARS repository). GEARS fits on train only; val is used
  only for epoch selection.
- `GEARS.predict` averages the model output over 300 random control cells
  per test perturbation. These means are expanded to 100 cells per
  perturbation with `sc_fm_bench.models.synthesize_cells`, exactly as for
  the baselines; the sidecar sets `cell_level_model: false`. The means are
  also written to `predicted_means.parquet`; pass them to `evaluate --means`
  so pseudobulk metrics use the means, as for the baselines (GEARS predicts
  negative values for 3-31% of entries on Norman seeds 1-3, mostly tiny; the
  share is highest for the one-epoch seed-1 model; cell synthesis clips
  them).
- The sidecar records wall-clock training and prediction time, CPU hours
  (process user + system time), GPU hours (0 on CPU), parameter count,
  training budget (including `best_epoch`, the epoch GEARS kept), device and
  package versions; the per-epoch validation top-20-DE MSE is written as a
  note (`finetune_budget` holds scalars only). Norman results:
  [docs/RESULTS.md](../../docs/RESULTS.md).

## Development

```bash
UV_NO_CONFIG=1 uv run ruff format --check src tests
UV_NO_CONFIG=1 uv run ruff check src tests
UV_NO_CONFIG=1 uv run mypy src
UV_NO_CONFIG=1 uv run pytest
```
