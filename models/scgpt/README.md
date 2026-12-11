# scGPT runner (separate environment)

Fine-tunes scGPT (Cui et al., *Nat Methods* 2024; PyPI `scgpt==0.2.4`) for
perturbation prediction on the exact sc-fm-bench split, following the
official tutorial
[`tutorials/Tutorial_Perturbation.ipynb`](https://github.com/bowang-lab/scGPT/blob/main/tutorials/Tutorial_Perturbation.ipynb)
([rendered](https://scgpt.readthedocs.io/en/latest/tutorial_perturbation.html)),
and writes predictions that follow
[docs/PREDICTION_CONTRACT.md](../../docs/PREDICTION_CONTRACT.md). It also
exports scGPT's pretrained gene embeddings for a linear model with
foundation-model gene embeddings (Ahlmann-Eltze et al., *Nat Methods* 2025).
Same file hand-off as [models/gears](../gears/README.md).

## Licences

- Code: `bowang-lab/scGPT` is MIT
  ([LICENSE](https://github.com/bowang-lab/scGPT/blob/main/LICENSE); PyPI
  metadata `License: MIT`).
- Pretrained weights (`scGPT_human`, "whole-human"): distributed as a Google
  Drive folder linked from the scGPT README
  ([folder](https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y));
  neither the README, the folder nor the paper states a separate licence for
  the weights. They are not redistributed here; download them yourself.
- cell-gears 0.0.2 (data utilities): MIT.

## Setup

```bash
cd models/scgpt
UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv sync
```

Pins and why (see `pyproject.toml`):

- `scgpt==0.2.4` requires `cell-gears<0.0.3`: its `pred_perturb` reads GEARS
  0.0.2 cell graphs (`x = [expression, perturbation flag]`), which GEARS
  0.1.x replaced. So this environment uses `cell-gears==0.0.2`, not the
  0.1.2 of `models/gears`.
- scGPT imports `torchtext`, deprecated after 0.18.0, which is built against
  `torch==2.3.0` (macOS arm64 wheels exist for both). numpy 1.26.4, pandas
  2.2.2, scanpy 1.10.2, scipy 1.14.1, scikit-learn 1.5.1, networkx 3.3 and
  torch-geometric 2.6.1 are the `models/gears` pins.
- `flash-attn` is not installed (CUDA only). scGPT then warns and uses
  `torch.nn.TransformerEncoder`; the checkpoint's flash-attn `Wqkv` weights
  are renamed to `in_proj_*` by `scgpt.utils.load_pretrained`.
- `scvi-tools`, `scib`, `orbax`, `leidenalg` and `scikit-misc` are scgpt
  requirements that the perturbation and embedding code never import; they
  are dropped with `[tool.uv] override-dependencies` (never-true marker),
  because scvi-tools/scib/orbax pull JAX and pins that do not resolve with
  the GEARS pins. `ipython` is added: `scgpt.utils` imports it but scgpt
  does not declare it.

Checkpoint (git-ignored, checked by SHA-256 before every run):

```bash
UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uvx gdown --folder \
  https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y \
  -O data/scgpt/scGPT_human   # args.json, best_model.pt (205 MB), vocab.json
```

## Run (from the repository root)

```bash
# 1. core environment: export the split of each run seed
uv run scfmbench export-split --config configs/norman2019-baselines.yaml \
  --seed 1 --out data/exports/norman2019/seed1
# 2. scGPT environment: fine-tune, predict, synthesise cells, write the sidecar
uv run --project models/scgpt scfmbench-scgpt --seed 1 \
  --input data/exports/norman2019/seed1 --out data/scgpt/runs/seed1 \
  --model-dir data/scgpt/scGPT_human --device auto
# 3. core environment: score like any external model
uv run scfmbench evaluate --config configs/norman2019-baselines.yaml \
  --predictions data/scgpt/runs/seed1/predictions.h5ad \
  --compute data/scgpt/runs/seed1/compute.json \
  --means data/scgpt/runs/seed1/predicted_means.parquet --name scgpt
```

`--device auto` picks CUDA, else MPS, else CPU. On a laptop
(`mps`/`cpu`) the tutorial batch of 64 does not fit in memory at sequence
length 1,536 without flash-attn: pass `--micro-batch-size 16` (exact
gradient accumulation inside the batch of 64) and `--eval-batch-size 16`
(inference only, predictions unchanged). `--max-train-batches` /
`--max-val-batches` cap an epoch for smoke runs (the sidecar then says
`smoke: 1`).

Gene embeddings (union of the prepared genes of the given exports plus all
targets):

```bash
uv run --project models/scgpt scfmbench-scgpt-embeddings \
  --input data/exports/norman2019/seed1 data/exports/norman2019/seed2 \
          data/exports/norman2019/seed3 \
  --out data/scgpt/gene_embeddings.parquet
```

writes `gene_embeddings.parquet` (index gene symbol, columns `dim_0` ...
`dim_511`) and `gene_embeddings_coverage.json`. The embedding is scGPT's
data-independent gene encoder output, `LayerNorm(token embedding)`, as
extracted by Ahlmann-Eltze et al.
(`benchmark/src/extract_gene_embedding_scgpt.py` in
`const-ae/linear_perturbation_prediction-Paper`). Genes without a
vocabulary token are left out.

## What the runner does

- Tutorial settings (`Tutorial_Perturbation.ipynb`, execution counts):
  `In[2]` `include_zero_gene="all"`, `max_seq_len=1536`, `pad_value=0`,
  `pert_pad_id=0`, `amp=True`, `lr=1e-4`, `batch_size=64`,
  `eval_batch_size=64`, `epochs=15`, `schedule_interval=1`, `early_stop=10`,
  `dropout=0`, `use_fast_transformer=True`, load prefixes `encoder`,
  `value_encoder`, `transformer_encoder`; `In[5]` model size from
  `args.json` (512-d, 8 heads, 12 layers), genes missing from the vocabulary
  get `<pad>`; `In[6]` `TransformerGenerator`, prefixed parameters loaded,
  perturbation encoder and decoder from scratch; `In[7]` Adam on all
  parameters, `StepLR(1, gamma=0.9)`, masked MSE on all sampled positions,
  gradient clipping at 1.0, `max_seq_len` positions sampled per batch;
  `In[8]` best epoch by validation `pearson`
  (`scgpt.utils.compute_perturbation_metrics`), patience 10; `In[10]`/`In[12]`
  prediction = mean of `pred_perturb` over a pool of 300 random control cells.
- Labels are mapped to GEARS conditions (`control` -> `ctrl`, `A` ->
  `A+ctrl`). Cell graphs follow cell-gears 0.0.2
  (`PertData.create_cell_graph`: control cells are their own input, each
  perturbed cell gets one random control cell); they are built lazily from
  the sparse matrix instead of being materialised. Our train/val/test sets
  are used directly; GEARS' splitter is never called. Test cells are dropped
  when the export is read.
- Targets that are not among the prepared genes (Norman: `C19orf26`,
  `C3orf72`) are appended as input tokens with value 0 (their expression is
  not in the data), so the perturbation flag has a position; they are
  excluded from the loss and from the output. Outdated target symbols are
  looked up in the vocabulary under their current names (`C19orf26` ->
  `CBARP`, `C3orf72` -> `FOXL2NB`, `ELMSAN1` -> `MIDEAS`).
- The validation metrics need GEARS' DE ranking; it is computed with
  cell-gears 0.0.2 `get_DE_genes` on control and validation cells only and
  is logged, not used for selection.
- Without CUDA, `amp` is off (the tutorial's `torch.cuda.amp` would disable
  itself with a warning). Nested-tensor inference is disabled (not
  implemented on MPS; the padding mask is all False, so outputs are
  unchanged).
- The predicted means are written to `predicted_means.parquet` and expanded
  to 100 cells per perturbation with `sc_fm_bench.models.synthesize_cells`
  (`cell_level_model: false`). The sidecar records parameters (total,
  trainable, frozen = 0, initialised from the checkpoint), measured seconds
  per training batch / validation cell / prediction cell, accelerator
  memory, `best_epoch`, the validation curve, device and package versions.

## Cost estimate (not run)

A one-epoch smoke run on the Norman training split measured about 9.9 s per
training batch of 64 cells on an Apple-silicon laptop GPU (MPS), which is about
4.2 h per epoch. With the tutorial's 15 epochs and early stopping, a full
fine-tune is estimated at about 50-67 h per seed on that laptop. CPU was much
slower. On a cloud GPU we estimate roughly 3-5 GPU-hours per seed on an A100
and 10-15 on an L4; these cloud figures are extrapolations, not measurements.
The full fine-tune has not been run.

## Development

```bash
UV_NO_CONFIG=1 uv run ruff format --check src tests
UV_NO_CONFIG=1 uv run ruff check src tests
UV_NO_CONFIG=1 uv run mypy src
UV_NO_CONFIG=1 uv run pytest
```
