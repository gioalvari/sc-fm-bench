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
The full fine-tune has not been run. The next section measures the speed of a
rented GPU before paying for the full run.

## Running on a rented GPU (RunPod)

Scripts in [`cloud/`](cloud/), run on the pod (Linux x86_64, NVIDIA driver
for CUDA 12.x):

| Script | Does |
| --- | --- |
| `setup_pod.sh [REF]` | installs uv (pinned) on the volume, clones this repository at `REF` (branch, tag or commit; default `main`), runs `uv sync --locked` for the core and the scGPT environments, checks that torch sees the GPU |
| `fetch_inputs.sh` | `scfmbench download norman2019` (Zenodo, MD5-checked), `scfmbench prepare` and `export-split` for seeds 1-3 (`configs/norman2019-baselines.yaml`), the `scGPT_human` checkpoint (Google Drive via `gdown`, SHA-256-checked by `check_checkpoint`) |
| `run_seed.sh SEED [--smoke] [--max-minutes N] [-- ARGS]` | runs `scfmbench-scgpt --device cuda`, logs to `outputs/seedSEED/run.log`, records `nvidia-smi`, GPU use every 30 s and the git commit, packs `scgpt_seedSEED_outputs.tar.gz` |

All three are idempotent and keep everything under `/workspace` (the pod's
volume). No flash-attn: the runner uses `torch.nn.TransformerEncoder`, as on
the laptop. On Linux x86_64 the locked PyPI `torch==2.3.0` is the CUDA 12.1
build and pulls the `nvidia-*-cu12` runtime wheels, so the host only needs a
recent driver (>= 525). `torch 2.3.0+cu121` has no kernels for Blackwell GPUs
(RTX 5090, B200): `setup_pod.sh` stops there; pick an RTX 4090, L40S, A100
or H100.

The sidecar records `gpu_hours` (wall-clock of the whole run on the GPU) and
`finetune_budget.gpu_name`; a smoke run adds `est_train_batches_per_epoch`,
`est_hours_per_epoch` and `est_hours_per_seed`.

### Steps

1. **Account and credit.** Sign up at <https://www.runpod.io> with a personal
   account. Under *Billing*, add 25-30 USD of prepaid credit and leave
   auto-pay off: when the credit runs out the pod stops, so the bill cannot
   exceed it. Optional, for `scp`: add your SSH public key under *Settings ->
   SSH Public Keys*.
2. **Deploy a pod.** *Pods -> Deploy*: GPU **RTX 4090 (24 GB)**, pricing
   **On-Demand** (not Spot/interruptible: a preempted pod loses the run),
   template **RunPod PyTorch** (any 2.x / CUDA 12.x image; the scripts bring
   their own torch). *Edit template*: container disk **20 GB**, volume disk
   **40 GB** mounted at `/workspace` (need: about 7 GB for the scGPT CUDA
   environment, 1 GB core environment, up to 4 GB uv cache, 0.7 GB raw data,
   0.8 GB prepared data, 0.6 GB exports, 0.2 GB checkpoint, about 1 GB of
   outputs and tarballs, so 15-17 GB plus margin). If the smoke run below
   runs out of GPU memory even with `--micro-batch-size 16`, or is too slow,
   terminate the pod and deploy an **A100 80 GB** instead.
3. **Open a terminal.** On the pod: *Connect -> Web Terminal* (or SSH).
4. **Set up and fetch inputs** (about 15-25 min; mostly downloads):

   ```bash
   cd /workspace
   git clone https://github.com/gioalvari/sc-fm-bench.git
   bash sc-fm-bench/models/scgpt/cloud/setup_pod.sh main   # or a tag/commit
   bash sc-fm-bench/models/scgpt/cloud/fetch_inputs.sh
   ```

   `fetch_inputs.sh` prints the SHA-256 of each `split.json`; compare with
   your machine (`shasum -a 256 data/exports/norman2019/seed*/split.json`).
   They must match. If Google Drive refuses the checkpoint download (quota),
   copy `data/scgpt/scGPT_human/` from your machine with `runpodctl send` /
   `receive` (step 7) into `/workspace/sc-fm-bench/data/scgpt/scGPT_human/`
   and run `fetch_inputs.sh` again.
5. **Smoke run first** (about 10 min, capped at 30): one epoch of 50
   training batches, 5 validation batches, 4-cell prediction pools; prints the
   measured seconds per batch and the extrapolated hours and cost. Put the
   pod's hourly price (shown on the pod card) in `PRICE_PER_HOUR`:

   ```bash
   PRICE_PER_HOUR=0.69 bash sc-fm-bench/models/scgpt/cloud/run_seed.sh 1 --smoke
   ```

   On `CUDA out of memory`, retry with exact gradient accumulation (same
   results, slower) and use the same option for the full runs:
   `FORCE=1 bash .../run_seed.sh 1 --smoke -- --micro-batch-size 32` (then
   `16`). Check `outputs/smoke_seed1/gpu_usage.csv`: GPU use well below 90%
   means the data loader is the bottleneck; try `NUM_WORKERS=8`.
6. **Full runs**, in `tmux` so they survive a closed browser tab
   (`Ctrl-b d` detaches, `tmux attach -t scgpt` reattaches). Set
   `--max-minutes` to about twice the smoke estimate per seed (in minutes) as
   a billing guard:

   ```bash
   tmux new -s scgpt
   cd /workspace
   for s in 1 2 3; do
     bash sc-fm-bench/models/scgpt/cloud/run_seed.sh "$s" --max-minutes 600 || break
   done
   ```

   Without tmux: `nohup bash -c '<the loop>' > /workspace/outputs/all.log 2>&1 &`.
   Follow with `tail -f /workspace/outputs/seed1/run.log` and `nvidia-smi`.
7. **Copy the results back.** Bundle the three tarballs and their checksums
   on the pod:

   ```bash
   cd /workspace && tar -cf scgpt_outputs.tar scgpt_seed*_outputs.tar.gz*
   runpodctl send scgpt_outputs.tar          # prints a one-time code
   ```

   and on your machine (`runpodctl` from <https://github.com/runpod/runpodctl>):

   ```bash
   mkdir -p data/scgpt/cloud && cd data/scgpt/cloud
   runpodctl receive <code>
   ```

   Or with SSH (*Connect -> SSH over exposed TCP* shows IP and port):
   `scp -P <port> root@<ip>:/workspace/scgpt_outputs.tar data/scgpt/cloud/`.
8. **Stop billing.** Once the files are on your machine and checked (step
   9): *Pods -> Stop* ends the GPU charge (the volume is still billed), then
   *Terminate* deletes the pod and its volume and ends all charges. Check
   *Billing* shows no running pod or volume. A stopped pod keeps
   `/workspace`; rerunning the scripts resumes where they left off.
9. **Score locally** (repository root, core environment with the `eval`
   extra, as for GEARS):

   ```bash
   cd data/scgpt/cloud && tar -xf scgpt_outputs.tar \
     && shasum -a 256 -c scgpt_seed*_outputs.tar.gz.sha256 && cd -
   mkdir -p data/scgpt/runs
   for s in 1 2 3; do
     tar -xzf data/scgpt/cloud/scgpt_seed${s}_outputs.tar.gz -C data/scgpt/runs
     UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run scfmbench evaluate \
       --config configs/norman2019-baselines.yaml \
       --predictions data/scgpt/runs/seed${s}/predictions.h5ad \
       --compute data/scgpt/runs/seed${s}/compute.json \
       --means data/scgpt/runs/seed${s}/predicted_means.parquet --name scgpt
   done
   ```

### Time and cost

Per seed the runner trains on 936-1,002 batches of 64 cells per epoch
(seeds 3, 1, 2), validates on 4,809-13,069 cells per epoch and predicts
97-106 test perturbations x 300 control cells. Training dominates, so

> hours per seed ~ 15 epochs x 1,000 batches x (s/batch) / 3,600 + validation
> and prediction ~ 5 x (s/batch)

and the smoke run prints the exact extrapolation (`est_hours_per_seed`, an
upper bound: early stopping can end after 11 epochs). Cost of the three seeds
= 3 x `est_hours_per_seed` x hourly price, plus about 1 h for setup, inputs,
smoke run and copying. Measured s/batch decides; the rows are only examples:

| s/batch (smoke) | h/seed | GPU-h, 3 seeds | at 0.70 USD/h | at 1.60 USD/h |
| ---: | ---: | ---: | ---: | ---: |
| 0.3 | 1.5 | 4.5 | 3 | 7 |
| 0.5 | 2.5 | 7.5 | 5 | 12 |
| 1.0 | 5 | 15 | 11 | 24 |
| 2.0 | 10 | 30 | 21 | 48 |

0.70 and 1.60 USD/h are illustrative prices for an RTX 4090 and an A100
80 GB On-Demand pod, not quotes: RunPod prices change daily and differ
between Secure and Community cloud, so use the price on the pod card. A FLOP count (about
3e13 FLOP per training batch, fp16 AMP) suggests 0.5-1 s/batch on an RTX
4090 and 0.3-0.6 s on an A100, but this has not been measured. Volume
storage is billed separately while the pod exists (cents per day at 40 GB).

## Development

```bash
UV_NO_CONFIG=1 uv run ruff format --check src tests
UV_NO_CONFIG=1 uv run ruff check src tests
UV_NO_CONFIG=1 uv run mypy src
UV_NO_CONFIG=1 uv run pytest
```
