# Remote Geneformer fine-tuning runbook

There are no benchmark results yet. This track is an execution plan for a Linux
CUDA host; it is not evidence that fine-tuning beats any baseline.

## Fresh Ubuntu CUDA host

Use Ubuntu 22.04+, a current NVIDIA driver, Python 3.11, and 1--4 matching GPUs.
On a new RunPod/Lambda instance:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH" UV_NO_CONFIG=1 UV_NATIVE_TLS=1
cd sc-fm-bench/finetune
uv sync --extra dev
uv run python scripts/pin_revision.py # record this SHA before downloading
```

Set `GENEFORMER_REVISION` to the printed immutable SHA. `TODO-pin` is not an
acceptable production revision. Download every model and dictionary artifact
from `ctheodoris/Geneformer` using that same revision. Dictionary filenames are
intentionally command-line configurable (`--token-dictionary` and
`--gene-medians`), so artifacts from a release cannot be guessed or mixed.

Prepare the split in the root environment, not this isolated environment:

```bash
cd ..
UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run scfmbench export-split data/input.h5ad data/split.parquet --group-key donor_id
cd finetune
```

The trainer consumes assignments and never resplits cells. For DDP:

```bash
accelerate config  # choose multi-GPU, bf16 when supported, DDP
accelerate launch --num_processes 4 -m scfm_finetune.train run --adata-path ../data/input.h5ad --split-path ../data/split.parquet --token-dictionary /models/token.pkl --gene-medians /models/median.pkl --checkpoint /models/geneformer --label-key cell_type --group-key donor_id
```

For FSDP, run `accelerate config`, choose FSDP, and save the generated config;
launch with `accelerate launch --config_file fsdp.yaml ...`. Use gradient
checkpointing and freeze layers only if those choices were fixed using validation
donors. Scale with `GLOBAL_BATCH_SIZE=32 WORLD_SIZES='1 2 4'
scripts/scaling_sweep.sh [run options]`; `GLOBAL_BATCH_SIZE` must divide each
world size, ensuring comparisons use the same global batch.
Copy `results/finetune/` and `predictions.parquet` back, then use root
`scfmbench score-predictions`.

Very rough on-demand estimates: a 1--2 epoch pilot on 50k cells may take 1--8
GPU-hours depending on model, token length, batch size, I/O, and hardware.
At typical A100/H100 rental prices this is roughly USD 2--40; treat this as a
planning range, not a quote. Measure the included throughput fields first.

The supplied Dockerfile is an alternative: `docker build -t scfm-finetune .` and
`docker run --gpus all -v "$PWD/..:/workspace" scfm-finetune smoke`.
