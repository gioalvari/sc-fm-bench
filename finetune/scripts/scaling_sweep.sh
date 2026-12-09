#!/usr/bin/env bash
set -euo pipefail
# Keep GLOBAL_BATCH_SIZE constant across all launches.
WORLD_SIZES="${WORLD_SIZES:-1 2 4}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:?Set GLOBAL_BATCH_SIZE to a value divisible by every WORLD_SIZES entry.}"
metrics=()
for world_size in ${WORLD_SIZES}; do
	accelerate launch --num_processes "${world_size}" -m scfm_finetune.train run "$@" --global-batch-size "${GLOBAL_BATCH_SIZE}" --run-id "scale-${world_size}"
	metrics+=("results/finetune/scale-${world_size}/metrics.json")
done
scfm-finetune-report "${metrics[@]}" --output-dir results/finetune/scaling-report
