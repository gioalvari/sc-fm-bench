#!/usr/bin/env bash
# Fine-tune scGPT for one run seed on the pod's GPU and pack the outputs.
#
# Usage:  bash run_seed.sh SEED [--smoke] [--max-minutes N] [-- RUNNER_ARGS...]
#   SEED            run seed (1, 2 or 3; input data/exports/norman2019/seedSEED)
#   --smoke         timing run: 1 epoch capped at SMOKE_BATCHES (50) training
#                   batches, SMOKE_VAL_BATCHES (5) validation batches and a
#                   SMOKE_POOL (4)-cell prediction pool; prints s/batch and the
#                   extrapolated hours per epoch and per seed (15 epochs, pool
#                   300). Not a benchmark result; nothing is packed.
#   --max-minutes N hard wall-clock cap: the run is killed after N minutes
#                   (billing guard; a killed run writes no predictions).
#                   Default 30 for --smoke, none otherwise.
#   RUNNER_ARGS     passed to scfmbench-scgpt, e.g. --micro-batch-size 32 if
#                   the batch of 64 does not fit in GPU memory.
#
# Environment (defaults in common.sh): REPO_DIR, OUTPUT_ROOT
# (/workspace/outputs), EXPORT_ROOT, MODEL_DIR, NUM_WORKERS (4),
# PRICE_PER_HOUR (USD per GPU-hour; prints a cost estimate in smoke mode),
# FORCE=1 (overwrite an existing output folder).
#
# Writes OUTPUT_ROOT/seedSEED/ (smoke: OUTPUT_ROOT/smoke_seedSEED/) with the
# runner outputs, run.log, nvidia-smi.txt, gpu_usage.csv and git_rev.txt, and
# for a full run WORK_DIR/scgpt_seedSEED_outputs.tar.gz.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=SCRIPTDIR/common.sh
source "${SCRIPT_DIR}/common.sh"

SMOKE_BATCHES="${SMOKE_BATCHES:-50}"
SMOKE_VAL_BATCHES="${SMOKE_VAL_BATCHES:-5}"
SMOKE_POOL="${SMOKE_POOL:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
FORCE="${FORCE:-0}"
TAR_FILES=(
	predicted_means.parquet predictions.h5ad compute.json
	run.log nvidia-smi.txt gpu_usage.csv git_rev.txt
)

usage() {
	sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
	exit "${1:-0}"
}

summarise() {
	# Print the key numbers of compute.json (and a cost estimate when smoke).
	"${REPO_DIR}/models/scgpt/.venv/bin/python" - "$1" "${PRICE_PER_HOUR:-}" <<'PY'
import json
import sys

sidecar = json.load(open(sys.argv[1], encoding="utf-8"))
budget = sidecar["finetune_budget"]
print(f"device            {sidecar['device']}")
print(f"gpu_name          {budget.get('gpu_name')}")
print(f"gpu_hours         {sidecar['gpu_hours']:.3f}")
print(f"s/train batch     {budget['train_seconds_per_batch']:.3f}")
print(f"peak GPU memory   {budget['peak_accelerator_gb']:.1f} GB")
print(f"epochs run/best   {budget['epochs_run']}/{budget['best_epoch']}")
if budget.get("smoke"):
    epoch = budget["est_hours_per_epoch"]
    seed = budget["est_hours_per_seed"]
    print(f"est. h/epoch      {epoch:.2f}")
    print(f"est. h/seed       {seed:.2f}  (15 epochs, upper bound)")
    print(f"est. h/3 seeds    {3 * seed:.2f}")
    if sys.argv[2]:
        price = float(sys.argv[2])
        print(f"est. USD/seed     {seed * price:.2f}  at {price} USD/h")
        print(f"est. USD/3 seeds  {3 * seed * price:.2f}")
PY
}

main() {
	local seed="" smoke=0 max_minutes="" extra=()
	while (($# > 0)); do
		case "$1" in
		-h | --help) usage 0 ;;
		--smoke) smoke=1 ;;
		--max-minutes)
			[[ $# -ge 2 ]] || die "--max-minutes needs a value"
			max_minutes="$2"
			shift
			;;
		--)
			shift
			extra=("$@")
			break
			;;
		-*) die "unknown option $1 (runner options go after --)" ;;
		*)
			[[ -z "${seed}" ]] || die "one SEED only"
			seed="$1"
			;;
		esac
		shift
	done
	[[ "${seed}" =~ ^[0-9]+$ ]] || usage 2
	if [[ -n "${max_minutes}" ]]; then
		[[ "${max_minutes}" =~ ^[0-9]+$ ]] || die "--max-minutes must be an integer"
	elif ((smoke)); then
		max_minutes=30
	fi

	require_repo
	cd "${REPO_DIR}"
	local input="${EXPORT_ROOT}/seed${seed}"
	[[ -f "${input}/split.json" ]] || die "no ${input}/split.json; run fetch_inputs.sh"
	local name="seed${seed}"
	local args=()
	if ((smoke)); then
		name="smoke_seed${seed}"
		args=(--epochs 1 --max-train-batches "${SMOKE_BATCHES}"
			--max-val-batches "${SMOKE_VAL_BATCHES}" --pool-size "${SMOKE_POOL}"
			--n-cells 10)
	fi
	local out="${OUTPUT_ROOT}/${name}"
	if [[ -f "${out}/compute.json" && "${FORCE}" != "1" ]]; then
		die "${out}/compute.json exists (FORCE=1 to overwrite)"
	fi
	mkdir -p "${out}"
	rm -f "${out}/run.log"

	nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv \
		>"${out}/nvidia-smi.txt"
	nvidia-smi >>"${out}/nvidia-smi.txt"
	git rev-parse HEAD >"${out}/git_rev.txt"
	# GPU utilisation every 30 s: a low value points at the data loader.
	nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used \
		--format=csv -l 30 >"${out}/gpu_usage.csv" &
	monitor=$!
	trap 'kill "${monitor}" 2>/dev/null || true' EXIT

	# The environment's entry point directly (not uv run), so the timeout
	# signal reaches the runner itself.
	local runner="${REPO_DIR}/models/scgpt/.venv/bin/scfmbench-scgpt"
	[[ -x "${runner}" ]] || die "no ${runner}; run setup_pod.sh"
	local cmd=(
		"${runner}"
		--seed "${seed}" --input "${input}" --out "${out}"
		--model-dir "${MODEL_DIR}" --device cuda --num-workers "${NUM_WORKERS}"
		${args[@]+"${args[@]}"} ${extra[@]+"${extra[@]}"}
	)
	if [[ -n "${max_minutes}" ]]; then
		cmd=(timeout --signal=TERM --kill-after=60 "${max_minutes}m" "${cmd[@]}")
	fi
	log "GPU: $(head -n 2 "${out}/nvidia-smi.txt" | tail -n 1)"
	log "Running: ${cmd[*]}"
	log "Log: ${out}/run.log"
	local status=0
	"${cmd[@]}" 2>&1 | tee "${out}/run.log" || status=${PIPESTATUS[0]}
	kill "${monitor}" 2>/dev/null || true
	wait "${monitor}" 2>/dev/null || true
	if ((status == 124 || status == 137)); then
		die "stopped by --max-minutes ${max_minutes}; no predictions written"
	elif ((status != 0)); then
		die "runner failed (exit ${status}); see ${out}/run.log"
	fi

	summarise "${out}/compute.json" | tee -a "${out}/run.log"
	if ((smoke)); then
		log "Smoke run done. Full run: bash ${SCRIPT_DIR}/run_seed.sh ${seed}"
		return
	fi
	local tarball="${WORK_DIR}/scgpt_seed${seed}_outputs.tar.gz"
	tar -czf "${tarball}" -C "${OUTPUT_ROOT}" "${TAR_FILES[@]/#/${name}/}"
	(cd "${WORK_DIR}" && sha256sum "$(basename "${tarball}")") | tee "${tarball}.sha256"
	log "Packed ${tarball} ($(du -h "${tarball}" | cut -f1))"
}

main "$@"
