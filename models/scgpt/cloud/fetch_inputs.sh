#!/usr/bin/env bash
# Fetch and prepare the scGPT runner's inputs on the pod. Idempotent: the
# dataset download is skipped when its MD5 matches, the exports when all
# split.json files exist (FORCE=1 redoes them), the checkpoint when its
# SHA-256 checksums match.
#
# Usage:  bash fetch_inputs.sh
#
# Environment (defaults in common.sh): REPO_DIR, CONFIG
# (configs/norman2019-baselines.yaml), SEEDS ("1 2 3"), EXPORT_ROOT,
# MODEL_DIR, GDOWN_VERSION, FORCE.
#
# 1. scfmbench download norman2019: scPerturb Norman 2019 from Zenodo
#    (record 13350497, ~700 MB, MD5 checked by the core package).
# 2. scfmbench prepare + export-split per seed: the same prepared data and
#    GEARS splits as the baselines (see models/scgpt/README.md, Run).
# 3. scGPT_human checkpoint from the official Google Drive folder linked in
#    the scGPT README (URL and SHA-256 checksums from scfmbench_scgpt.run).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=SCRIPTDIR/common.sh
source "${SCRIPT_DIR}/common.sh"

GDOWN_VERSION="${GDOWN_VERSION:-5.2.0}"
FORCE="${FORCE:-0}"

exports_done() {
	local seed
	for seed in ${SEEDS}; do
		[[ -f "${EXPORT_ROOT}/seed${seed}/split.json" &&
			-f "${EXPORT_ROOT}/seed${seed}/prepared.h5ad" ]] || return 1
	done
}

fetch_dataset() {
	log "Norman 2019 (scPerturb, Zenodo; MD5-verified)"
	uv run --locked scfmbench download norman2019
}

export_splits() {
	if [[ "${FORCE}" != "1" ]] && exports_done; then
		log "Exports for seeds ${SEEDS} exist (FORCE=1 to redo)"
	else
		log "Preparing ${CONFIG} (all split seeds; a few minutes)"
		uv run --locked scfmbench prepare --config "${CONFIG}"
		local seed
		for seed in ${SEEDS}; do
			uv run --locked scfmbench export-split --config "${CONFIG}" \
				--seed "${seed}" --out "${EXPORT_ROOT}/seed${seed}"
		done
	fi
	log "split.json SHA-256 (compare with the same files on your machine):"
	local seed
	for seed in ${SEEDS}; do
		sha256sum "${EXPORT_ROOT}/seed${seed}/split.json"
	done | tee "${EXPORT_ROOT}/split_sha256.txt"
}

check_weights() {
	scgpt_uv python -c '
import sys
from pathlib import Path

from scfmbench_scgpt.run import check_checkpoint

check_checkpoint(Path(sys.argv[1]))
' "${MODEL_DIR}"
}

fetch_weights() {
	if check_weights 2>/dev/null; then
		log "scGPT_human checkpoint present, SHA-256 ok"
		return
	fi
	local url
	url="$(scgpt_uv python -c \
		'from scfmbench_scgpt.run import CHECKPOINT_URL; print(CHECKPOINT_URL)')"
	log "Downloading scGPT_human (~205 MB) from ${url}"
	mkdir -p "${MODEL_DIR}"
	uvx "gdown@${GDOWN_VERSION}" --folder "${url}" -O "${MODEL_DIR}"
	# Some gdown versions nest the Drive folder; move its files up.
	if [[ ! -f "${MODEL_DIR}/best_model.pt" ]]; then
		local found
		found="$(find "${MODEL_DIR}" -mindepth 2 -name best_model.pt -print -quit)"
		[[ -n "${found}" ]] || die "best_model.pt not found under ${MODEL_DIR}"
		mv "$(dirname "${found}")"/* "${MODEL_DIR}/"
	fi
	check_weights || die "checkpoint SHA-256 mismatch; see models/scgpt/README.md"
	log "scGPT_human checkpoint SHA-256 ok"
}

main() {
	require_repo
	cd "${REPO_DIR}"
	fetch_dataset
	export_splits
	fetch_weights
	df -h "${WORK_DIR}" | tail -n 1
	log "Inputs ready. Next: bash ${SCRIPT_DIR}/run_seed.sh 1 --smoke"
}

main "$@"
