# shellcheck shell=bash
# Shared settings of the rented-GPU scripts (sourced by setup_pod.sh,
# fetch_inputs.sh and run_seed.sh; not meant to be executed).
#
# Everything lives on the pod's persistent volume (WORK_DIR, /workspace on
# RunPod), so a stopped pod keeps the repository, the environments, the uv
# cache and the outputs; the container disk is wiped on stop.

export UV_NO_CONFIG=1
export UV_NATIVE_TLS=1

WORK_DIR="${WORK_DIR:-/workspace}"
REPO_URL="${REPO_URL:-https://github.com/gioalvari/sc-fm-bench.git}"
REPO_DIR="${REPO_DIR:-${WORK_DIR}/sc-fm-bench}"
CONFIG="${CONFIG:-configs/norman2019-baselines.yaml}"
SEEDS="${SEEDS:-1 2 3}"
EXPORT_ROOT="${EXPORT_ROOT:-data/exports/norman2019}"
MODEL_DIR="${MODEL_DIR:-data/scgpt/scGPT_human}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_DIR}/outputs}"
# Same uv release as used to write the lock files.
UV_VERSION="${UV_VERSION:-0.9.27}"
UV_BIN_DIR="${UV_BIN_DIR:-${WORK_DIR}/.local/bin}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-${WORK_DIR}/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${WORK_DIR}/.local/share/uv/python}"
export PATH="${UV_BIN_DIR}:${PATH}"

log() {
	printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2
}

die() {
	log "ERROR: $*"
	exit 1
}

require_repo() {
	[[ -f "${REPO_DIR}/models/scgpt/pyproject.toml" ]] ||
		die "${REPO_DIR} is not an sc-fm-bench checkout; run setup_pod.sh first"
	command -v uv >/dev/null 2>&1 || die "uv not found; run setup_pod.sh first"
}

# Run a command in the scGPT environment (models/scgpt, locked).
scgpt_uv() {
	uv run --locked --project "${REPO_DIR}/models/scgpt" "$@"
}
